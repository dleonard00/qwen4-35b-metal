#!/usr/bin/env python3
"""Persistent Unix-domain socket + shared-memory mmap multimodal encoder sidecar.

Designed to be lazily spawned by bare-metal C++20 Metal 4.1 LLM servers via
`include/mm_sidecar_client.hpp` on the first multimodal request (zero startup,
RSS, or decode impact on text-only workloads).

Protocol (AF_UNIX SOCK_STREAM):
  Request  : [uint32_le length][UTF-8 JSON]
  Response : [uint32_le length][UTF-8 JSON] + binary shm file (`MMShmHeader` v1)
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import select
import signal
import socket
import struct
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import mlx.core as mx
import numpy as np

# Ensure local package imports work regardless of CWD
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from encoders import create_encoder
from encoders.base import EncodeResult, get_rss_mb, parse_request_payload

SHM_MAGIC = 0x4D4D5331
SHM_VERSION = 1
SHM_HEADER_SIZE = 128
SHM_HEADER_FMT = "<IIIIIIiIIIQQQQQQQQ24x"
assert struct.calcsize(SHM_HEADER_FMT) == SHM_HEADER_SIZE

MM_FLAG_HAS_POS_3D = 1 << 0
MM_FLAG_HAS_TOKEN_TYPES = 1 << 1
MM_FLAG_HAS_BIDIR_SPANS = 1 << 2
MM_FLAG_HAS_DEEPSTACK = 1 << 3
MM_FLAG_EMBEDS_POST_SCALE = 1 << 4

MAX_REQ_BYTES = 512 * 1024 * 1024  # 512 MiB (e.g. 100 MB video or 10x 50MP JPEGs)


def _align64(n: int) -> int:
    return (n + 63) & ~63


def write_shm_payload(
    result: EncodeResult, shm_dir: Path, seq_id: int
) -> Tuple[str, int]:
    """Write an EncodeResult into a 64-byte-aligned binary file for zero-copy C++ mmap."""
    input_ids_b = np.ascontiguousarray(result.input_ids, dtype=np.int32).tobytes()
    mm_pos_b = np.ascontiguousarray(result.mm_positions, dtype=np.int32).tobytes()
    mm_emb_b = np.ascontiguousarray(result.mm_embeds_bf16, dtype=np.uint16).tobytes()

    flags = 0
    pos3d_b = b""
    if result.position_ids_3d is not None:
        flags |= MM_FLAG_HAS_POS_3D
        pos3d_b = np.ascontiguousarray(result.position_ids_3d, dtype=np.int32).tobytes()

    tok_types_b = b""
    if result.mm_token_types is not None:
        flags |= MM_FLAG_HAS_TOKEN_TYPES
        tok_types_b = np.ascontiguousarray(result.mm_token_types, dtype=np.uint8).tobytes()

    bidir_b = b""
    num_bidir = 0
    if result.bidir_spans is not None and len(result.bidir_spans) > 0:
        flags |= MM_FLAG_HAS_BIDIR_SPANS
        arr = np.ascontiguousarray(result.bidir_spans, dtype=np.int32)
        num_bidir = int(arr.shape[0])
        bidir_b = arr.tobytes()

    ds_layers_b = b""
    ds_embeds_b = b""
    num_ds = 0
    if (
        result.deepstack_layers is not None
        and result.deepstack_embeds_bf16 is not None
        and len(result.deepstack_layers) > 0
    ):
        flags |= MM_FLAG_HAS_DEEPSTACK
        num_ds = int(len(result.deepstack_layers))
        ds_layers_b = np.ascontiguousarray(result.deepstack_layers, dtype=np.int32).tobytes()
        ds_embeds_b = np.ascontiguousarray(result.deepstack_embeds_bf16, dtype=np.uint16).tobytes()

    if result.embeds_post_scale:
        flags |= MM_FLAG_EMBEDS_POST_SCALE

    # Compute 64-byte-aligned offsets
    cursor = SHM_HEADER_SIZE
    sections: list[Tuple[int, bytes]] = []

    def _alloc(data: bytes) -> int:
        nonlocal cursor
        if not data:
            return 0
        off = _align64(cursor)
        sections.append((off, data))
        cursor = off + len(data)
        return off

    off_input_ids = _alloc(input_ids_b)
    off_mm_positions = _alloc(mm_pos_b)
    off_mm_embeds = _alloc(mm_emb_b)
    off_pos3d = _alloc(pos3d_b)
    off_tok_types = _alloc(tok_types_b)
    off_bidir = _alloc(bidir_b)
    off_ds_layers = _alloc(ds_layers_b)
    off_ds_embeds = _alloc(ds_embeds_b)
    total_size = _align64(cursor)

    header = struct.pack(
        SHM_HEADER_FMT,
        SHM_MAGIC,
        SHM_VERSION,
        int(len(result.input_ids)),
        int(result.hidden_size),
        int(len(result.mm_positions)),
        int(flags),
        int(result.mrope_delta),
        int(num_bidir),
        int(num_ds),
        0,  # reserved0
        int(off_input_ids),
        int(off_mm_positions),
        int(off_mm_embeds),
        int(off_pos3d),
        int(off_tok_types),
        int(off_bidir),
        int(off_ds_layers),
        int(off_ds_embeds),
    )

    shm_path = shm_dir / f"mms_{os.getpid()}_{seq_id}.bin"
    fd = os.open(str(shm_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
    try:
        os.ftruncate(fd, total_size)
        os.pwrite(fd, header, 0)
        for off, data in sections:
            # Write in chunks to avoid macOS pwrite single-call size issues on very large payloads
            view = memoryview(data)
            pos = 0
            while pos < len(view):
                chunk = view[pos : pos + 32 * 1024 * 1024]
                n = os.pwrite(fd, chunk, off + pos)
                if n <= 0:
                    raise OSError("short pwrite to shm file")
                pos += n
    except Exception:
        os.close(fd)
        try:
            os.unlink(str(shm_path))
        except OSError:
            pass
        raise
    os.close(fd)
    return str(shm_path), total_size


def _recv_exact(conn: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = conn.recv_into(view[got:])
        if r == 0:
            return None if got == 0 else (_raise_eof(got, n))
        got += r
    return bytes(buf)


def _raise_eof(got: int, want: int):
    raise ConnectionError(f"Unexpected EOF after {got}/{want} bytes")


def _send_frame(conn: socket.socket, obj: Dict[str, Any]) -> None:
    payload = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    conn.sendall(struct.pack("<I", len(payload)))
    conn.sendall(payload)


def _parent_alive(parent_pid: Optional[int]) -> bool:
    if parent_pid is None or parent_pid <= 1:
        return True
    try:
        os.kill(parent_pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def serve(
    model_dir: str,
    sock_path: str,
    family: Optional[str] = None,
    shm_dir: str = "/tmp",
    parent_pid: Optional[int] = None,
) -> int:
    t0 = time.perf_counter()
    encoder = create_encoder(model_dir, family=family)
    load_ms = (time.perf_counter() - t0) * 1000.0
    rss_mb = get_rss_mb()

    sock_p = Path(sock_path)
    sock_p.parent.mkdir(parents=True, exist_ok=True)
    if sock_p.exists():
        sock_p.unlink()

    shm_p = Path(shm_dir)
    shm_p.mkdir(parents=True, exist_ok=True)

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_p))
    os.chmod(str(sock_p), 0o600)
    srv.listen(16)
    srv.setblocking(False)

    stop_flag = False

    def _handle_sig(_signum, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    ready_info = {
        "ok": True,
        "pid": os.getpid(),
        "socket": str(sock_p),
        "family": encoder.family,
        "model_type": encoder.model_type,
        "hidden_size": encoder.hidden_size,
        "modalities": list(encoder.modalities),
        "load_ms": round(load_ms, 1),
        "rss_mb": round(rss_mb, 1),
    }
    sys.stderr.write(
        f"[mm-sidecar] READY family={encoder.family} model_type={encoder.model_type} "
        f"H={encoder.hidden_size} modalities={list(encoder.modalities)} "
        f"load={load_ms:.0f}ms rss={rss_mb:.0f}MB sock={sock_p}\n"
    )
    sys.stderr.flush()
    sys.stdout.write("READY " + json.dumps(ready_info, separators=(",", ":")) + "\n")
    sys.stdout.flush()

    seq_counter = itertools.count(1)

    try:
        while not stop_flag:
            if not _parent_alive(parent_pid):
                sys.stderr.write("[mm-sidecar] Parent process exited; shutting down.\n")
                break
            readable, _, _ = select.select([srv], [], [], 1.0)
            if not readable:
                continue
            try:
                conn, _ = srv.accept()
            except BlockingIOError:
                continue
            conn.setblocking(True)
            with conn:
                while not stop_flag:
                    try:
                        hdr = _recv_exact(conn, 4)
                    except ConnectionError:
                        break
                    if hdr is None:
                        break
                    (req_len,) = struct.unpack("<I", hdr)
                    if req_len == 0 or req_len > MAX_REQ_BYTES:
                        _send_frame(conn, {"ok": False, "error": f"Invalid request length: {req_len}"})
                        break
                    try:
                        raw = _recv_exact(conn, req_len)
                    except ConnectionError:
                        break
                    if raw is None:
                        break

                    try:
                        req = json.loads(raw.decode("utf-8"))
                        op = req.get("op", "encode")
                        if op == "ping":
                            _send_frame(
                                conn,
                                {
                                    "ok": True,
                                    "family": encoder.family,
                                    "model_type": encoder.model_type,
                                    "hidden_size": encoder.hidden_size,
                                    "modalities": list(encoder.modalities),
                                    "rss_mb": round(get_rss_mb(), 1),
                                },
                            )
                        elif op == "shutdown":
                            try:
                                _send_frame(conn, {"ok": True})
                            except OSError:
                                pass
                            stop_flag = True
                            break
                        elif op == "encode":
                            te0 = time.perf_counter()
                            messages, images, videos, audios, meta = parse_request_payload(req)
                            res = encoder.encode(messages, images, videos, audios, meta)
                            shm_path, shm_size = write_shm_payload(res, shm_p, next(seq_counter))
                            encode_ms = (time.perf_counter() - te0) * 1000.0
                            mx.clear_cache()
                            _send_frame(
                                conn,
                                {
                                    "ok": True,
                                    "shm_path": shm_path,
                                    "shm_size": shm_size,
                                    "family": encoder.family,
                                    "model_type": encoder.model_type,
                                    "seq_len": int(len(res.input_ids)),
                                    "hidden_size": int(res.hidden_size),
                                    "num_mm_tokens": int(len(res.mm_positions)),
                                    "has_position_ids_3d": res.position_ids_3d is not None,
                                    "mrope_delta": int(res.mrope_delta),
                                    "has_mm_token_type_ids": res.mm_token_types is not None,
                                    "num_bidir_spans": int(len(res.bidir_spans))
                                    if res.bidir_spans is not None
                                    else 0,
                                    "num_deepstack_layers": int(len(res.deepstack_layers))
                                    if res.deepstack_layers is not None
                                    else 0,
                                    "embeds_post_scale": bool(res.embeds_post_scale),
                                    "encode_ms": round(encode_ms, 2),
                                    "rss_mb": round(get_rss_mb(), 1),
                                    "parsed": {
                                        "in_thinking": bool(res.in_thinking),
                                        "stream": bool(meta.stream),
                                        "max_tokens": int(meta.max_tokens),
                                        "temperature": float(meta.temperature),
                                        "top_p": float(meta.top_p),
                                        "top_k": int(meta.top_k),
                                        "seed": meta.seed,
                                        "model": meta.model,
                                        "stop": list(meta.stop),
                                    },
                                },
                            )
                        else:
                            _send_frame(conn, {"ok": False, "error": f"Unknown op: {op}"})
                    except Exception as exc:
                        tb = traceback.format_exc()
                        sys.stderr.write(f"[mm-sidecar] ERROR: {exc}\n{tb}\n")
                        sys.stderr.flush()
                        try:
                            _send_frame(conn, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                        except OSError:
                            break
    finally:
        srv.close()
        try:
            if sock_p.exists():
                sock_p.unlink()
        except OSError:
            pass
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Persistent MLX multimodal encoder sidecar")
    ap.add_argument("--model", required=True, help="Path to checkpoint directory")
    ap.add_argument("--socket", required=True, help="Unix-domain socket path")
    ap.add_argument("--family", default=None, help="Optional family override (auto-detected if omitted)")
    ap.add_argument("--shm-dir", default="/tmp", help="Directory for transient mmap payload files")
    ap.add_argument("--parent-pid", type=int, default=None, help="Exit if this parent PID disappears")
    args = ap.parse_args()
    return serve(
        model_dir=args.model,
        sock_path=args.socket,
        family=args.family,
        shm_dir=args.shm_dir,
        parent_pid=args.parent_pid,
    )


if __name__ == "__main__":
    sys.exit(main())
