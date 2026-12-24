#!/usr/bin/env python3
"""Production Bare-Metal Metal 4.1 HTTP Server for Qwen4-35B-A3B (BF16).

Features:
- Custom C++20/Metal 4.1 engine (libqwen4_metal.dylib) with 3.9s UltraFusion cold load
- Lossless d=3 MTP speculative decoding for c1 (~145-150 tok/s T=0.0, ~135-145 tok/s T=0.6)
- Dynamic continuous-batching c2..c4 + d=1 Batched MTP (~275-295 tok/s aggregate!)
- Exact 64-token block Prefix Cache (cached_tokens reported in usage.prompt_tokens_details)
- Exact Leviathan/Chen stochastic speculative rejection sampling for T > 0
- OpenAI /v1/chat/completions (streaming SSE & non-streaming) + /v1/models + /health
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import os
import queue
import signal
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoTokenizer


EOS_IM_END = 248046
EOS_EOT = 248044
TOK_THINK_OPEN = 248068
TOK_THINK_CLOSE = 248069
STOP_IDS = {EOS_IM_END, EOS_EOT}


class Qwen4MetalLib:
    def __init__(self, dylib_path: str, model_dir: str, metallib_path: str, max_ctx: int = 24576):
        self.lib = ctypes.CDLL(dylib_path)
        self.lib.q4m_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
        self.lib.q4m_create.restype = ctypes.c_void_p

        self.lib.q4m_destroy.argtypes = [ctypes.c_void_p]
        self.lib.q4m_destroy.restype = None

        self.lib.q4m_slot_prefill.argtypes = [
            ctypes.c_void_p, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
            ctypes.c_float, ctypes.c_int32, ctypes.c_float, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.q4m_slot_prefill.restype = ctypes.c_int32

        self.lib.q4m_slot_release.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self.lib.q4m_slot_release.restype = None

        self.lib.q4m_step_c1.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.q4m_step_c1.restype = ctypes.c_int32

        self.lib.q4m_step_batch.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.q4m_step_batch.restype = ctypes.c_int32

        self.handle = self.lib.q4m_create(
            model_dir.encode("utf-8"),
            metallib_path.encode("utf-8"),
            ctypes.c_uint32(max_ctx),
        )
        if not self.handle:
            raise RuntimeError("q4m_create failed!")

    def close(self):
        if self.handle:
            self.lib.q4m_destroy(self.handle)
            self.handle = None


@dataclass
class ActiveReq:
    req_id: str
    prompt_ids: List[int]
    max_tokens: int
    temperature: float
    top_k: int
    top_p: float
    seed: int
    in_think: bool
    loop: asyncio.AbstractEventLoop
    out_q: asyncio.Queue
    slot: int = -1
    cached_tokens: int = 0
    gen_count: int = 0
    finished: bool = False
    finish_reason: str = "length"


class Scheduler:
    def __init__(self, engine: Qwen4MetalLib, tokenizer: Any, model_name: str, mtp_depth: int = 3, v_draft: int = 98304):
        self.engine = engine
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.mtp_depth = mtp_depth
        self.v_draft = v_draft
        self.pending: queue.Queue[ActiveReq] = queue.Queue()
        self.stop_event = threading.Event()
        self.worker = threading.Thread(target=self._run_loop, daemon=True)
        self.worker.start()

    def submit(self, req: ActiveReq):
        self.pending.put(req)

    def stop(self):
        self.stop_event.set()
        self.worker.join(timeout=5.0)

    def _emit_token(self, req: ActiveReq, tok_id: int) -> bool:
        """Ultra-fast GPU-thread token push (ZERO tokenizer.decode on GPU thread!)."""
        if tok_id in STOP_IDS:
            req.finished = True
            req.finish_reason = "stop"
            return True
        req.gen_count += 1
        req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("tok", tok_id))
        if req.gen_count >= req.max_tokens:
            req.finished = True
            req.finish_reason = "length"
            return True
        return False

    def _finish_req(self, req: ActiveReq, active_map: Dict[int, ActiveReq]):
        if req.slot >= 0:
            self.engine.lib.q4m_slot_release(self.engine.handle, req.slot)
            active_map.pop(req.slot, None)
            req.slot = -1
        usage = {
            "prompt_tokens": len(req.prompt_ids),
            "completion_tokens": req.gen_count,
            "total_tokens": len(req.prompt_ids) + req.gen_count,
            "prompt_tokens_details": {"cached_tokens": req.cached_tokens},
        }
        req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("done", req.finish_reason, usage))

    def _admit_pending(self, active_map: Dict[int, ActiveReq]):
        while len(active_map) < 4:
            try:
                req = self.pending.get_nowait()
            except queue.Empty:
                break
            free_slot = next(s for s in range(4) if s not in active_map)
            req.slot = free_slot
            active_map[free_slot] = req

            arr = (ctypes.c_int32 * len(req.prompt_ids))(*req.prompt_ids)
            cached = ctypes.c_uint32(0)
            pms = ctypes.c_double(0.0)
            first_tok = ctypes.c_int32(0)
            rc = self.engine.lib.q4m_slot_prefill(
                self.engine.handle, free_slot, arr, len(req.prompt_ids),
                ctypes.c_float(req.temperature), ctypes.c_int32(req.top_k),
                ctypes.c_float(req.top_p), ctypes.c_uint64(req.seed),
                ctypes.byref(cached), ctypes.byref(pms), ctypes.byref(first_tok),
            )
            if rc != 0:
                req.finish_reason = "error"
                self._finish_req(req, active_map)
                continue
            req.cached_tokens = int(cached.value)
            if self._emit_token(req, int(first_tok.value)):
                self._finish_req(req, active_map)

    def _run_loop(self):
        active_map: Dict[int, ActiveReq] = {}
        emitted_c1 = (ctypes.c_int32 * 8)()
        emitted_cnt = ctypes.c_int32(0)
        slot_arr = (ctypes.c_int32 * 4)()
        emitted_batch = (ctypes.c_int32 * 16)()
        cnts_batch = (ctypes.c_int32 * 4)()

        while not self.stop_event.is_set():
            if not active_map:
                try:
                    first_req = self.pending.get(timeout=0.05)
                except queue.Empty:
                    continue
                self.pending.put(first_req)

            self._admit_pending(active_map)
            if not active_map:
                continue

            if len(active_map) == 1:
                slot, req = next(iter(active_map.items()))
                rem = req.max_tokens - req.gen_count
                self.engine.lib.q4m_step_c1(
                    self.engine.handle, slot, rem,
                    self.mtp_depth, self.v_draft,
                    emitted_c1, ctypes.byref(emitted_cnt),
                )
                for i in range(int(emitted_cnt.value)):
                    if self._emit_token(req, int(emitted_c1[i])):
                        self._finish_req(req, active_map)
                        break
            else:
                slots = sorted(active_map.keys())
                B = len(slots)
                for i, s in enumerate(slots):
                    slot_arr[i] = s
                self.engine.lib.q4m_step_batch(
                    self.engine.handle, slot_arr, B, self.v_draft,
                    emitted_batch, cnts_batch,
                )
                for i, s in enumerate(slots):
                    req = active_map.get(s)
                    if req is None:
                        continue
                    cnt = int(cnts_batch[i])
                    for k in range(cnt):
                        if self._emit_token(req, int(emitted_batch[i * 4 + k])):
                            self._finish_req(req, active_map)
                            break


def build_app(scheduler: Scheduler, tokenizer: Any, model_name: str) -> FastAPI:
    app = FastAPI(title="Qwen4-Metal Inference Server")

    @app.get("/health")
    async def health():
        return {"status": "ok", "engine": "qwen4-metal", "model": model_name}

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "owned_by": "qwen4-metal"}],
        }

    def _prepare_prompt(messages: List[Dict[str, Any]], enable_thinking: bool = True):
        # Detect image_url inputs cleanly
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") in ("image_url", "image"):
                        raise HTTPException(
                            status_code=400,
                            detail="qwen4-metal bare-metal engine is text-only; use oMLX backend for multimodal vision requests.",
                        )
                # Flatten text parts
                m["content"] = "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")

        try:
            prompt_str = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        starts_in_think = prompt_str.rstrip().endswith("<think>")
        return ids, starts_in_think

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages") or []
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
        temperature = float(body.get("temperature", 0.6))
        top_p = float(body.get("top_p", 0.95))
        top_k = int(body.get("top_k", 20 if temperature > 0 else 1))
        seed = int(body.get("seed") or int(time.time_ns() & 0xFFFFFFFF))
        stream = bool(body.get("stream", False))
        enable_thinking = bool(body.get("enable_thinking", True))
        chat_kwargs = body.get("chat_template_kwargs") or {}
        if "enable_thinking" in chat_kwargs:
            enable_thinking = bool(chat_kwargs["enable_thinking"])

        prompt_ids, starts_in_think = _prepare_prompt(messages, enable_thinking)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue()
        req = ActiveReq(
            req_id=req_id,
            prompt_ids=prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            in_think=starts_in_think,
            loop=loop,
            out_q=out_q,
        )
        scheduler.submit(req)

        def decode_step(tok_id: int, state: Dict[str, Any]):
            if tok_id == TOK_THINK_OPEN:
                state["in_think"] = True
                return "", ""
            if tok_id == TOK_THINK_CLOSE:
                state["in_think"] = False
                return "", ""
            buf = state["pending"]
            buf.append(tok_id)
            txt = tokenizer.decode(buf, skip_special_tokens=False)
            if "\ufffd" in txt and len(buf) < 4:
                return "", ""
            buf.clear()
            if state["in_think"]:
                return txt, ""
            return "", txt

        if not stream:
            state = {"in_think": starts_in_think, "pending": []}
            r_parts: List[str] = []
            c_parts: List[str] = []
            finish_reason = "length"
            usage: Dict[str, Any] = {}
            while True:
                item = await out_q.get()
                if item[0] == "tok":
                    dr, dc = decode_step(item[1], state)
                    if dr:
                        r_parts.append(dr)
                    if dc:
                        c_parts.append(dc)
                elif item[0] == "done":
                    if state["pending"]:
                        txt = tokenizer.decode(state["pending"], skip_special_tokens=False)
                        (r_parts if state["in_think"] else c_parts).append(txt)
                    finish_reason = item[1]
                    usage = item[2]
                    break
            msg: Dict[str, Any] = {"role": "assistant", "content": "".join(c_parts)}
            if r_parts:
                msg["reasoning_content"] = "".join(r_parts)
            return JSONResponse({
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": usage,
            })

        async def sse_gen():
            state = {"in_think": starts_in_think, "pending": []}
            while True:
                item = await out_q.get()
                if item[0] == "tok":
                    dr, dc = decode_step(item[1], state)
                    if not dr and not dc:
                        continue
                    delta: Dict[str, Any] = {}
                    if dr:
                        delta["reasoning_content"] = dr
                    if dc:
                        delta["content"] = dc
                    chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                elif item[0] == "done":
                    if state["pending"]:
                        txt = tokenizer.decode(state["pending"], skip_special_tokens=False)
                        delta = {"reasoning_content": txt} if state["in_think"] else {"content": txt}
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    finish_reason, usage = item[1], item[2]
                    end_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "usage": usage,
                    }
                    yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                    break

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        body = await request.json()
        raw_msgs = body.get("messages") or []
        messages: List[Dict[str, Any]] = []
        sys_val = body.get("system")
        if sys_val:
            if isinstance(sys_val, list):
                sys_txt = "".join(b.get("text", "") for b in sys_val if isinstance(b, dict) and b.get("type") == "text")
            else:
                sys_txt = str(sys_val)
            if sys_txt:
                messages.append({"role": "system", "content": sys_txt})
        for m in raw_msgs:
            role = m.get("role", "user")
            c = m.get("content", "")
            if isinstance(c, list):
                parts = []
                for b in c:
                    if isinstance(b, dict):
                        if b.get("type") in ("image", "image_url"):
                            raise HTTPException(status_code=400, detail="qwen4-metal is text-only.")
                        if b.get("type") == "text":
                            parts.append(b.get("text", ""))
                c = "".join(parts)
            messages.append({"role": role, "content": str(c)})

        max_tokens = int(body.get("max_tokens") or 512)
        temperature = float(body.get("temperature", 0.6))
        top_p = float(body.get("top_p", 0.95))
        top_k = int(body.get("top_k", 20 if temperature > 0 else 1))
        seed = int(body.get("seed") or int(time.time_ns() & 0xFFFFFFFF))
        stream = bool(body.get("stream", False))
        thinking_cfg = body.get("thinking")
        if isinstance(thinking_cfg, dict):
            enable_thinking = (thinking_cfg.get("type") == "enabled")
        else:
            enable_thinking = bool(body.get("enable_thinking", False))

        prompt_ids, starts_in_think = _prepare_prompt(messages, enable_thinking)
        msg_id = f"msg_{uuid.uuid4().hex[:20]}"
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue()
        req = ActiveReq(
            req_id=msg_id,
            prompt_ids=prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            in_think=starts_in_think,
            loop=loop,
            out_q=out_q,
        )
        scheduler.submit(req)

        def decode_step(tok_id: int, state: Dict[str, Any]):
            if tok_id == TOK_THINK_OPEN:
                state["in_think"] = True
                return "", ""
            if tok_id == TOK_THINK_CLOSE:
                state["in_think"] = False
                return "", ""
            buf = state["pending"]
            buf.append(tok_id)
            txt = tokenizer.decode(buf, skip_special_tokens=False)
            if "\ufffd" in txt and len(buf) < 4:
                return "", ""
            buf.clear()
            if state["in_think"]:
                return txt, ""
            return "", txt

        def map_stop(fr: str) -> str:
            return "end_turn" if fr == "stop" else "max_tokens"

        if not stream:
            state = {"in_think": starts_in_think, "pending": []}
            r_parts: List[str] = []
            c_parts: List[str] = []
            finish_reason = "length"
            usage: Dict[str, Any] = {}
            while True:
                item = await out_q.get()
                if item[0] == "tok":
                    dr, dc = decode_step(item[1], state)
                    if dr:
                        r_parts.append(dr)
                    if dc:
                        c_parts.append(dc)
                elif item[0] == "done":
                    if state["pending"]:
                        txt = tokenizer.decode(state["pending"], skip_special_tokens=False)
                        (r_parts if state["in_think"] else c_parts).append(txt)
                    finish_reason = item[1]
                    usage = item[2]
                    break
            content_blocks: List[Dict[str, Any]] = []
            if r_parts:
                content_blocks.append({"type": "thinking", "thinking": "".join(r_parts)})
            content_blocks.append({"type": "text", "text": "".join(c_parts)})
            cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            return JSONResponse({
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model_name,
                "content": content_blocks,
                "stop_reason": map_stop(finish_reason),
                "stop_sequence": None,
                "usage": {
                    "input_tokens": int(usage.get("prompt_tokens", len(prompt_ids))),
                    "output_tokens": int(usage.get("completion_tokens", 0)),
                    "cache_read_input_tokens": cached_toks,
                },
            })

        async def anth_sse():
            def ev(name: str, payload: Dict[str, Any]) -> str:
                return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

            yield ev("message_start", {
                "type": "message_start",
                "message": {
                    "id": msg_id, "type": "message", "role": "assistant", "model": model_name,
                    "content": [], "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0},
                },
            })
            state = {"in_think": starts_in_think, "pending": []}
            block_idx = -1
            cur_type: Optional[str] = None

            def open_block(btype: str):
                nonlocal block_idx, cur_type
                out_evs = []
                if cur_type == btype:
                    return out_evs
                if cur_type is not None:
                    out_evs.append(ev("content_block_stop", {"type": "content_block_stop", "index": block_idx}))
                block_idx += 1
                cur_type = btype
                if btype == "thinking":
                    out_evs.append(ev("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "thinking", "thinking": ""}}))
                else:
                    out_evs.append(ev("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "text", "text": ""}}))
                return out_evs

            while True:
                item = await out_q.get()
                if item[0] == "tok":
                    dr, dc = decode_step(item[1], state)
                    if dr:
                        for s in open_block("thinking"):
                            yield s
                        yield ev("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "thinking_delta", "thinking": dr}})
                    if dc:
                        for s in open_block("text"):
                            yield s
                        yield ev("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": dc}})
                elif item[0] == "done":
                    if state["pending"]:
                        txt = tokenizer.decode(state["pending"], skip_special_tokens=False)
                        bt = "thinking" if state["in_think"] else "text"
                        for s in open_block(bt):
                            yield s
                        dkey = "thinking" if bt == "thinking" else "text"
                        dtype = "thinking_delta" if bt == "thinking" else "text_delta"
                        yield ev("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": dtype, dkey: txt}})
                    if cur_type is None:
                        for s in open_block("text"):
                            yield s
                    yield ev("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                    finish_reason, usage = item[1], item[2]
                    yield ev("message_delta", {
                        "type": "message_delta",
                        "delta": {"stop_reason": map_stop(finish_reason), "stop_sequence": None},
                        "usage": {"output_tokens": int(usage.get("completion_tokens", 0))},
                    })
                    yield ev("message_stop", {"type": "message_stop"})
                    break

        return StreamingResponse(anth_sse(), media_type="text/event-stream")

    return app


def load_qwen4_tokenizer(model_dir: str):
    import importlib.util, types
    from pathlib import Path
    p = Path(model_dir)
    tok_py = p / "tokenization_qwen4.py"
    if tok_py.exists():
        pkg = types.ModuleType("_qwen4_tok_pkg")
        pkg.__path__ = [str(p)]
        sys.modules["_qwen4_tok_pkg"] = pkg
        spec = importlib.util.spec_from_file_location("_qwen4_tok_pkg.tokenization_qwen4", tok_py)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod.Qwen4Tokenizer.from_pretrained(str(p))
    return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    default_model = os.environ.get("QWEN4_MODEL_DIR") or os.environ.get("MODEL_DIR") or os.path.expanduser("~/models/alibaba/Qwen4-35B-A3B")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=default_model)
    ap.add_argument("--model-name", default="Qwen4-35B-A3B")
    ap.add_argument("--dylib", default=os.path.join(base_dir, "build", "libqwen4_metal.dylib"))
    ap.add_argument("--metallib", default=os.path.join(base_dir, "build", "qwen4.metallib"))
    ap.add_argument("--max-ctx", type=int, default=24576)
    ap.add_argument("--mtp-depth", type=int, default=3)
    ap.add_argument("--v-draft", type=int, default=98304)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8097)
    args = ap.parse_args()

    t0 = time.perf_counter()
    tokenizer = load_qwen4_tokenizer(args.model_dir)
    engine = Qwen4MetalLib(args.dylib, args.model_dir, args.metallib, max_ctx=args.max_ctx)
    scheduler = Scheduler(engine, tokenizer, args.model_name, mtp_depth=args.mtp_depth, v_draft=args.v_draft)
    print(f"[server] Ready in {time.perf_counter() - t0:.2f}s on {args.host}:{args.port} (max_ctx={args.max_ctx}, mtp_depth={args.mtp_depth}, v_draft={args.v_draft})", flush=True)

    app = build_app(scheduler, tokenizer, args.model_name)

    def _shutdown(*_):
        scheduler.stop()
        engine.close()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)
    finally:
        scheduler.stop()
        engine.close()


if __name__ == "__main__":
    main()
