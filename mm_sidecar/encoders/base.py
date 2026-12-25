"""Common media decoding, OpenAI/Anthropic message normalization, selective
safetensors loading, and shared result types for metal-mm-sidecar."""

from __future__ import annotations

import base64
import gc
import io
import json
import math
import os
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.request import urlopen

import cv2
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image, ImageOps


def configure_mlx_memory() -> None:
    """Cap MLX's Metal allocator cache so the sidecar stays tightly under 2-3 GiB RSS."""
    limit_mb = int(os.environ.get("MM_MLX_CACHE_LIMIT_MB", "128"))
    try:
        mx.set_cache_limit(max(16, limit_mb) * 1024 * 1024)
    except Exception:
        pass


# Token modality type codes in mm_token_types (uint8[seq_len])
MM_TYPE_TEXT = 0
MM_TYPE_IMAGE = 1
MM_TYPE_VIDEO = 2
MM_TYPE_AUDIO = 3


@dataclass
class MediaSpec:
    """Normalized media payload extracted from an OpenAI/Anthropic content part."""

    kind: str  # "image" | "video" | "audio"
    url: Optional[str] = None
    raw_bytes: Optional[bytes] = None
    fmt: Optional[str] = None
    detail: Optional[str] = None  # "low" | "high" | "auto"
    frames: Optional[List[Any]] = None  # pre-extracted video frames (data URIs / paths / PIL)
    fps: Optional[float] = None
    max_pixels: Optional[int] = None


@dataclass
class VideoData:
    """Decoded video frames plus timing metadata for M-RoPE / timestamps."""

    frames: List[Image.Image]  # RGB PIL images, length T
    source_fps: float
    total_num_frames: int
    frames_indices: List[int]

    def to_numpy_thwc(self) -> np.ndarray:
        return np.stack([np.asarray(f, dtype=np.uint8) for f in self.frames], axis=0)

    def to_numpy_tchw(self) -> np.ndarray:
        return np.transpose(self.to_numpy_thwc(), (0, 3, 1, 2))

    def metadata_dict(self) -> Dict[str, Any]:
        return {
            "fps": float(self.source_fps),
            "total_num_frames": int(self.total_num_frames),
            "frames_indices": list(self.frames_indices),
            "duration": float(self.total_num_frames) / max(float(self.source_fps), 1e-6),
        }


@dataclass
class ParsedRequestMeta:
    """Generation & template parameters extracted from an HTTP request body."""

    in_thinking: bool = False
    stream: bool = False
    max_tokens: int = 2048
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: Optional[int] = None
    model: str = ""
    stop: List[str] = field(default_factory=list)
    tools: Optional[List[Dict[str, Any]]] = None
    enable_thinking: Optional[bool] = None
    reasoning_effort: Optional[Any] = None
    add_generation_prompt: bool = True
    max_image_pixels: Optional[int] = None
    max_total_mm_tokens: Optional[int] = None
    video_fps: Optional[float] = None
    max_video_frames: Optional[int] = None


@dataclass
class EncodeResult:
    """Encoded multimodal prompt ready for zero-copy transfer to C++20 Metal engine."""

    input_ids: np.ndarray  # int32[seq_len]
    mm_positions: np.ndarray  # int32[num_mm_tokens]
    mm_embeds_bf16: np.ndarray  # uint16[num_mm_tokens, hidden_size] (raw BF16 bits)
    hidden_size: int
    position_ids_3d: Optional[np.ndarray] = None  # int32[3, seq_len]
    mrope_delta: int = 0
    mm_token_types: Optional[np.ndarray] = None  # uint8[seq_len]
    bidir_spans: Optional[np.ndarray] = None  # int32[num_spans, 2]
    deepstack_layers: Optional[np.ndarray] = None  # int32[num_ds]
    deepstack_embeds_bf16: Optional[np.ndarray] = None  # uint16[num_ds, num_mm_tokens, hidden_size]
    embeds_post_scale: bool = False
    in_thinking: bool = False


def get_rss_mb() -> float:
    """Return current process resident memory in MiB (macOS ps rss)."""
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return float(int(out)) / 1024.0
    except Exception:
        import resource

        # ru_maxrss on macOS is bytes
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def mlx_to_bf16_u16(arr: mx.array) -> np.ndarray:
    """Convert an MLX array [N, H] (or [L, N, H]) to contiguous raw uint16 BF16 bits."""
    bf = arr.astype(mx.bfloat16)
    u16 = bf.view(mx.uint16)
    mx.eval(u16)
    return np.ascontiguousarray(np.array(u16, dtype=np.uint16))


def compute_bidir_spans(mm_token_types: np.ndarray, types=(MM_TYPE_IMAGE, MM_TYPE_VIDEO)) -> np.ndarray:
    """Find half-open [start, end) spans of contiguous vision tokens for bidirectional attention."""
    is_vis = np.isin(mm_token_types, types)
    spans: List[Tuple[int, int]] = []
    n = len(is_vis)
    i = 0
    while i < n:
        if is_vis[i]:
            start = i
            while i < n and is_vis[i]:
                i += 1
            spans.append((start, i))
        else:
            i += 1
    if not spans:
        return np.zeros((0, 2), dtype=np.int32)
    return np.asarray(spans, dtype=np.int32)


def read_safetensors_selected(
    shard_path: str | Path,
    key_filter: Callable[[str], bool],
) -> Dict[str, mx.array]:
    """Read ONLY tensors matching `key_filter` from a safetensors file via lazy MLX mmap.

    MLX's native C++ safetensors loader is lazy: unselected LLM tensors are discarded
    before evaluation without ever faulting their pages into RAM or allocating Metal buffers,
    avoiding any Python/libmalloc intermediate copies (~66 MB total overhead above raw weights!).
    """
    shard_dict = mx.load(str(shard_path))
    out = {k: v for k, v in shard_dict.items() if key_filter(k)}
    del shard_dict
    if out:
        mx.eval(out)
    return out


def load_selected_weights(
    model_dir: Path,
    key_filter: Callable[[str], bool],
) -> Dict[str, mx.array]:
    """Load ONLY tensors matching `key_filter` via exact-byte-range pread.

    CRITICAL: Never opens or reads LLM weight tensors! Works identically for
    sharded (model.safetensors.index.json) and single-file checkpoints.
    """
    model_dir = Path(model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    weights: Dict[str, mx.array] = {}

    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: Dict[str, str] = index["weight_map"]
        by_shard: Dict[str, set[str]] = {}
        for k, shard in weight_map.items():
            if key_filter(k):
                by_shard.setdefault(shard, set()).add(k)
        for shard, wanted_set in sorted(by_shard.items()):
            shard_path = model_dir / shard
            weights.update(read_safetensors_selected(shard_path, wanted_set.__contains__))
    else:
        st_files = sorted(model_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
        for st_path in st_files:
            weights.update(read_safetensors_selected(st_path, key_filter))

    return weights


def apply_selective_quantization(
    module: nn.Module,
    weights: Dict[str, mx.array],
    quant_cfg: Optional[Dict[str, Any]] = None,
    prefix: str = "",
) -> int:
    """Quantize ONLY sub-modules that actually have `.scales` in `weights`.

    Handles mixed checkpoints (e.g., Gemma4 where `embed_vision.embedding_projection`
    is 8-bit MLX quantized while `vision_tower.*` is BF16, or quantized Qwen VL towers).
    Returns number of quantized modules.
    """
    scale_keys = {k[: -len(".scales")] for k in weights if k.endswith(".scales")}
    if not scale_keys:
        return 0

    default_gs = int((quant_cfg or {}).get("group_size", 64))
    default_bits = int((quant_cfg or {}).get("bits", 8))
    default_mode = str((quant_cfg or {}).get("mode", "affine"))
    count = 0

    def _spec_for(path: str) -> Optional[Dict[str, Any]]:
        full_key = f"{prefix}{path}" if prefix else path
        if full_key not in scale_keys and path not in scale_keys:
            return None
        match_key = full_key if full_key in scale_keys else path
        # Check per-layer override in quant_cfg if present
        if isinstance(quant_cfg, dict):
            for cand in (match_key, path, f"model.{match_key}"):
                ov = quant_cfg.get(cand)
                if isinstance(ov, dict) and "bits" in ov:
                    return {
                        "group_size": int(ov.get("group_size", default_gs)),
                        "bits": int(ov.get("bits", default_bits)),
                        "mode": str(ov.get("mode", default_mode)),
                    }
        # Infer bits / group_size directly from weight & scales shapes if unambiguous
        w = weights.get(f"{match_key}.weight")
        s = weights.get(f"{match_key}.scales")
        b = weights.get(f"{match_key}.biases")
        bits = default_bits
        gs = default_gs
        mode = default_mode
        if w is not None and s is not None and w.ndim >= 2 and s.ndim >= 2:
            if b is None and s.dtype == mx.uint8:
                # mxfp4 / mxfp8
                mode = "mxfp4" if w.shape[-1] * 8 // s.shape[-1] == 16 else "mxfp8"
                bits = 4 if mode == "mxfp4" else 8
                gs = 32
            else:
                mode = "affine"
                # w.shape[-1] is packed uint32 count: dims = w.shape[-1] * 32 / bits
                # s.shape[-1] is num_groups = dims / gs
                # => (w.shape[-1] * 32) / (bits * gs) == s.shape[-1]
                ratio = (w.shape[-1] * 32) // max(s.shape[-1], 1)
                if ratio % default_gs == 0 and (ratio // default_gs) in (2, 3, 4, 6, 8):
                    bits = ratio // default_gs
                    gs = default_gs
                elif ratio % 64 == 0 and (ratio // 64) in (2, 3, 4, 6, 8):
                    bits = ratio // 64
                    gs = 64
                elif ratio % 32 == 0 and (ratio // 32) in (2, 3, 4, 6, 8):
                    bits = ratio // 32
                    gs = 32
        return {"group_size": gs, "bits": bits, "mode": mode}

    def _predicate(path: str, mod: nn.Module):
        nonlocal count
        if not hasattr(mod, "to_quantized"):
            return False
        spec = _spec_for(path)
        if spec is None:
            return False
        count += 1
        return spec

    nn.quantize(module, class_predicate=_predicate)
    return count


# ---------------------------------------------------------------------------
# Media Loading Helpers (Image / Video / Audio)
# ---------------------------------------------------------------------------

def _decode_data_uri(uri: str) -> Tuple[bytes, str]:
    header, _, payload = uri.partition(",")
    mime = header[5:].split(";", 1)[0] if header.startswith("data:") else ""
    if ";base64" in header:
        raw = base64.b64decode(payload)
    else:
        raw = payload.encode("utf-8")
    return raw, mime


def _read_bytes_from_url_or_path(url: str) -> Tuple[bytes, str]:
    if url.startswith("data:"):
        return _decode_data_uri(url)
    if url.startswith(("http://", "https://")):
        with urlopen(url, timeout=30) as resp:
            ctype = resp.headers.get("Content-Type", "")
            return resp.read(), ctype
    path = url[7:] if url.startswith("file://") else url
    with open(path, "rb") as f:
        return f.read(), Path(path).suffix.lstrip(".")


def load_pil_image(
    spec: MediaSpec | Image.Image | str,
    draft_max_pixels: Optional[int] = None,
) -> Image.Image:
    """Decode any MediaSpec / PIL.Image / path / data-URI / URL to RGB PIL.Image.

    When `draft_max_pixels` is set and a JPEG is >= 4x larger in area (e.g. 50 MP
    photos being downscaled to ~1-2 MP), uses libjpeg's DCT draft decode so peak
    RAM stays ~10 MB instead of 150+ MB per image.
    """
    def _open_and_convert(im: Image.Image) -> Image.Image:
        if (
            draft_max_pixels is not None
            and draft_max_pixels > 0
            and im.format == "JPEG"
            and im.width * im.height >= 4 * draft_max_pixels
        ):
            # Target >= 2x linear size of final cap so bicubic downscale retains full detail
            target_area = draft_max_pixels * 4
            scale = math.sqrt(target_area / float(im.width * im.height))
            if scale < 0.75:
                im.draft("RGB", (max(64, int(im.width * scale)), max(64, int(im.height * scale))))
        im = ImageOps.exif_transpose(im)
        rgb = im.convert("RGB")
        if rgb is not im:
            im.close()
        return rgb

    if isinstance(spec, Image.Image):
        return _open_and_convert(spec)
    if isinstance(spec, str):
        raw, _ = _read_bytes_from_url_or_path(spec)
        with Image.open(io.BytesIO(raw)) as im:
            return _open_and_convert(im)
    if spec.raw_bytes is not None:
        with Image.open(io.BytesIO(spec.raw_bytes)) as im:
            return _open_and_convert(im)
    if spec.url:
        raw, _ = _read_bytes_from_url_or_path(spec.url)
        with Image.open(io.BytesIO(raw)) as im:
            return _open_and_convert(im)
    raise ValueError("Image MediaSpec has neither raw_bytes nor url")


def load_video_frames(
    spec: MediaSpec,
    *,
    default_fps: float = 2.0,
    min_frames: int = 4,
    max_frames: int = 32,
    max_frame_pixels: Optional[int] = None,
) -> VideoData:
    """Load video frames from either pre-extracted `spec.frames` or an MP4/video URL/data-URI/file.

    Always writes `data:` URIs to a temp file so OpenCV / FFmpeg can seek properly.
    Uses fast random-access seeking when total frames >> max_frames.
    """
    fps = float(spec.fps) if (spec.fps is not None and spec.fps > 0) else float(default_fps)

    # Case 1: Pre-extracted frame list (e.g. video_url.frames = ["data:image/...", ...])
    if spec.frames is not None and len(spec.frames) > 0:
        pil_frames: List[Image.Image] = []
        raw_frames = list(spec.frames)
        total = len(raw_frames)
        if total > max_frames:
            idxs = np.linspace(0, total - 1, max_frames).round().astype(int).tolist()
        else:
            idxs = list(range(total))
        for idx in idxs:
            item = raw_frames[idx]
            if isinstance(item, dict):
                u = item.get("url") or item.get("image") or item.get("data")
                if u is None and isinstance(item.get("image_url"), dict):
                    u = item["image_url"].get("url")
                im = load_pil_image(u, draft_max_pixels=max_frame_pixels)
            else:
                im = load_pil_image(item, draft_max_pixels=max_frame_pixels)
            if max_frame_pixels is not None and max_frame_pixels > 0 and im.width * im.height > max_frame_pixels:
                sc = math.sqrt(max_frame_pixels / float(im.width * im.height))
                nw, nh = max(32, int(im.width * sc)), max(32, int(im.height * sc))
                im2 = im.resize((nw, nh), Image.Resampling.BICUBIC)
                im.close()
                im = im2
            pil_frames.append(im)
        return VideoData(
            frames=pil_frames,
            source_fps=fps,
            total_num_frames=total,
            frames_indices=idxs,
        )

    # Case 2: Video file / data URI / HTTP URL
    tmp_path: Optional[str] = None
    try:
        if spec.raw_bytes is not None:
            suffix = "." + (spec.fmt or "mp4").lstrip(".")
            fd, tmp_path = tempfile.mkstemp(prefix="mms-vid-", suffix=suffix)
            with os.fdopen(fd, "wb") as f:
                f.write(spec.raw_bytes)
            video_path = tmp_path
        elif spec.url:
            if spec.url.startswith("data:"):
                header, _, payload = spec.url.partition(",")
                mime = header[5:].split(";", 1)[0]
                ext = mime.split("/", 1)[1] if "/" in mime else "mp4"
                fd, tmp_path = tempfile.mkstemp(prefix="mms-vid-", suffix=f".{ext}")
                with os.fdopen(fd, "wb") as f:
                    if ";base64" in header:
                        # Stream-decode in 4 MiB base64-aligned chunks so 60+ MB videos don't spike heap RAM
                        chunk_sz = 4 * 1024 * 1024
                        carry = ""
                        n_pay = len(payload)
                        for off in range(0, n_pay, chunk_sz):
                            part = carry + payload[off : off + chunk_sz].replace("\n", "").replace("\r", "")
                            rem = len(part) & 3
                            if rem:
                                carry = part[-rem:]
                                part = part[:-rem]
                            else:
                                carry = ""
                            if part:
                                f.write(base64.b64decode(part))
                        if carry:
                            f.write(base64.b64decode(carry + "=" * ((4 - len(carry)) & 3)))
                    else:
                        f.write(payload.encode("utf-8"))
                video_path = tmp_path
            elif spec.url.startswith(("http://", "https://")):
                raw, ctype = _read_bytes_from_url_or_path(spec.url)
                ext = ctype.split("/", 1)[1].split(";", 1)[0] if "/" in ctype else "mp4"
                fd, tmp_path = tempfile.mkstemp(prefix="mms-vid-", suffix=f".{ext}")
                with os.fdopen(fd, "wb") as f:
                    f.write(raw)
                video_path = tmp_path
            else:
                video_path = spec.url[7:] if spec.url.startswith("file://") else spec.url
        else:
            raise ValueError("Video MediaSpec has neither frames, raw_bytes, nor url")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
        try:
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if not math.isfinite(src_fps) or src_fps <= 0:
                src_fps = 24.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

            if total_frames > 0:
                duration = total_frames / src_fps
                desired = int(round(duration * fps))
                n_sample = max(min(min_frames, total_frames), min(max_frames, max(desired, 1)))
                n_sample = min(n_sample, total_frames)
                indices = np.linspace(0, total_frames - 1, n_sample).round().astype(int).tolist()
                # Deduplicate while preserving order
                indices = list(dict.fromkeys(indices))

                frames: List[Image.Image] = []
                actual_indices: List[int] = []
                for idx in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        frames.append(Image.fromarray(rgb))
                        actual_indices.append(int(idx))
                if not frames:
                    raise ValueError(f"Video decoded 0 frames via cv2 seek: {video_path}")
                return VideoData(
                    frames=frames,
                    source_fps=src_fps,
                    total_num_frames=total_frames,
                    frames_indices=actual_indices,
                )
            else:
                # Fallback sequential read when container lacks frame count
                all_frames: List[Image.Image] = []
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    all_frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                if not all_frames:
                    raise ValueError(f"Video decoded 0 frames: {video_path}")
                total = len(all_frames)
                duration = total / src_fps
                n_sample = max(min(min_frames, total), min(max_frames, max(int(round(duration * fps)), 1)))
                indices = list(dict.fromkeys(np.linspace(0, total - 1, n_sample).round().astype(int).tolist()))
                return VideoData(
                    frames=[all_frames[i] for i in indices],
                    source_fps=src_fps,
                    total_num_frames=total,
                    frames_indices=indices,
                )
        finally:
            cap.release()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def load_audio_waveform(spec: MediaSpec, sample_rate: int = 16000) -> np.ndarray:
    """Decode any audio format (WAV/M4A/MP3/AAC/OGG/FLAC/base64) to mono float32 at `sample_rate`."""
    tmp_path: Optional[str] = None
    try:
        if spec.raw_bytes is not None:
            suffix = "." + (spec.fmt or "wav").lstrip(".")
            fd, tmp_path = tempfile.mkstemp(prefix="mms-aud-", suffix=suffix)
            with os.fdopen(fd, "wb") as f:
                f.write(spec.raw_bytes)
            src_path = tmp_path
        elif spec.url:
            if spec.url.startswith("data:"):
                raw, mime = _decode_data_uri(spec.url)
                ext = mime.split("/", 1)[1].split(";", 1)[0] if "/" in mime else (spec.fmt or "wav")
                if ext in ("mpeg", "x-mpeg"):
                    ext = "mp3"
                elif ext in ("x-m4a", "mp4"):
                    ext = "m4a"
                elif ext in ("x-wav", "wave"):
                    ext = "wav"
                fd, tmp_path = tempfile.mkstemp(prefix="mms-aud-", suffix=f".{ext}")
                with os.fdopen(fd, "wb") as f:
                    f.write(raw)
                src_path = tmp_path
            elif spec.url.startswith(("http://", "https://")):
                raw, _ = _read_bytes_from_url_or_path(spec.url)
                fd, tmp_path = tempfile.mkstemp(prefix="mms-aud-", suffix=".bin")
                with os.fdopen(fd, "wb") as f:
                    f.write(raw)
                src_path = tmp_path
            else:
                src_path = spec.url[7:] if spec.url.startswith("file://") else spec.url
        else:
            raise ValueError("Audio MediaSpec has neither raw_bytes nor url")

        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            src_path,
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            str(int(sample_rate)),
            "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0 or not proc.stdout:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise ValueError(f"ffmpeg failed decoding audio ({src_path}): {err}")
        wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        if wav.size == 0:
            raise ValueError("Decoded audio waveform is empty")
        return wav
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# OpenAI / Anthropic Request Normalization
# ---------------------------------------------------------------------------

def _extract_image_spec(part: Dict[str, Any]) -> MediaSpec:
    # OpenAI: {"type": "image_url", "image_url": {"url": "...", "detail": "..."}} or string
    # Also {"type": "input_image", "image_url": "..."}
    # Also {"type": "image", "image": "..."} or Anthropic {"type": "image", "source": {...}}
    detail = None
    max_pixels = part.get("max_pixels")
    if "image_url" in part:
        iu = part["image_url"]
        if isinstance(iu, dict):
            url = iu.get("url")
            detail = iu.get("detail")
            if max_pixels is None:
                max_pixels = iu.get("max_pixels")
            return MediaSpec(kind="image", url=url, detail=detail, max_pixels=max_pixels)
        if isinstance(iu, str):
            return MediaSpec(kind="image", url=iu, detail=part.get("detail"), max_pixels=max_pixels)
    if "source" in part and isinstance(part["source"], dict):
        src = part["source"]
        stype = src.get("type")
        if stype == "base64" and src.get("data"):
            return MediaSpec(
                kind="image",
                raw_bytes=base64.b64decode(src["data"]),
                fmt=(src.get("media_type") or "image/png").split("/")[-1],
                detail=part.get("detail"),
                max_pixels=max_pixels,
            )
        if stype == "url" and src.get("url"):
            return MediaSpec(kind="image", url=src["url"], detail=part.get("detail"), max_pixels=max_pixels)
    for key in ("image", "url", "path"):
        val = part.get(key)
        if isinstance(val, str) and val:
            return MediaSpec(kind="image", url=val, detail=part.get("detail"), max_pixels=max_pixels)
    if isinstance(part.get("base64"), str):
        return MediaSpec(
            kind="image",
            raw_bytes=base64.b64decode(part["base64"]),
            detail=part.get("detail"),
            max_pixels=max_pixels,
        )
    raise ValueError(f"Unsupported image content part format: {list(part.keys())}")


def _extract_video_spec(part: Dict[str, Any]) -> MediaSpec:
    fps = part.get("fps")
    if "video_url" in part:
        vu = part["video_url"]
        if isinstance(vu, dict):
            if fps is None:
                fps = vu.get("fps")
            if "frames" in vu and isinstance(vu["frames"], list):
                return MediaSpec(kind="video", frames=vu["frames"], fps=fps)
            if vu.get("url"):
                return MediaSpec(kind="video", url=vu["url"], fps=fps)
        elif isinstance(vu, str):
            return MediaSpec(kind="video", url=vu, fps=fps)
    if "frames" in part and isinstance(part["frames"], list):
        return MediaSpec(kind="video", frames=part["frames"], fps=fps)
    if "video" in part:
        v = part["video"]
        if isinstance(v, list):
            return MediaSpec(kind="video", frames=v, fps=fps)
        if isinstance(v, dict):
            if "frames" in v:
                return MediaSpec(kind="video", frames=v["frames"], fps=v.get("fps", fps))
            if v.get("url"):
                return MediaSpec(kind="video", url=v["url"], fps=v.get("fps", fps))
        if isinstance(v, str):
            return MediaSpec(kind="video", url=v, fps=fps)
    if isinstance(part.get("url"), str):
        return MediaSpec(kind="video", url=part["url"], fps=fps)
    raise ValueError(f"Unsupported video content part format: {list(part.keys())}")


def _extract_audio_spec(part: Dict[str, Any]) -> MediaSpec:
    if "input_audio" in part and isinstance(part["input_audio"], dict):
        ia = part["input_audio"]
        data = ia.get("data")
        fmt = ia.get("format", "wav")
        if isinstance(data, str):
            if data.startswith("data:"):
                return MediaSpec(kind="audio", url=data, fmt=fmt)
            return MediaSpec(kind="audio", raw_bytes=base64.b64decode(data), fmt=fmt)
        if ia.get("url"):
            return MediaSpec(kind="audio", url=ia["url"], fmt=fmt)
    if "audio_url" in part:
        au = part["audio_url"]
        if isinstance(au, dict) and au.get("url"):
            return MediaSpec(kind="audio", url=au["url"], fmt=au.get("format"))
        if isinstance(au, str):
            return MediaSpec(kind="audio", url=au)
    if "source" in part and isinstance(part["source"], dict):
        src = part["source"]
        if src.get("data"):
            return MediaSpec(
                kind="audio",
                raw_bytes=base64.b64decode(src["data"]),
                fmt=(src.get("media_type") or "audio/wav").split("/")[-1],
            )
        if src.get("url"):
            return MediaSpec(kind="audio", url=src["url"])
    for key in ("audio", "url", "path"):
        val = part.get(key)
        if isinstance(val, str) and val:
            return MediaSpec(kind="audio", url=val)
    raise ValueError(f"Unsupported audio content part format: {list(part.keys())}")


def parse_request_payload(
    req: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[MediaSpec], List[MediaSpec], List[MediaSpec], ParsedRequestMeta]:
    """Parse an OpenAI /v1/chat/completions or Anthropic /v1/messages JSON payload.

    Returns:
        canonical_messages: list of chat messages where every multimodal part is
            canonicalized to {"type": "image"}, {"type": "video"}, {"type": "audio"}
            (accepted natively by ALL 5 model families' chat templates!).
        images: ordered list of image MediaSpecs matching image part order
        videos: ordered list of video MediaSpecs matching video part order
        audios: ordered list of audio MediaSpecs matching audio part order
        meta: ParsedRequestMeta with generation & template parameters
    """
    endpoint = str(req.get("_endpoint") or req.get("endpoint") or "/v1/chat/completions")
    body = req
    if "raw_body" in req and isinstance(req["raw_body"], str):
        body = json.loads(req["raw_body"])
        # Allow top-level overrides from sidecar wrapper
        for k in ("max_image_pixels", "max_total_mm_tokens", "video_fps", "max_video_frames"):
            if k in req and req[k] is not None and req[k] != 0:
                body.setdefault(k, req[k])

    meta = ParsedRequestMeta()
    meta.stream = bool(body.get("stream", False))
    mt = body.get("max_completion_tokens")
    if mt is None:
        mt = body.get("max_tokens")
    if mt is not None:
        meta.max_tokens = max(1, int(mt))
    if body.get("temperature") is not None:
        meta.temperature = float(body["temperature"])
    if body.get("top_p") is not None:
        meta.top_p = float(body["top_p"])
    if body.get("top_k") is not None:
        meta.top_k = int(body["top_k"])
    if body.get("seed") is not None:
        meta.seed = int(body["seed"])
    if isinstance(body.get("model"), str):
        meta.model = body["model"]

    stop = body.get("stop") or body.get("stop_sequences")
    if isinstance(stop, str) and stop:
        meta.stop = [stop]
    elif isinstance(stop, list):
        meta.stop = [str(s) for s in stop if isinstance(s, str) and s]

    # Tools normalization (OpenAI or Anthropic)
    raw_tools = body.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        norm_tools = []
        for t in raw_tools:
            if not isinstance(t, dict):
                continue
            if t.get("type") == "function" and isinstance(t.get("function"), dict):
                norm_tools.append(t)
            elif "name" in t and "input_schema" in t:
                # Anthropic tool format -> OpenAI function tool format
                norm_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": t["name"],
                            "description": t.get("description", ""),
                            "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                        },
                    }
                )
            else:
                norm_tools.append(t)
        if norm_tools:
            meta.tools = norm_tools

    # Thinking / reasoning knobs
    ctk = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
    if "enable_thinking" in body:
        meta.enable_thinking = bool(body["enable_thinking"])
    elif "enable_thinking" in ctk:
        meta.enable_thinking = bool(ctk["enable_thinking"])
    elif isinstance(body.get("thinking"), dict):
        t_type = body["thinking"].get("type")
        if t_type == "enabled":
            meta.enable_thinking = True
        elif t_type == "disabled":
            meta.enable_thinking = False
    elif isinstance(body.get("thinking"), bool):
        meta.enable_thinking = body["thinking"]

    if "reasoning_effort" in body and body["reasoning_effort"] is not None:
        meta.reasoning_effort = body["reasoning_effort"]
    elif "reasoning_effort" in ctk and ctk["reasoning_effort"] is not None:
        meta.reasoning_effort = ctk["reasoning_effort"]
    elif isinstance(body.get("reasoning"), dict) and body["reasoning"].get("effort") is not None:
        meta.reasoning_effort = body["reasoning"]["effort"]

    if "add_generation_prompt" in body:
        meta.add_generation_prompt = bool(body["add_generation_prompt"])

    for attr in ("max_image_pixels", "max_total_mm_tokens", "max_video_frames"):
        val = body.get(attr)
        if val is not None and int(val) > 0:
            setattr(meta, attr, int(val))
    if body.get("video_fps") is not None and float(body["video_fps"]) > 0:
        meta.video_fps = float(body["video_fps"])

    # Build canonical messages list
    raw_messages = list(body.get("messages") or [])
    # Anthropic top-level `system` field
    if endpoint.endswith("/messages") or "system" in body:
        sys_val = body.get("system")
        if isinstance(sys_val, str) and sys_val:
            raw_messages.insert(0, {"role": "system", "content": sys_val})
        elif isinstance(sys_val, list) and sys_val:
            raw_messages.insert(0, {"role": "system", "content": sys_val})

    # Also support direct prompt + media lists mode: {"prompt": "...", "images": [...], ...}
    if not raw_messages and "prompt" in body:
        content_parts: List[Dict[str, Any]] = []
        for im in body.get("images") or []:
            content_parts.append({"type": "image_url", "image_url": im if isinstance(im, dict) else {"url": im}})
        for vid in body.get("videos") or []:
            content_parts.append({"type": "video_url", "video_url": vid if isinstance(vid, dict) else {"url": vid}})
        for aud in body.get("audio") or body.get("audios") or []:
            content_parts.append({"type": "audio_url", "audio_url": aud if isinstance(aud, dict) else {"url": aud}})
        content_parts.append({"type": "text", "text": str(body["prompt"])})
        raw_messages = [{"role": "user", "content": content_parts}]

    canonical_messages: List[Dict[str, Any]] = []
    images: List[MediaSpec] = []
    videos: List[MediaSpec] = []
    audios: List[MediaSpec] = []

    for msg in raw_messages:
        if not isinstance(msg, dict):
            continue
        new_msg = dict(msg)
        content = msg.get("content")
        if isinstance(content, list):
            new_parts: List[Dict[str, Any]] = []
            for part in content:
                if isinstance(part, str):
                    new_parts.append({"type": "text", "text": part})
                    continue
                if not isinstance(part, dict):
                    continue
                ptype = str(part.get("type") or "")
                if ptype in ("text", "input_text") or (not ptype and "text" in part):
                    new_parts.append({"type": "text", "text": str(part.get("text") or "")})
                elif ptype in ("image_url", "input_image", "image") or "image_url" in part or "image" in part:
                    images.append(_extract_image_spec(part))
                    new_parts.append({"type": "image"})
                elif ptype in ("video_url", "input_video", "video") or "video_url" in part or "video" in part:
                    videos.append(_extract_video_spec(part))
                    new_parts.append({"type": "video"})
                elif (
                    ptype in ("input_audio", "audio_url", "audio")
                    or "input_audio" in part
                    or "audio_url" in part
                    or "audio" in part
                ):
                    audios.append(_extract_audio_spec(part))
                    new_parts.append({"type": "audio"})
                elif ptype == "tool_use":
                    # Anthropic assistant tool_use -> preserve text/tool_calls handling if needed
                    tcs = list(new_msg.get("tool_calls") or [])
                    tcs.append(
                        {
                            "id": part.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": part.get("name", ""),
                                "arguments": part.get("input", {}),
                            },
                        }
                    )
                    new_msg["tool_calls"] = tcs
                elif ptype == "tool_result":
                    # Anthropic tool_result -> tool message
                    tr_content = part.get("content", "")
                    if isinstance(tr_content, list):
                        for sub in tr_content:
                            if isinstance(sub, dict) and sub.get("type") == "text":
                                new_parts.append({"type": "text", "text": str(sub.get("text", ""))})
                            elif isinstance(sub, dict) and sub.get("type") in ("image", "image_url"):
                                images.append(_extract_image_spec(sub))
                                new_parts.append({"type": "image"})
                    else:
                        new_parts.append({"type": "text", "text": str(tr_content)})
                else:
                    # Unknown part: pass through text if present
                    if "text" in part:
                        new_parts.append({"type": "text", "text": str(part["text"])})
            new_msg["content"] = new_parts
        canonical_messages.append(new_msg)

    return canonical_messages, images, videos, audios, meta


def detect_in_thinking(rendered_prompt: str) -> bool:
    """Detect whether the rendered prompt ends inside an open thinking block."""
    tail = rendered_prompt[-64:]
    for open_tag, close_tag in (
        ("<think>", "</think>"),
        ("<|thought|>", "<|/thought|>"),
        ("<|channel>thought", "<channel|>"),
        ("<|content_thought|>", "<|end_message|>"),
    ):
        o = tail.rfind(open_tag)
        if o != -1:
            c = tail.rfind(close_tag)
            if c < o:
                return True
    return False


class BaseMultimodalEncoder:
    """Interface implemented by all 5 model family encoders."""

    family: str = "base"
    modalities: Tuple[str, ...] = ("image",)

    def __init__(self, model_dir: Path, config_dict: Dict[str, Any]):
        self.model_dir = Path(model_dir)
        self.config_dict = config_dict
        self.model_type: str = str(config_dict.get("model_type", ""))
        self.hidden_size: int = int(
            config_dict.get("hidden_size")
            or (config_dict.get("text_config") or {}).get("hidden_size")
            or 0
        )

    def encode(
        self,
        messages: List[Dict[str, Any]],
        images: List[MediaSpec],
        videos: List[MediaSpec],
        audios: List[MediaSpec],
        meta: ParsedRequestMeta,
    ) -> EncodeResult:
        raise NotImplementedError
