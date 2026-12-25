"""Qwen3.5 / Qwen3.8 / Qwen4 VL vision encoder (qwen3_5, qwen3_5_moe, qwen4_exp, qwen4_moe).

Covers:
  - Qwen3.8-27B-MLX-Serve-8bit        (qwen3_5, vision_tower.*)
  - Qwen3.8-Flash-Next-iQ-MLX-4.7bpw  (qwen4_exp, model.visual.*, no preprocessor_config.json)
  - Qwen4-35B-A3B                     (qwen4_moe, model.visual.*, custom Qwen4Tokenizer)
  - MiMo-V2.6-Distill-Qwen-9B-4bit    (qwen3_5, vision_tower.*)
  - Qwen3.6-35B-A3B-4bit              (qwen3_5_moe, vision_tower.*)
  - sabi-noema-1.5                    (qwen3_5, model.visual.*)
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np
from transformers import AutoTokenizer

from mlx_vlm.models.base import load_chat_template
from mlx_vlm.models.qwen3_vl.config import VisionConfig
from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import (
    Qwen3VLImageProcessor,
    Qwen3VLVideoProcessor,
    _video_group_timestamps,
)
from mlx_vlm.models.qwen3_vl.vision import VisionModel

from .base import (
    MM_TYPE_IMAGE,
    MM_TYPE_TEXT,
    MM_TYPE_VIDEO,
    BaseMultimodalEncoder,
    EncodeResult,
    MediaSpec,
    ParsedRequestMeta,
    apply_selective_quantization,
    detect_in_thinking,
    load_pil_image,
    load_selected_weights,
    load_video_frames,
    mlx_to_bf16_u16,
)

_VISION_PREFIXES = (
    "vision_tower.",
    "model.visual.",
    "model.language_model.visual.",
    "model.vision_tower.",
)

_SUPPORTED_VISION_TYPES = {
    "qwen3_vl",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_5_vision",
    "qwen3_5_moe_vision",
    "qwen4_exp",
    "qwen4_exp_vision",
    "qwen4",
    "qwen4_vision",
    "qwen4_moe",
    "qwen4_moe_vision",
}


def _load_qwen4_custom_tokenizer(model_dir: Path):
    """Load Qwen4Tokenizer from tokenization_qwen4.py + encoding_qwen4.py without xgrammar."""
    tok_py = model_dir / "tokenization_qwen4.py"
    pkg_name = f"_mms_qwen4_pkg_{abs(hash(str(model_dir))) & 0xFFFFFFFF:x}"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(model_dir)]
    sys.modules[pkg_name] = pkg

    # Pre-load encoding_qwen4 so relative import inside tokenization_qwen4 succeeds
    enc_py = model_dir / "encoding_qwen4.py"
    if enc_py.exists():
        enc_spec = importlib.util.spec_from_file_location(f"{pkg_name}.encoding_qwen4", enc_py)
        enc_mod = importlib.util.module_from_spec(enc_spec)
        sys.modules[enc_spec.name] = enc_mod
        enc_spec.loader.exec_module(enc_mod)

    tok_spec = importlib.util.spec_from_file_location(f"{pkg_name}.tokenization_qwen4", tok_py)
    tok_mod = importlib.util.module_from_spec(tok_spec)
    sys.modules[tok_spec.name] = tok_mod
    tok_spec.loader.exec_module(tok_mod)
    return tok_mod.Qwen4Tokenizer.from_pretrained(str(model_dir))


def _load_json_if_exists(path: Path) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def compute_qwen_mrope_positions(
    input_ids: List[int],
    *,
    image_grid_thw: Optional[np.ndarray],
    video_grid_thw: Optional[np.ndarray],
    spatial_merge_size: int,
    image_token_id: int,
    video_token_id: int,
    vision_start_token_id: int,
) -> Tuple[np.ndarray, int]:
    """Compute exact 3D M-RoPE position_ids [3, seq_len] and mrope_delta.

    Mirrors mlx_vlm.models.qwen3_5.language.LanguageModel.get_rope_index bit-for-bit.
    """
    seq_len = len(input_ids)
    if image_grid_thw is None and video_grid_thw is None:
        pos = np.broadcast_to(np.arange(seq_len, dtype=np.int32)[None, :], (3, seq_len)).copy()
        return pos, 0

    # Expand each video (t, h, w) into t rows of (1, h, w) to match per-group vision spans
    vid_rows: List[Tuple[int, int, int]] = []
    if video_grid_thw is not None and len(video_grid_thw) > 0:
        for t, h, w in np.asarray(video_grid_thw, dtype=np.int64).tolist():
            vid_rows.extend([(1, int(h), int(w))] * int(t))

    img_rows: List[Tuple[int, int, int]] = []
    if image_grid_thw is not None and len(image_grid_thw) > 0:
        img_rows = [(int(t), int(h), int(w)) for t, h, w in np.asarray(image_grid_thw, dtype=np.int64).tolist()]

    vision_tokens = [
        input_ids[idx + 1]
        for idx in range(seq_len - 1)
        if input_ids[idx] == vision_start_token_id
    ]
    image_nums = sum(tok == image_token_id for tok in vision_tokens)
    video_nums = sum(tok == video_token_id for tok in vision_tokens)

    if image_nums != len(img_rows):
        raise ValueError(
            f"M-RoPE mismatch: found {image_nums} image spans in input_ids vs {len(img_rows)} image grids"
        )
    if video_nums != len(vid_rows):
        raise ValueError(
            f"M-RoPE mismatch: found {video_nums} video group spans in input_ids vs {len(vid_rows)} video groups"
        )

    pos_chunks: List[np.ndarray] = []
    st = 0
    image_index = 0
    video_index = 0
    remain_images = image_nums
    remain_videos = video_nums

    for _ in range(image_nums + video_nums):
        if remain_images > 0:
            try:
                ed_image = input_ids.index(image_token_id, st)
            except ValueError:
                ed_image = seq_len + 1
        else:
            ed_image = seq_len + 1

        if remain_videos > 0:
            try:
                ed_video = input_ids.index(video_token_id, st)
            except ValueError:
                ed_video = seq_len + 1
        else:
            ed_video = seq_len + 1

        if ed_image < ed_video:
            t, h, w = img_rows[image_index]
            image_index += 1
            remain_images -= 1
            ed = ed_image
        else:
            t, h, w = vid_rows[video_index]
            video_index += 1
            remain_videos -= 1
            ed = ed_video

        llm_grid_t = t
        llm_grid_h = h // spatial_merge_size
        llm_grid_w = w // spatial_merge_size
        text_len = ed - st
        st_idx = int(pos_chunks[-1].max()) + 1 if pos_chunks else 0

        if text_len > 0:
            text_pos = np.broadcast_to(
                np.arange(text_len, dtype=np.int32)[None, :] + st_idx,
                (3, text_len),
            ).copy()
            pos_chunks.append(text_pos)

        t_index = np.broadcast_to(
            np.arange(llm_grid_t, dtype=np.int32)[:, None],
            (llm_grid_t, llm_grid_h * llm_grid_w),
        ).reshape(-1)
        h_index = np.broadcast_to(
            np.arange(llm_grid_h, dtype=np.int32)[None, :, None],
            (llm_grid_t, llm_grid_h, llm_grid_w),
        ).reshape(-1)
        w_index = np.broadcast_to(
            np.arange(llm_grid_w, dtype=np.int32)[None, None, :],
            (llm_grid_t, llm_grid_h, llm_grid_w),
        ).reshape(-1)

        vis_pos = np.stack([t_index, h_index, w_index], axis=0) + (text_len + st_idx)
        pos_chunks.append(vis_pos)
        st = ed + llm_grid_t * llm_grid_h * llm_grid_w

    if st < seq_len:
        st_idx = int(pos_chunks[-1].max()) + 1 if pos_chunks else 0
        tail_len = seq_len - st
        tail_pos = np.broadcast_to(
            np.arange(tail_len, dtype=np.int32)[None, :] + st_idx,
            (3, tail_len),
        ).copy()
        pos_chunks.append(tail_pos)

    if not pos_chunks:
        pos = np.zeros((3, seq_len), dtype=np.int32)
        return pos, 0

    position_ids = np.ascontiguousarray(np.concatenate(pos_chunks, axis=1).astype(np.int32))
    assert position_ids.shape == (3, seq_len), f"Unexpected position_ids shape {position_ids.shape}"
    mrope_delta = int(position_ids.max()) + 1 - seq_len
    return position_ids, mrope_delta


class QwenVLEncoder(BaseMultimodalEncoder):
    """Vision-only persistent MLX encoder for Qwen3.5 / Qwen3.8 / Qwen4 VL models."""

    family = "qwen_vl"
    modalities = ("image", "video")

    def __init__(self, model_dir: Path, config_dict: Dict[str, Any]):
        super().__init__(model_dir, config_dict)
        vcfg_raw = dict(config_dict.get("vision_config") or {})
        if vcfg_raw.get("model_type") not in _SUPPORTED_VISION_TYPES:
            vcfg_raw["model_type"] = "qwen3_5"
        self.vision_config = VisionConfig.from_dict(vcfg_raw)
        self.hidden_size = int(
            self.vision_config.out_hidden_size
            or (config_dict.get("text_config") or {}).get("hidden_size")
            or config_dict.get("hidden_size")
            or 0
        )

        # Special token IDs
        self.image_token_id = int(config_dict.get("image_token_id", 248056))
        self.video_token_id = int(config_dict.get("video_token_id", 248057))
        self.vision_start_token_id = int(config_dict.get("vision_start_token_id", 248053))
        self.vision_end_token_id = int(config_dict.get("vision_end_token_id", 248054))

        # 1. Load tokenizer (Qwen4 custom vs HF fast tokenizer)
        self.is_qwen4_custom_tok = (self.model_dir / "tokenization_qwen4.py").exists()
        if self.is_qwen4_custom_tok:
            self.tokenizer = _load_qwen4_custom_tokenizer(self.model_dir)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_dir), local_files_only=True
            )
            load_chat_template(self.tokenizer, self.model_dir)

        # 2. Build torch-free Qwen3VL image & video processors (works even if configs are absent!)
        proc_cfg = _load_json_if_exists(self.model_dir / "processor_config.json")
        img_cfg = _load_json_if_exists(self.model_dir / "preprocessor_config.json")
        if isinstance(proc_cfg.get("image_processor"), dict):
            merged_img = dict(proc_cfg["image_processor"])
            merged_img.update(img_cfg)
            img_cfg = merged_img
        img_cfg.setdefault("patch_size", self.vision_config.patch_size)
        img_cfg.setdefault("temporal_patch_size", self.vision_config.temporal_patch_size)
        img_cfg.setdefault("merge_size", self.vision_config.spatial_merge_size)
        img_cfg.setdefault("image_mean", [0.5, 0.5, 0.5])
        img_cfg.setdefault("image_std", [0.5, 0.5, 0.5])
        if "size" not in img_cfg and "max_pixels" not in img_cfg:
            img_cfg["size"] = {"shortest_edge": 65536, "longest_edge": 16777216}
        self.image_processor = Qwen3VLImageProcessor(**img_cfg)

        vid_cfg = _load_json_if_exists(self.model_dir / "video_preprocessor_config.json")
        if isinstance(proc_cfg.get("video_processor"), dict):
            merged_vid = dict(proc_cfg["video_processor"])
            merged_vid.update(vid_cfg)
            vid_cfg = merged_vid
        vid_cfg.setdefault("patch_size", self.vision_config.patch_size)
        vid_cfg.setdefault("temporal_patch_size", self.vision_config.temporal_patch_size)
        vid_cfg.setdefault("merge_size", self.vision_config.spatial_merge_size)
        vid_cfg.setdefault("image_mean", [0.5, 0.5, 0.5])
        vid_cfg.setdefault("image_std", [0.5, 0.5, 0.5])
        if "size" not in vid_cfg and "max_pixels" not in vid_cfg:
            vid_cfg["size"] = {"shortest_edge": 4096, "longest_edge": 25165824}
        self.video_processor = Qwen3VLVideoProcessor(**vid_cfg)

        # 3. Build VisionModel and load ONLY vision weights (NEVER LLM weights!)
        self.vision_tower = VisionModel(self.vision_config)
        raw_weights = load_selected_weights(
            self.model_dir,
            lambda k: k.startswith(_VISION_PREFIXES),
        )
        if not raw_weights:
            raise ValueError(f"No Qwen VL vision weights found in {self.model_dir}")

        in_ch = int(self.vision_config.in_channels)
        clean_weights: Dict[str, mx.array] = {}
        for k, v in raw_weights.items():
            for pfx in _VISION_PREFIXES:
                if k.startswith(pfx):
                    k = k[len(pfx) :]
                    break
            if "position_ids" in k:
                continue
            if k.endswith("patch_embed.proj.weight"):
                if v.ndim == 2:
                    c = self.vision_config
                    v = v.reshape(
                        c.hidden_size,
                        c.in_channels,
                        c.temporal_patch_size,
                        c.patch_size,
                        c.patch_size,
                    ).transpose(0, 2, 3, 4, 1)
                elif v.ndim == 5 and v.shape[-1] != in_ch and v.shape[1] == in_ch:
                    v = v.transpose(0, 2, 3, 4, 1)
            clean_weights[k] = v

        quant_cfg = config_dict.get("quantization") or config_dict.get("quantization_config")
        apply_selective_quantization(self.vision_tower, clean_weights, quant_cfg)
        self.vision_tower.load_weights(list(clean_weights.items()), strict=True)
        self.vision_tower.eval()
        mx.eval(self.vision_tower.parameters())
        self.vision_dtype = self._resolve_vision_dtype()

    def _resolve_vision_dtype(self):
        w = self.vision_tower.patch_embed.proj.weight
        if w.dtype in (mx.float16, mx.bfloat16, mx.float32):
            return w.dtype
        return mx.bfloat16

    def _render_base_ids(
        self, messages: List[Dict[str, Any]], meta: ParsedRequestMeta
    ) -> Tuple[List[int], bool]:
        if self.is_qwen4_custom_tok:
            kw: Dict[str, Any] = {
                "add_generation_prompt": meta.add_generation_prompt,
                "tokenize": True,
            }
            if meta.tools is not None:
                kw["tools"] = meta.tools
            if meta.enable_thinking is not None:
                kw["enable_thinking"] = meta.enable_thinking
            if meta.reasoning_effort is not None:
                kw["reasoning_effort"] = meta.reasoning_effort
            ids = self.tokenizer.apply_chat_template(messages, **kw)
            if not isinstance(ids, list):
                ids = list(ids)
            # Detect in_thinking from tail tokens
            tail_str = self.tokenizer.decode(ids[-16:], skip_special_tokens=False)
            return [int(x) for x in ids], detect_in_thinking(tail_str)

        kw = {
            "tokenize": False,
            "add_generation_prompt": meta.add_generation_prompt,
        }
        if meta.tools is not None:
            kw["tools"] = meta.tools
        if meta.enable_thinking is not None:
            kw["enable_thinking"] = meta.enable_thinking
        if meta.reasoning_effort is not None:
            re_raw = str(meta.reasoning_effort).strip().lower()
            if re_raw in ("none", "off"):
                if meta.enable_thinking is None:
                    kw["enable_thinking"] = False
            elif self.model_type == "qwen4_exp":
                if re_raw == "high":
                    kw["reasoning_effort"] = "xhigh"
                elif re_raw == "minimal":
                    kw["reasoning_effort"] = "low"
                elif re_raw in ("low", "medium", "xhigh"):
                    kw["reasoning_effort"] = re_raw
            else:
                kw["reasoning_effort"] = meta.reasoning_effort
        try:
            prompt_str = self.tokenizer.apply_chat_template(messages, **kw)
        except TypeError:
            kw.pop("enable_thinking", None)
            kw.pop("reasoning_effort", None)
            prompt_str = self.tokenizer.apply_chat_template(messages, **kw)
        ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
        return [int(x) for x in ids], detect_in_thinking(prompt_str)

    def _encode_vision_per_item(
        self, pixel_values: mx.array, grid_thw: mx.array
    ) -> Tuple[mx.array, List[mx.array]]:
        """Run vision_tower one grid item at a time (100% bit-exact, O(1 item) peak RAM)."""
        rows = grid_thw.tolist()
        if len(rows) <= 1:
            return self.vision_tower(pixel_values.astype(self.vision_dtype), grid_thw)

        feats: List[mx.array] = []
        ds_accum: List[List[mx.array]] = []
        offset = 0
        for row in rows:
            t, h, w = int(row[0]), int(row[1]), int(row[2])
            n_patches = t * h * w
            pv_slice = pixel_values[offset : offset + n_patches].astype(self.vision_dtype)
            offset += n_patches
            g_slice = mx.array([[t, h, w]], dtype=mx.int32)
            out_i, ds_i = self.vision_tower(pv_slice, g_slice)
            mx.eval(out_i, *ds_i)
            feats.append(out_i)
            if ds_i:
                if not ds_accum:
                    ds_accum = [[] for _ in ds_i]
                for li, d in enumerate(ds_i):
                    ds_accum[li].append(d)
            if n_patches >= 8192:
                mx.clear_cache()

        merged = mx.concatenate(feats, axis=0)
        ds_merged = [mx.concatenate(parts, axis=0) for parts in ds_accum]
        return merged, ds_merged

    def _per_image_max_pixels(
        self, images: List[MediaSpec], pil_images: List[Any], meta: ParsedRequestMeta
    ) -> List[Optional[int]]:
        """Determine per-image max_pixels respecting explicit overrides, detail, and batch budget."""
        factor = self.vision_config.patch_size * self.vision_config.spatial_merge_size
        px_per_tok = factor * factor  # 32*32 = 1024 px per LLM token
        default_cap = int(self.image_processor.max_pixels)

        # Compute per-image requested cap
        caps: List[int] = []
        for spec in images:
            if spec.max_pixels is not None and spec.max_pixels > 0:
                caps.append(int(spec.max_pixels))
            elif meta.max_image_pixels is not None and meta.max_image_pixels > 0:
                caps.append(int(meta.max_image_pixels))
            elif spec.detail == "low":
                caps.append(min(default_cap, 512 * 512))
            else:
                caps.append(default_cap)

        # Batch token budget protection (e.g. 10x 50MP face.jpeg!)
        env_budget = int(os.environ.get("MM_MAX_TOTAL_TOKENS", "24576"))
        budget = meta.max_total_mm_tokens
        if budget is None and len(images) > 1 and env_budget > 0:
            budget = env_budget

        if budget is not None and budget > 0 and len(images) > 0:
            est_tokens = 0
            for im, cap in zip(pil_images, caps):
                px = min(im.width * im.height, cap)
                est_tokens += max(1, math.ceil(px / px_per_tok))
            if est_tokens > budget:
                per_img_px = max(65536, (budget // len(images)) * px_per_tok)
                caps = [min(c, per_img_px) for c in caps]

        return caps

    def encode(
        self,
        messages: List[Dict[str, Any]],
        images: List[MediaSpec],
        videos: List[MediaSpec],
        audios: List[MediaSpec],
        meta: ParsedRequestMeta,
    ) -> EncodeResult:
        if audios:
            raise ValueError(f"Model family '{self.family}' ({self.model_type}) does not support audio inputs")

        base_ids, in_thinking = self._render_base_ids(messages, meta)
        merge_unit = self.vision_config.spatial_merge_size ** 2

        # 1. Process & encode images one-by-one (streams 10x 50MP batches with minimal RSS!)
        img_grid_thw: Optional[np.ndarray] = None
        img_feats: Optional[mx.array] = None
        img_ds: List[mx.array] = []
        img_token_counts: List[int] = []

        if images:
            if len(images) > 1:
                class _SizeProxy:
                    width = 4096
                    height = 4096
                caps = self._per_image_max_pixels(images, [_SizeProxy()] * len(images), meta)
            else:
                im0 = load_pil_image(images[0])
                caps = self._per_image_max_pixels(images, [im0], meta)
                im0.close()
                del im0

            grid_rows: List[List[int]] = []
            feat_list: List[mx.array] = []
            ds_accum: List[List[mx.array]] = []
            for spec, cap in zip(images, caps):
                pil_im = load_pil_image(spec, draft_max_pixels=cap)
                out = self.image_processor(images=[pil_im], max_pixels=cap)
                pil_im.close()
                del pil_im
                pv_i = mx.array(out["pixel_values"]).astype(self.vision_dtype)
                g_i = mx.array(out["image_grid_thw"], dtype=mx.int32)
                row = [int(x) for x in g_i[0].tolist()]
                grid_rows.append(row)
                img_token_counts.append((row[0] * row[1] * row[2]) // merge_unit)
                f_i, ds_i = self.vision_tower(pv_i, g_i)
                mx.eval(f_i, *ds_i)
                feat_list.append(f_i)
                if ds_i:
                    if not ds_accum:
                        ds_accum = [[] for _ in ds_i]
                    for li, d in enumerate(ds_i):
                        ds_accum[li].append(d)
                del pv_i, g_i, out
            if len(feat_list) > 1:
                gc.collect()
                mx.clear_cache()
            img_grid_thw = np.asarray(grid_rows, dtype=np.int32)
            img_feats = mx.concatenate(feat_list, axis=0) if len(feat_list) > 1 else feat_list[0]
            img_ds = [mx.concatenate(parts, axis=0) for parts in ds_accum]
            mx.eval(img_feats, *img_ds)

        # 2. Process & encode videos
        vid_grid_thw: Optional[np.ndarray] = None
        vid_feats: Optional[mx.array] = None
        vid_ds: List[mx.array] = []
        vid_group_specs: List[Tuple[List[float], int]] = []  # per video: (timestamps, frame_seqlen)

        if videos:
            vid_fps = meta.video_fps or 2.0
            max_frames = meta.max_video_frames or int(os.environ.get("MM_MAX_VIDEO_FRAMES", "32"))
            pv_list = []
            grid_list = []
            for spec in videos:
                vdata = load_video_frames(
                    spec,
                    default_fps=vid_fps,
                    min_frames=4,
                    max_frames=max_frames,
                    max_frame_pixels=1024 * 1024,
                )
                arr_tchw = vdata.to_numpy_tchw()
                v_meta = vdata.metadata_dict()
                for fr in vdata.frames:
                    fr.close()
                del vdata
                v_out = self.video_processor(videos=[arr_tchw])
                del arr_tchw
                v_pv = mx.array(v_out["pixel_values_videos"])
                v_g = mx.array(v_out["video_grid_thw"], dtype=mx.int32)
                pv_list.append(v_pv)
                grid_list.append(v_g)
                t, h, w = [int(x) for x in v_g[0].tolist()]
                frame_seqlen = (h * w) // merge_unit
                timestamps = _video_group_timestamps(
                    t,
                    self.video_processor.temporal_patch_size,
                    vid_fps,
                    metadata=v_meta,
                )
                vid_group_specs.append((timestamps, frame_seqlen))

            vid_pv = mx.concatenate(pv_list, axis=0)
            vid_grid_mx = mx.concatenate(grid_list, axis=0)
            vid_grid_thw = np.asarray(vid_grid_mx.tolist(), dtype=np.int32)
            vid_feats, vid_ds = self._encode_vision_per_item(vid_pv, vid_grid_mx)
            mx.eval(vid_feats, *vid_ds)

        # 3. Expand image & video placeholders in token space
        expanded_ids: List[int] = []
        img_cursor = 0
        vid_cursor = 0
        i = 0
        n_base = len(base_ids)
        while i < n_base:
            tok = base_ids[i]
            if tok == self.image_token_id:
                if img_cursor >= len(img_token_counts):
                    raise ValueError("More image placeholders in prompt than images provided")
                expanded_ids.extend([self.image_token_id] * img_token_counts[img_cursor])
                img_cursor += 1
                i += 1
            elif (
                tok == self.vision_start_token_id
                and i + 2 < n_base
                and base_ids[i + 1] == self.video_token_id
                and base_ids[i + 2] == self.vision_end_token_id
            ):
                if vid_cursor >= len(vid_group_specs):
                    raise ValueError("More video placeholders in prompt than videos provided")
                timestamps, frame_seqlen = vid_group_specs[vid_cursor]
                vid_cursor += 1
                for ts in timestamps:
                    ts_ids = self.tokenizer.encode(f"<{ts:.1f} seconds>", add_special_tokens=False)
                    expanded_ids.extend(int(x) for x in ts_ids)
                    expanded_ids.append(self.vision_start_token_id)
                    expanded_ids.extend([self.video_token_id] * frame_seqlen)
                    expanded_ids.append(self.vision_end_token_id)
                i += 3
            elif tok == self.video_token_id:
                if vid_cursor >= len(vid_group_specs):
                    raise ValueError("More video placeholders in prompt than videos provided")
                timestamps, frame_seqlen = vid_group_specs[vid_cursor]
                vid_cursor += 1
                for ts in timestamps:
                    ts_ids = self.tokenizer.encode(f"<{ts:.1f} seconds>", add_special_tokens=False)
                    expanded_ids.extend(int(x) for x in ts_ids)
                    expanded_ids.append(self.vision_start_token_id)
                    expanded_ids.extend([self.video_token_id] * frame_seqlen)
                    expanded_ids.append(self.vision_end_token_id)
                i += 1
            else:
                expanded_ids.append(tok)
                i += 1

        if img_cursor != len(img_token_counts):
            raise ValueError(
                f"Image placeholder count ({img_cursor}) != image inputs ({len(img_token_counts)})"
            )
        if vid_cursor != len(vid_group_specs):
            raise ValueError(
                f"Video placeholder count ({vid_cursor}) != video inputs ({len(vid_group_specs)})"
            )

        # 4. Build mm_positions, mm_embeds_bf16, mm_token_types, and optional deepstack
        input_ids_arr = np.asarray(expanded_ids, dtype=np.int32)
        seq_len = len(expanded_ids)
        mm_token_types = np.zeros(seq_len, dtype=np.uint8)
        img_pos = np.where(input_ids_arr == self.image_token_id)[0].astype(np.int32)
        vid_pos = np.where(input_ids_arr == self.video_token_id)[0].astype(np.int32)
        mm_token_types[img_pos] = MM_TYPE_IMAGE
        mm_token_types[vid_pos] = MM_TYPE_VIDEO

        pos_parts: List[np.ndarray] = []
        emb_parts: List[np.ndarray] = []
        ds_parts: List[List[np.ndarray]] = [[] for _ in self.vision_tower.deepstack_visual_indexes]

        if len(img_pos) > 0:
            assert img_feats is not None and img_feats.shape[0] == len(img_pos), (
                f"Image feature count {0 if img_feats is None else img_feats.shape[0]} != {len(img_pos)}"
            )
            pos_parts.append(img_pos)
            emb_parts.append(mlx_to_bf16_u16(img_feats))
            for li, d in enumerate(img_ds):
                ds_parts[li].append(mlx_to_bf16_u16(d))

        if len(vid_pos) > 0:
            assert vid_feats is not None and vid_feats.shape[0] == len(vid_pos), (
                f"Video feature count {0 if vid_feats is None else vid_feats.shape[0]} != {len(vid_pos)}"
            )
            pos_parts.append(vid_pos)
            emb_parts.append(mlx_to_bf16_u16(vid_feats))
            for li, d in enumerate(vid_ds):
                ds_parts[li].append(mlx_to_bf16_u16(d))

        if pos_parts:
            all_pos = np.concatenate(pos_parts, axis=0)
            all_emb = np.concatenate(emb_parts, axis=0)
            order = np.argsort(all_pos, kind="stable")
            mm_positions = np.ascontiguousarray(all_pos[order], dtype=np.int32)
            mm_embeds_bf16 = np.ascontiguousarray(all_emb[order], dtype=np.uint16)
            if ds_parts and ds_parts[0]:
                ds_layers_arr = np.asarray(self.vision_tower.deepstack_visual_indexes, dtype=np.int32)
                ds_stacked = np.stack(
                    [np.concatenate(layer_parts, axis=0)[order] for layer_parts in ds_parts],
                    axis=0,
                )
                ds_embeds_bf16 = np.ascontiguousarray(ds_stacked, dtype=np.uint16)
            else:
                ds_layers_arr = None
                ds_embeds_bf16 = None
        else:
            mm_positions = np.zeros((0,), dtype=np.int32)
            mm_embeds_bf16 = np.zeros((0, self.hidden_size), dtype=np.uint16)
            ds_layers_arr = None
            ds_embeds_bf16 = None

        # 5. Compute exact 3D M-RoPE position_ids & mrope_delta
        pos_3d, mrope_delta = compute_qwen_mrope_positions(
            expanded_ids,
            image_grid_thw=img_grid_thw,
            video_grid_thw=vid_grid_thw,
            spatial_merge_size=self.vision_config.spatial_merge_size,
            image_token_id=self.image_token_id,
            video_token_id=self.video_token_id,
            vision_start_token_id=self.vision_start_token_id,
        )

        return EncodeResult(
            input_ids=input_ids_arr,
            mm_positions=mm_positions,
            mm_embeds_bf16=mm_embeds_bf16,
            hidden_size=self.hidden_size,
            position_ids_3d=pos_3d,
            mrope_delta=mrope_delta,
            mm_token_types=mm_token_types,
            bidir_spans=None,
            deepstack_layers=ds_layers_arr,
            deepstack_embeds_bf16=ds_embeds_bf16,
            embeds_post_scale=False,
            in_thinking=in_thinking,
        )
