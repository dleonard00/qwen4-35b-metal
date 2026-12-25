"""Multimodal encoder registry & auto-detection for metal-mm-sidecar."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Dict, Optional

import mlx.core as mx

from .base import BaseMultimodalEncoder, configure_mlx_memory

_FAMILY_BY_MODEL_TYPE = {
    # Qwen3.5 / Qwen3.8 / Qwen4 VL family
    "qwen3_vl": "qwen_vl",
    "qwen3_vl_moe": "qwen_vl",
    "qwen3_5": "qwen_vl",
    "qwen3_5_moe": "qwen_vl",
    "qwen4": "qwen_vl",
    "qwen4_exp": "qwen_vl",
    "qwen4_moe": "qwen_vl",
    # DeepSeek-V4.1 family
    "deepseek_v41": "deepseek_v41",
    # Gemma 4 family
    "gemma4": "gemma4",
    "gemma4_unified": "gemma4",
    # MiMo-V2.6 family
    "mimo_v2": "mimo_v2",
    # Inkling-2 family
    "inkling2": "inkling2",
    "inkling2_loop": "inkling2",
}


def detect_family(model_dir: Path, config_dict: Optional[Dict[str, Any]] = None) -> str:
    if config_dict is None:
        config_dict = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    model_type = str(config_dict.get("model_type", "")).lower()
    if model_type in _FAMILY_BY_MODEL_TYPE:
        return _FAMILY_BY_MODEL_TYPE[model_type]
    # Fallback heuristics
    if "qwen" in model_type and "vision_config" in config_dict:
        return "qwen_vl"
    if "gemma4" in model_type:
        return "gemma4"
    if "mimo" in model_type:
        return "mimo_v2"
    if "inkling2" in model_type:
        return "inkling2"
    if "deepseek" in model_type and "vision_config" in config_dict:
        return "deepseek_v41"
    raise ValueError(
        f"Unsupported model_type '{model_type}' in {model_dir}/config.json; "
        f"supported: {sorted(_FAMILY_BY_MODEL_TYPE)}"
    )


def create_encoder(model_dir: str | Path, family: Optional[str] = None) -> BaseMultimodalEncoder:
    configure_mlx_memory()
    model_path = Path(model_dir)
    config_dict = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    fam = family or detect_family(model_path, config_dict)

    if fam == "qwen_vl":
        from .qwen_vl import QwenVLEncoder

        enc: BaseMultimodalEncoder = QwenVLEncoder(model_path, config_dict)
    elif fam == "deepseek_v41":
        from .deepseek_v41 import DeepSeekV41Encoder

        enc = DeepSeekV41Encoder(model_path, config_dict)
    elif fam == "gemma4":
        from .gemma4 import Gemma4Encoder

        enc = Gemma4Encoder(model_path, config_dict)
    elif fam == "mimo_v2":
        from .mimo_v2 import MiMoV2Encoder

        enc = MiMoV2Encoder(model_path, config_dict)
    elif fam == "inkling2":
        from .inkling2 import Inkling2Encoder

        enc = Inkling2Encoder(model_path, config_dict)
    else:
        raise ValueError(f"Unknown encoder family: {fam}")

    gc.collect()
    mx.clear_cache()
    return enc
