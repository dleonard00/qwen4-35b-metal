#!/usr/bin/env python3
"""Prompt-only persistent tokenizer + request parser helper for qwen4-http (C++20 native server).

Called ONCE per HTTP request (zero involvement during token decode/SSE!):
- Loads Qwen4Tokenizer once in parallel with C++ Metal engine init (3-Way Parallel Cold Start!)
- Exact full-prompt LRU cache (128 entries)
- Bit-exact <|im_end|>\n<|im_start|> turn-boundary prefix LRU cache (64 entries -> <0.3ms warm 16K tokenize!)
- Supports OpenAI /v1/chat/completions, /v1/completions, and Anthropic /v1/messages!
"""
import importlib.util
import json
import sys
import time
import types
from collections import OrderedDict
from pathlib import Path


def load_qwen4_tokenizer(model_dir: str):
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
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)


def main():
    if len(sys.argv) < 2:
        sys.exit(2)
    tok = load_qwen4_tokenizer(sys.argv[1])
    exact_lru: OrderedDict[str, list[int]] = OrderedDict()
    prefix_lru: OrderedDict[str, list[int]] = OrderedDict()
    exact_chars = 0
    prefix_chars = 0
    MAX_EXACT_ENTRIES = 128
    MAX_PREFIX_ENTRIES = 64
    MAX_LRU_CHARS = 262144            # ~64K tokens; never pin 1M-token prompts in LRU!
    MAX_EXACT_TOTAL_CHARS = 16 * 1024 * 1024
    MAX_PREFIX_TOTAL_CHARS = 8 * 1024 * 1024
    TURN_SEP = "<|im_end|>\n<|im_start|>"

    _EFFORT_ALIASES = {
        "off": "off", "none": "off", "disabled": "off",
        "low": "low", "minimal": "low",
        "high": "high", "medium": "high", "moderate": "high",
        "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh", "ultra": "xhigh",
    }

    def put_exact(key: str, val: list[int]) -> None:
        nonlocal exact_chars
        if len(key) > MAX_LRU_CHARS:
            return
        if key in exact_lru:
            exact_lru.move_to_end(key)
            return
        exact_lru[key] = val
        exact_chars += len(key)
        while len(exact_lru) > MAX_EXACT_ENTRIES or exact_chars > MAX_EXACT_TOTAL_CHARS:
            old_k, _ = exact_lru.popitem(last=False)
            exact_chars -= len(old_k)

    def put_prefix(key: str, val: list[int]) -> None:
        nonlocal prefix_chars
        if len(key) > MAX_LRU_CHARS:
            return
        if key in prefix_lru:
            prefix_lru.move_to_end(key)
            return
        prefix_lru[key] = val
        prefix_chars += len(key)
        while len(prefix_lru) > MAX_PREFIX_ENTRIES or prefix_chars > MAX_PREFIX_TOTAL_CHARS:
            old_k, _ = prefix_lru.popitem(last=False)
            prefix_chars -= len(old_k)

    def encode_cached(prompt_str: str) -> list[int]:
        if len(prompt_str) > MAX_LRU_CHARS:
            return tok.encode(prompt_str, add_special_tokens=False)

        hit = exact_lru.get(prompt_str)
        if hit is not None:
            exact_lru.move_to_end(prompt_str)
            return hit

        ids = None
        if len(prompt_str) >= 1024:
            # Move 37 R6: Two-Level Bit-Exact Prefix LRU (Level 1: <|im_end|> turn, Level 2: \n\n doc boundary!)
            split_idx = prompt_str.rfind(TURN_SEP)
            turn_end = (split_idx + len("<|im_end|>")) if split_idx > 256 else -1
            # 1. Check Level-1 turn-boundary HIT first (multi-turn chat)
            if turn_end > 256:
                pfx1 = prompt_str[:turn_end]
                p_ids = prefix_lru.get(pfx1)
                if p_ids is not None:
                    prefix_lru.move_to_end(pfx1)
                    ids = p_ids + tok.encode(prompt_str[turn_end:], add_special_tokens=False)
            # 2. Check Level-2 double-newline (\n\n) document-prefix boundary (single-turn RAG / warm 4K & 16K!)
            search_hi = split_idx if split_idx > 256 else max(0, len(prompt_str) - 32)
            cut = prompt_str.rfind("\n\n", 256, max(256, search_hi - 8))
            if ids is None and cut > 512:
                pfx2 = prompt_str[:cut + 2]
                sfx2 = prompt_str[cut + 2:]
                p_ids2 = prefix_lru.get(pfx2)
                if p_ids2 is not None:
                    prefix_lru.move_to_end(pfx2)
                    ids = p_ids2 + tok.encode(sfx2, add_special_tokens=False)
                else:
                    p_ids2 = tok.encode(pfx2, add_special_tokens=False)
                    put_prefix(pfx2, p_ids2)
                    ids = p_ids2 + tok.encode(sfx2, add_special_tokens=False)
                # Also cache Level-1 turn boundary for future multi-turn continuations (zero extra encode!)
                if turn_end > cut + 2:
                    t_pfx = prompt_str[:turn_end]
                    if t_pfx not in prefix_lru:
                        put_prefix(t_pfx, p_ids2 + tok.encode(prompt_str[cut + 2:turn_end], add_special_tokens=False))
            elif ids is None and turn_end > 256:
                pfx1 = prompt_str[:turn_end]
                p_ids = tok.encode(pfx1, add_special_tokens=False)
                put_prefix(pfx1, p_ids)
                ids = p_ids + tok.encode(prompt_str[turn_end:], add_special_tokens=False)

        if ids is None:
            ids = tok.encode(prompt_str, add_special_tokens=False)

        put_exact(prompt_str, ids)
        return ids

    def resolve_thinking_kwargs(body: dict, default_enable_thinking):
        chat_kwargs = body.get("chat_template_kwargs")
        if not isinstance(chat_kwargs, dict):
            chat_kwargs = {}
        enable_thinking = None
        if "enable_thinking" in body and body["enable_thinking"] is not None:
            enable_thinking = bool(body["enable_thinking"])
        elif "enable_thinking" in chat_kwargs and chat_kwargs["enable_thinking"] is not None:
            enable_thinking = bool(chat_kwargs["enable_thinking"])
        elif isinstance(body.get("thinking"), dict):
            t_type = body["thinking"].get("type")
            if t_type == "enabled":
                enable_thinking = True
            elif t_type == "disabled":
                enable_thinking = False
        elif isinstance(body.get("thinking"), bool):
            enable_thinking = body["thinking"]

        raw_effort = body.get("reasoning_effort")
        if raw_effort is None:
            raw_effort = chat_kwargs.get("reasoning_effort")
        if raw_effort is None and isinstance(body.get("reasoning"), dict):
            raw_effort = body["reasoning"].get("effort")
        reasoning_effort = None
        if isinstance(raw_effort, str) and raw_effort.strip():
            key = raw_effort.strip().lower()
            reasoning_effort = _EFFORT_ALIASES.get(key, key)

        if enable_thinking is None and reasoning_effort is None:
            enable_thinking = default_enable_thinking

        kw = {}
        if enable_thinking is not None:
            kw["enable_thinking"] = enable_thinking
        if reasoning_effort is not None:
            kw["reasoning_effort"] = reasoning_effort
        if "preserve_thinking" in chat_kwargs and chat_kwargs["preserve_thinking"] is not None:
            kw["preserve_thinking"] = bool(chat_kwargs["preserve_thinking"])
        return kw

    def normalize_tools(raw_tools):
        if not isinstance(raw_tools, list) or not raw_tools:
            return None
        out = []
        for t in raw_tools:
            if not isinstance(t, dict):
                continue
            if t.get("type") == "function" and isinstance(t.get("function"), dict):
                out.append(t)
            elif "name" in t and "input_schema" in t:
                out.append({
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                    },
                })
            else:
                out.append(t)
        return out or None

    def parse_messages(raw_msgs, sys_val=None):
        messages = []
        if sys_val:
            if isinstance(sys_val, list):
                sys_txt = "".join(b.get("text", "") for b in sys_val if isinstance(b, dict) and b.get("type") == "text")
            else:
                sys_txt = str(sys_val)
            if sys_txt:
                messages.append({"role": "system", "content": sys_txt})
        for m in raw_msgs:
            role = m.get("role", "user")
            c = m.get("content")
            if c is None:
                c = ""
            elif isinstance(c, list):
                parts = []
                for part in c:
                    if isinstance(part, dict):
                        if part.get("type") in ("image_url", "image"):
                            raise ValueError("qwen4-metal bare-metal engine is text-only; multimodal image inputs are unsupported.")
                        if part.get("type") == "text":
                            parts.append(part.get("text", ""))
                c = "".join(parts)
            msg = {"role": role, "content": str(c)}
            for k in ("tool_calls", "tool_call_id", "name", "reasoning_content"):
                if k in m and m[k] is not None:
                    msg[k] = m[k]
            messages.append(msg)
        return messages

    sys.stdout.write(json.dumps({"ready": True}) + "\n")
    sys.stdout.flush()

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            ep = req.get("endpoint", "chat")
            body = json.loads(req.get("body", "{}"))

            stream = bool(body.get("stream", False))
            temperature = float(body.get("temperature", 0.6))
            top_p = float(body.get("top_p", 0.95))
            top_k = int(body.get("top_k", 20 if temperature > 0 else 1))
            seed = int(body.get("seed") or int(time.time_ns() & 0xFFFFFFFF))
            model_id = str(body.get("model") or "Qwen4-35B-A3B")
            stop_raw = body.get("stop") or body.get("stop_sequences")
            if isinstance(stop_raw, str):
                stops = [stop_raw] if stop_raw else []
            elif isinstance(stop_raw, list):
                stops = [str(x) for x in stop_raw if x]
            else:
                stops = []

            if ep == "completions":
                max_tokens = int(body.get("max_tokens") or 512)
                p_raw = body.get("prompt", "")
                if isinstance(p_raw, list):
                    p_str = str(p_raw[0]) if p_raw else ""
                else:
                    p_str = str(p_raw)
                ids = encode_cached(p_str)
                in_think = False
            elif ep == "anthropic":
                max_tokens = int(body.get("max_tokens") or 512)
                t_kw = resolve_thinking_kwargs(body, default_enable_thinking=False)
                tools = normalize_tools(body.get("tools"))
                messages = parse_messages(body.get("messages") or [], body.get("system"))
                try:
                    prompt_str = tok.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True,
                        tools=tools, **t_kw,
                    )
                except TypeError:
                    prompt_str = tok.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                ids = encode_cached(prompt_str)
                in_think = prompt_str.rstrip().endswith("<think>")
            else:
                max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
                t_kw = resolve_thinking_kwargs(body, default_enable_thinking=None)
                tools = normalize_tools(body.get("tools"))
                messages = parse_messages(body.get("messages") or [])
                try:
                    prompt_str = tok.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True,
                        tools=tools, **t_kw,
                    )
                except TypeError:
                    prompt_str = tok.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                ids = encode_cached(prompt_str)
                in_think = prompt_str.rstrip().endswith("<think>")

            resp = {
                "ok": True,
                "ids": ids,
                "in_think": in_think,
                "stream": stream,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                "model": model_id,
                "stop": stops,
            }
        except Exception as e:
            resp = {"ok": False, "error": str(e)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
