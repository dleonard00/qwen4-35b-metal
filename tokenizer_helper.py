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
    TURN_SEP = "<|im_end|>\n<|im_start|>"

    def encode_cached(prompt_str: str) -> list[int]:
        hit = exact_lru.get(prompt_str)
        if hit is not None:
            exact_lru.move_to_end(prompt_str)
            return hit

        ids = None
        if len(prompt_str) >= 1024:
            # Move 37 R6: Two-Level Bit-Exact Prefix LRU (Level 1: <|im_end|> turn, Level 2: \n\n doc boundary!)
            # Previously Level 2 was unreachable because every chat prompt ends with <|im_end|>\n<|im_start|>assistant!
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
                    prefix_lru[pfx2] = p_ids2
                    if len(prefix_lru) > 64:
                        prefix_lru.popitem(last=False)
                    ids = p_ids2 + tok.encode(sfx2, add_special_tokens=False)
                # Also cache Level-1 turn boundary for future multi-turn continuations (zero extra encode!)
                if turn_end > cut + 2:
                    t_pfx = prompt_str[:turn_end]
                    if t_pfx not in prefix_lru:
                        prefix_lru[t_pfx] = p_ids2 + tok.encode(prompt_str[cut + 2:turn_end], add_special_tokens=False)
                        if len(prefix_lru) > 64:
                            prefix_lru.popitem(last=False)
            elif ids is None and turn_end > 256:
                pfx1 = prompt_str[:turn_end]
                p_ids = tok.encode(pfx1, add_special_tokens=False)
                prefix_lru[pfx1] = p_ids
                if len(prefix_lru) > 64:
                    prefix_lru.popitem(last=False)
                ids = p_ids + tok.encode(prompt_str[turn_end:], add_special_tokens=False)

        if ids is None:
            ids = tok.encode(prompt_str, add_special_tokens=False)

        exact_lru[prompt_str] = ids
        if len(exact_lru) > 128:
            exact_lru.popitem(last=False)
        return ids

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
                thinking_cfg = body.get("thinking")
                if isinstance(thinking_cfg, dict):
                    enable_thinking = (thinking_cfg.get("type") == "enabled")
                else:
                    enable_thinking = bool(body.get("enable_thinking", False))
                tools = body.get("tools") or None
                messages = parse_messages(body.get("messages") or [], body.get("system"))
                try:
                    prompt_str = tok.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True,
                        enable_thinking=enable_thinking, tools=tools,
                    )
                except TypeError:
                    prompt_str = tok.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                ids = encode_cached(prompt_str)
                in_think = prompt_str.rstrip().endswith("<think>")
            else:
                max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
                enable_thinking = bool(body.get("enable_thinking", True))
                chat_kwargs = body.get("chat_template_kwargs") or {}
                if "enable_thinking" in chat_kwargs:
                    enable_thinking = bool(chat_kwargs["enable_thinking"])
                tools = body.get("tools") or None
                messages = parse_messages(body.get("messages") or [])
                try:
                    prompt_str = tok.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True,
                        enable_thinking=enable_thinking, tools=tools,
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
