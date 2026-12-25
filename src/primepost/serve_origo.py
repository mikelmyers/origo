"""OpenAI-compatible HTTP server for native Gen 7 D0 / Origo (`PrimeLM`) checkpoints.

Exposes `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` (non-streaming and SSE
streaming) so Primordia's `ChatEndpointAnswerer`, `tool_loop.py`, `origo_gate.py`, and standard
OpenAI SDK clients can talk directly to Origo v0.1 on CPU or GPU with zero extra dependencies.

Features:
  - Translates OpenAI `messages` (`system`, `user`, `assistant` + `tool_calls`, `tool`) and
    `tools` JSON schemas into Origo's trained native special-token chat & `<|tool_call_start|>`
    format (`primetok.specials` + `primepost.format`).
  - Splits `<|think_start|>...<|think_end|>` into `message.reasoning_content` and parses
    `<|tool_call_start|>{...}<|tool_call_end|>` (plus structured JSON tool fallbacks when
    `tools` are supplied) into OpenAI `message.tool_calls`.
  - Prefix KV-cache reuse across multi-turn conversations via `Cache.truncate(...)`, reporting
    `usage.prompt_tokens_details.cached_tokens`.
  - Keeps `router` and `RMSNorm` weights in FP32 while running 2D/3D linear/MoE weights in BF16
    with `torch.amp.autocast` (`~23 tok/s` decode on 16-core EPYC CPU in `~2.5 GiB` RAM).

Example:
    python -m primepost.serve_origo \
      --weights /data/weights/origo/v0.1/origo_v0.1_bf16.pt \
      --tokenizer /data/weights/origo/v0.1/primetok-d0-64k.json \
      --host 127.0.0.1 --port 8090 --model-name origo-v0.1
"""
from __future__ import annotations

import argparse
import dataclasses
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

# Ensure gen7/ is importable when run directly
_GEN7_ROOT = Path(__file__).resolve().parents[1]
if str(_GEN7_ROOT) not in sys.path:
    sys.path.insert(0, str(_GEN7_ROOT))

import torch
import torch.nn.functional as F

from primelm.model import Cache, Config, PrimeLM
from primetok.bpe import Tokenizer
from primetok.specials import ID as SPECIAL_ID, text_of

from primepost.format import (
    ASSISTANT_ALLOWED_SPECIALS,
    DEFAULT_SYSTEM_PROMPT,
    DIRECT_SYSTEM_PROMPT,
    FastEncoder,
    RECORD_SPECIALS,
    SYSTEM_ALLOWED_SPECIALS,
    decode_with_specials,
    encode_with_specials,
    make_fast_encode,
)
def _strip_orig_mod(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {PrimeLM._strip_orig_mod(k): v for k, v in sd.items()}


def _config_from_dict(cfg_dict: dict[str, Any]) -> Config:
    valid_fields = {f.name for f in dataclasses.fields(Config)}
    filtered = {k: v for k, v in cfg_dict.items() if k in valid_fields}
    if not filtered:
        raise ValueError("Config dictionary contains no valid PrimeLM Config fields.")
    if "rope_dims" in filtered and filtered["rope_dims"] is not None:
        filtered["rope_dims"] = tuple(filtered["rope_dims"])
    cfg = Config(**filtered)
    cfg.validate()
    return cfg


def _torch_load_cpu(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


THINK_START = text_of("think_start")
THINK_END = text_of("think_end")
TOOL_CALL_START = text_of("tool_call_start")
TOOL_CALL_END = text_of("tool_call_end")

_THINK_PAIR_RE = re.compile(re.escape(THINK_START) + r"(.*?)" + re.escape(THINK_END), re.S)
_TOOL_PAIR_RE = re.compile(re.escape(TOOL_CALL_START) + r"(.*?)" + re.escape(TOOL_CALL_END), re.S)


# ---------------------------------------------------------------------------
# Compact tool schema rendering & prompt formatting
# ---------------------------------------------------------------------------
def _compact_param_type(prop: Mapping[str, Any]) -> str:
    t = str(prop.get("type", "any"))
    if "enum" in prop and isinstance(prop["enum"], list):
        vals = "|".join(json.dumps(v) for v in prop["enum"])
        return f"{t}({vals})"
    if t == "array" and isinstance(prop.get("items"), Mapping):
        return f"array[{_compact_param_type(prop['items'])}]"
    return t


def format_tools_block(tools: Sequence[Mapping[str, Any]]) -> str:
    """Render OpenAI `tools` definitions into compact JSON schemas matching Origo's SFT/Hermes format."""
    if not tools:
        return ""
    lines = ["You have access to the following functions (JSON schemas):"]
    for t in tools:
        fn = t.get("function") if isinstance(t, Mapping) else None
        if not isinstance(fn, Mapping):
            continue
        name = str(fn.get("name", "")).strip()
        if not name:
            continue
        compact_fn = {
            "name": name,
            "description": " ".join(str(fn.get("description", "")).split()),
            "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
        }
        lines.append(json.dumps(compact_fn, ensure_ascii=False, separators=(",", ":")))
    lines.append("")
    lines.append(
        "To call a function, respond with a valid JSON object matching the schema inside "
        f"{TOOL_CALL_START}{{\"name\": \"<fn>\", \"arguments\": {{...}}}}{TOOL_CALL_END}. "
        "Pass only parameters defined in the schema with exact key names and types. "
        "Wait for the tool result before stating computed values or claiming you checked/logged notes."
    )
    return "\n".join(lines)


def build_origo_prompt_ids(
    fast_enc: FastEncoder,
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    enable_thinking: bool | None = None,
    max_prompt_len: int = 3584,
) -> list[int]:
    """Convert OpenAI `messages` + `tools` into Origo's exact native token ID sequence."""
    sys_parts: list[str] = []
    turns: list[Mapping[str, Any]] = []
    for m in messages:
        role = str(m.get("role", "")).strip().lower()
        if role == "system":
            c = str(m.get("content") or "").strip()
            if c:
                sys_parts.append(c)
        else:
            turns.append(m)

    if not sys_parts:
        if enable_thinking is False:
            sys_parts.append(DIRECT_SYSTEM_PROMPT)
        else:
            sys_parts.append(DEFAULT_SYSTEM_PROMPT)
    elif THINK_START not in "\n".join(sys_parts):
        # Keep system prefix invariant across adaptive-thinking turns for high KV-cache hit rates.
        sys_parts.append(f"Use {THINK_START}...{THINK_END} for brief step-by-step verification when needed.")

    if tools:
        sys_parts.append(format_tools_block(tools))

    sys_text = "\n\n".join(p for p in sys_parts if p)
    sys_toks = [
        SPECIAL_ID["system"],
        *encode_with_specials(fast_enc, sys_text, allowed_specials=SYSTEM_ALLOWED_SPECIALS),
        SPECIAL_ID["turn_end"],
    ]

    turn_chunks: list[list[int]] = []
    for msg in turns:
        role = str(msg.get("role", "")).strip().lower()
        content = msg.get("content")
        text = "" if content is None else str(content)
        if role == "user":
            body = encode_with_specials(fast_enc, text, allowed_specials=RECORD_SPECIALS)
            turn_chunks.append([SPECIAL_ID["user"], *body, SPECIAL_ID["turn_end"]])
        elif role == "assistant":
            parts: list[str] = []
            if text.strip():
                parts.append(text.strip())
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if not isinstance(tc, Mapping):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                    tname = str(fn.get("name", "")).strip()
                    targs_raw = fn.get("arguments", "{}")
                    if isinstance(targs_raw, str):
                        try:
                            targs_obj = json.loads(targs_raw)
                        except Exception:
                            targs_obj = {}
                    elif isinstance(targs_raw, Mapping):
                        targs_obj = dict(targs_raw)
                    else:
                        targs_obj = {}
                    call_json = json.dumps({"name": tname, "arguments": targs_obj}, ensure_ascii=False, sort_keys=True)
                    parts.append(f"{TOOL_CALL_START}{call_json}{TOOL_CALL_END}")
            full_asst = "\n".join(parts)
            body = encode_with_specials(fast_enc, full_asst, allowed_specials=ASSISTANT_ALLOWED_SPECIALS)
            turn_chunks.append([SPECIAL_ID["assistant"], *body, SPECIAL_ID["turn_end"]])
        elif role == "tool":
            tname = str(msg.get("name") or "").strip()
            payload = f"{tname}: {text}" if (tname and not text.lstrip().startswith("{")) else text
            body = encode_with_specials(fast_enc, payload, allowed_specials=frozenset())
            turn_chunks.append([
                SPECIAL_ID["tool_result_start"],
                *body,
                SPECIAL_ID["tool_result_end"],
                SPECIAL_ID["turn_end"],
            ])

    # Keep system turn + most recent turns within `max_prompt_len` (always ending with `<|assistant|>`).
    budget = max(64, int(max_prompt_len) - 2 - len(sys_toks))
    kept: list[list[int]] = []
    used = 0
    for ch in reversed(turn_chunks):
        if used + len(ch) <= budget:
            kept.append(ch)
            used += len(ch)
        else:
            if not kept:
                # Truncate single oversized turn cleanly in the middle
                avail = max(32, budget - 2)
                kept.append([ch[0], *ch[1 : 1 + avail // 2], *ch[-(avail - avail // 2 + 1) :]])
            break
    kept.reverse()

    ids: list[int] = [SPECIAL_ID["doc_start"], *sys_toks]
    for ch in kept:
        ids.extend(ch)
    ids.append(SPECIAL_ID["assistant"])
    return ids


# ---------------------------------------------------------------------------
# Output parsing (`<|think_start|>` + `<|tool_call_start|>`)
# ---------------------------------------------------------------------------
def _try_parse_json_object(raw: str) -> dict[str, Any] | None:
    s = raw.strip()
    if not s:
        return None
    # Strip optional markdown code fences
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Try balancing first `{ ... }`
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(s)):
        ch = s[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(s[start : idx + 1])
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        return None
    return None


def _coerce_tool_call(obj: Mapping[str, Any], allowed_names: set[str] | None, idx: int) -> dict[str, Any] | None:
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    name = name.strip()
    if allowed_names is not None and name not in allowed_names:
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
            args_str = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            args_str = args
    elif isinstance(args, Mapping):
        args_str = json.dumps(dict(args), ensure_ascii=False, separators=(",", ":"))
    else:
        args_str = "{}"
    return {
        "id": f"call_{uuid.uuid4().hex[:8]}_{idx}",
        "type": "function",
        "function": {"name": name, "arguments": args_str},
    }


def parse_origo_completion(
    decoded_with_specials: str,
    *,
    allowed_tool_names: set[str] | None = None,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Split decoded Origo output into `(visible_content, reasoning_content, openai_tool_calls)`."""
    text = decoded_with_specials

    # 1. Extract `<|think_start|>...<|think_end|>` blocks
    reasoning_parts: list[str] = []

    def _collect_think(m: re.Match[str]) -> str:
        body = m.group(1).strip()
        if body:
            reasoning_parts.append(body)
        return ""

    text = _THINK_PAIR_RE.sub(_collect_think, text)
    if THINK_START in text:
        before, after = text.split(THINK_START, 1)
        if after.strip():
            reasoning_parts.append(after.strip())
        text = before
    text = text.replace(THINK_END, "")

    # 2. Extract native `<|tool_call_start|>...<|tool_call_end|>` blocks
    tool_calls: list[dict[str, Any]] = []

    def _collect_tool(m: re.Match[str]) -> str:
        obj = _try_parse_json_object(m.group(1))
        if obj is not None:
            tc = _coerce_tool_call(obj, allowed_tool_names, len(tool_calls))
            if tc is not None:
                tool_calls.append(tc)
                return ""
        return m.group(0)

    text = _TOOL_PAIR_RE.sub(_collect_tool, text)

    # Handle unclosed `<|tool_call_start|>{...}` if generation stopped right after `}`
    if TOOL_CALL_START in text:
        before, after = text.split(TOOL_CALL_START, 1)
        obj = _try_parse_json_object(after)
        if obj is not None:
            tc = _coerce_tool_call(obj, allowed_tool_names, len(tool_calls))
            if tc is not None:
                tool_calls.append(tc)
                text = before

    # 3. Fallback: if tools were provided and model emitted a bare JSON tool call matching a known tool
    if not tool_calls and allowed_tool_names:
        cand = _try_parse_json_object(text)
        if cand is not None and isinstance(cand.get("name"), str) and cand["name"].strip() in allowed_tool_names:
            tc = _coerce_tool_call(cand, allowed_tool_names, 0)
            if tc is not None:
                tool_calls.append(tc)
                # Remove that JSON object span from visible text
                start = text.find("{")
                if start >= 0:
                    text = text[:start].strip()

    # 4. Clean stray control markers from visible text
    for tok_name in ("doc_start", "doc_end", "turn_end", "assistant", "user", "system", "tool_call_start", "tool_call_end"):
        text = text.replace(text_of(tok_name), "")
    visible = text.strip()
    reasoning = "\n\n".join(reasoning_parts).strip()
    return visible, reasoning, tool_calls


# ---------------------------------------------------------------------------
# Native `PrimeLM` Runtime with Prefix KV-Cache Reuse
# ---------------------------------------------------------------------------
class OrigoEngine:
    """Thread-safe native `PrimeLM` inference engine with single-slot prefix KV-cache reuse."""

    def __init__(
        self,
        weights_path: Path,
        tokenizer_path: Path,
        *,
        device: str = "auto",
        dtype: str = "bf16",
        num_threads: int = 0,
        max_cache_len: int | None = None,
        use_cuda_graph: bool = True,
    ) -> None:
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        if self.device.type == "cpu":
            eff_threads = int(num_threads) if num_threads > 0 else min(8, os.cpu_count() or 4)
            torch.set_num_threads(eff_threads)

        dtype_norm = dtype.strip().lower()
        self.use_q8 = dtype_norm in ("q8", "int8", "q8_0")
        self.use_bf16 = dtype_norm in ("bf16", "bfloat16")
        self.tok = Tokenizer.load(Path(tokenizer_path))
        self.fast_enc = make_fast_encode(self.tok)

        t0 = time.monotonic()
        raw = _torch_load_cpu(Path(weights_path))
        if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
            sd = _strip_orig_mod(raw["model"])
            cfg = _config_from_dict(raw["config"])
        else:
            raise ValueError(f"Expected wrapped PrimeLM checkpoint with 'model' and 'config' in {weights_path}")

        self.max_seq_len = int(min(cfg.max_seq_len, max_cache_len)) if max_cache_len else int(cfg.max_seq_len)
        self.q8_runtime = None
        if self.use_q8:
            if self.device.type != "cpu":
                raise ValueError("dtype='q8' is a CPU-only backend; use --device cpu or --dtype bf16 on CUDA.")
            from primepost.cpu_q8 import OrigoCPUQ8Runtime

            tmp_model = PrimeLM(cfg).to(torch.bfloat16)
            for name, mod in tmp_model.named_modules():
                if "router" in name or "norm" in name.lower():
                    mod.to(torch.float32)
            missing, unexpected = tmp_model.load_clean_state_dict(sd, strict=False)
            bad_missing = [k for k in missing if not k.endswith(("cos", "sin"))]
            if bad_missing or unexpected:
                raise RuntimeError(f"Checkpoint mismatch: missing={bad_missing[:4]}, unexpected={unexpected[:4]}")
            tmp_model.eval()
            self.q8_runtime = OrigoCPUQ8Runtime(tmp_model, max_seq_len=self.max_seq_len, num_threads=num_threads)
            del tmp_model, sd, raw
            self.model = None
            self.head_w = None
            self.model_dtype = torch.float32
            self.use_cuda_autocast = False
            self.kv_dtype = torch.float32
            self._cache = None
            self._cached_ids = []
            self._lock = threading.Lock()
            self.load_seconds = round(time.monotonic() - t0, 2)
            return

        self.model = PrimeLM(cfg)
        if self.use_bf16:
            self.model = self.model.to(torch.bfloat16)
            for name, mod in self.model.named_modules():
                if "router" in name or "norm" in name.lower():
                    mod.to(torch.float32)
        missing, unexpected = self.model.load_clean_state_dict(sd, strict=False)
        bad_missing = [k for k in missing if not k.endswith(("cos", "sin"))]
        if bad_missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch: missing={bad_missing[:4]}, unexpected={unexpected[:4]}")
        self.model = self.model.to(self.device)
        self.model.eval()
        has_cc = bool(shutil.which("gcc") or shutil.which("cc") or os.environ.get("CC"))
        self.model.set_backends(
            expert_kernel=("triton" if has_cc else "grouped") if self.device.type == "cuda" else "loop",
            attn_backend="sdpa",
            loss_backend="auto",
        )
        self.head_w = PrimeLM._unwrap_submod(self.model.head).weight
        self.model_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        if self.head_w.dtype != self.model_dtype:
            self.head_w = self.head_w.to(self.model_dtype)
        self.use_cuda_autocast = self.device.type == "cuda" and self.use_bf16
        self.use_cuda_graph = bool(use_cuda_graph) and self.device.type == "cuda"
        self._cuda_graph_decoder: Any = None
        self.kv_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        self._cache: Cache | None = None
        self._cached_ids: list[int] = []
        self._lock = threading.Lock()
        self.load_seconds = round(time.monotonic() - t0, 2)

    def _ensure_cache(self) -> Cache:
        if self._cache is None:
            self._cache = self.model.new_cache(
                max_len=self.max_seq_len,
                batch_size=1,
                dtype=self.kv_dtype,
                device=self.device,
            )
            self._cached_ids = []
        return self._cache

    def _sample_next(
        self,
        logits: torch.Tensor,
        *,
        temperature: float,
        top_p: float,
        rep_penalty: float,
        seen: list[int],
        gen: torch.Generator | None,
    ) -> int:
        l = logits.clone()
        if rep_penalty > 1.0 and seen:
            idx = torch.tensor(list(set(seen[-192:])), dtype=torch.long, device=l.device)
            vals = l[idx]
            l[idx] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
        if temperature <= 0.0:
            return int(l.argmax().item())
        l = l / float(temperature)
        if 0.0 < top_p < 1.0:
            sorted_l, sorted_i = torch.sort(l, descending=True)
            probs = F.softmax(sorted_l, dim=-1)
            cum = torch.cumsum(probs, dim=-1)
            mask = (cum - probs) > top_p
            sorted_l = sorted_l.masked_fill(mask, float("-inf"))
            probs = F.softmax(sorted_l, dim=-1)
            pick = int(torch.multinomial(probs, 1, generator=gen).item())
            return int(sorted_i[pick].item())
        probs = F.softmax(l, dim=-1)
        return int(torch.multinomial(probs, 1, generator=gen).item())

    def generate_stream(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        rep_penalty: float = 1.05,
        seed: int | None = None,
        stop_strings: Sequence[str] = (),
    ) -> Iterator[dict[str, Any]]:
        """Yield token events (`type='token'`) and a final summary event (`type='done'`)."""
        with self._lock:
            t_start = time.monotonic()
            if len(prompt_ids) >= self.max_seq_len:
                prompt_ids = [prompt_ids[0], *prompt_ids[-(self.max_seq_len - 2) :]]
            eff_max = max(1, min(int(max_new_tokens), self.max_seq_len - len(prompt_ids)))

            # Prefix KV-cache matching: keep up to `len(prompt_ids) - 1` so we always run at least 1 token
            # to produce the fresh next-token logits.
            common = 0
            limit = min(len(self._cached_ids), len(prompt_ids) - 1)
            while common < limit and self._cached_ids[common] == prompt_ids[common]:
                common += 1

            self._cached_ids = self._cached_ids[:common]
            to_prefill = prompt_ids[common:]

            rng: torch.Generator | None = None
            if seed is not None and temperature > 0.0:
                rng = torch.Generator(device=self.device)
                rng.manual_seed(int(seed))

            if self.q8_runtime is not None:
                self.q8_runtime.truncate(common)
                logits_np = self.q8_runtime.prefill(to_prefill)
                logits = torch.from_numpy(logits_np)
                cache = None
            else:
                cache = self._ensure_cache()
                cache.truncate(common)
                x = torch.tensor([to_prefill], dtype=torch.long, device=self.device)
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_cuda_autocast):
                        out = self.model(
                            x, cache=cache, mtp_active=False, return_logits=False, return_hidden=True, collect_stats=False
                        )
                        h_last = out["hidden"][0, -1, :]
                        logits = F.linear(h_last, self.head_w).float()
            self._cached_ids.extend(to_prefill)
            prefill_end_len = len(self._cached_ids)
            t_prefill = time.monotonic() - t_start

            use_graph_now = False
            if self.q8_runtime is None and self.use_cuda_graph and cache is not None:
                has_extra_doc = len(prompt_ids) > 1 and (SPECIAL_ID["doc_start"] in prompt_ids[1:])
                if not has_extra_doc:
                    try:
                        if self._cuda_graph_decoder is None or not self._cuda_graph_decoder.matches_cache(cache):
                            from primepost.cuda_graph import CUDAGraphDecoder

                            self._cuda_graph_decoder = CUDAGraphDecoder(self.model, self.head_w, cache)
                        use_graph_now = True
                    except Exception:
                        self.use_cuda_graph = False
                        use_graph_now = False

            stop_ids = {SPECIAL_ID["doc_end"], SPECIAL_ID["turn_end"]}
            active_stops = [s for s in stop_strings if s]
            gen_ids: list[int] = []
            seen: list[int] = list(prompt_ids[-128:])
            finish_reason = "length"
            t_dec0 = time.monotonic()

            for step in range(eff_max):
                nxt = self._sample_next(
                    logits,
                    temperature=temperature,
                    top_p=top_p,
                    rep_penalty=rep_penalty,
                    seen=seen,
                    gen=rng,
                )
                if nxt in stop_ids:
                    finish_reason = "stop"
                    break
                gen_ids.append(nxt)
                seen.append(nxt)
                piece = decode_with_specials(self.tok, [nxt])
                yield {"type": "token", "token_id": nxt, "text": piece}

                # Stop early as soon as a tool call closes if no extra text is needed? No, let model emit turn_end
                # naturally so multi-tool calls work; check explicit stop_strings only.
                if active_stops and (len(gen_ids) % 2 == 0):
                    dec_now = decode_with_specials(self.tok, gen_ids)
                    if any(s in dec_now for s in active_stops):
                        finish_reason = "stop"
                        break
                if step == eff_max - 1:
                    break

                if self.q8_runtime is not None:
                    logits_np = self.q8_runtime.step(nxt, compute_logits=True)
                    assert logits_np is not None
                    logits = torch.from_numpy(logits_np)
                elif use_graph_now and self._cuda_graph_decoder is not None:
                    pos_now = len(self._cached_ids)
                    logits = self._cuda_graph_decoder.step(nxt, pos_now)
                else:
                    tok_t = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
                    with torch.inference_mode():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_cuda_autocast):
                            out = self.model(
                                tok_t,
                                cache=cache,
                                mtp_active=False,
                                return_logits=False,
                                return_hidden=True,
                                collect_stats=False,
                            )
                            h_last = out["hidden"][0, -1, :]
                            logits = F.linear(h_last, self.head_w).float()
                self._cached_ids.append(nxt)

            if use_graph_now and cache is not None and cache.doc is not None and len(self._cached_ids) > prefill_end_len:
                fill_doc = cache.doc[0, prefill_end_len - 1] if prefill_end_len > 0 else 1
                cache.doc[0, prefill_end_len : len(self._cached_ids)].fill_(fill_doc)

            t_dec = max(1e-6, time.monotonic() - t_dec0)
            decoded = decode_with_specials(self.tok, gen_ids)
            if active_stops:
                for s in active_stops:
                    pos = decoded.find(s)
                    if pos >= 0:
                        decoded = decoded[:pos]
            yield {
                "type": "done",
                "gen_ids": gen_ids,
                "decoded": decoded,
                "finish_reason": finish_reason,
                "prompt_tokens": len(prompt_ids),
                "cached_tokens": common,
                "completion_tokens": len(gen_ids),
                "prefill_s": round(t_prefill, 3),
                "decode_s": round(t_dec, 3),
                "decode_tok_s": round(len(gen_ids) / t_dec, 2),
            }

    def generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        rep_penalty: float = 1.05,
        seed: int | None = None,
        stop_strings: Sequence[str] = (),
    ) -> dict[str, Any]:
        last: dict[str, Any] = {}
        for ev in self.generate_stream(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            rep_penalty=rep_penalty,
            seed=seed,
            stop_strings=stop_strings,
        ):
            if ev["type"] == "done":
                last = ev
        return last


# ---------------------------------------------------------------------------
# OpenAI-Compatible HTTP Server
# ---------------------------------------------------------------------------
def make_handler(engine: OrigoEngine, model_name: str, default_rep_penalty: float = 1.05):
    class OrigoHTTPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[origo-server] {self.address_string()} - {fmt % args}\n")
            sys.stderr.flush()

        def _send_json(self, code: int, payload: Mapping[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/v1/health"):
                self._send_json(200, {"status": "ok", "model": model_name, "device": str(engine.device)})
                return
            if path in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": model_name, "object": "model", "owned_by": "primordia"}],
                    },
                )
                return
            self._send_json(404, {"error": {"message": f"Not found: {path}"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": f"Not found: {path}"}})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Invalid JSON body: {e}"}})
                return

            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "'messages' must be a non-empty list"}})
                return

            tools = body.get("tools") if isinstance(body.get("tools"), list) else None
            allowed_tool_names: set[str] | None = None
            if tools:
                allowed_tool_names = set()
                for t in tools:
                    if isinstance(t, Mapping) and isinstance(t.get("function"), Mapping):
                        nm = t["function"].get("name")
                        if isinstance(nm, str) and nm.strip():
                            allowed_tool_names.add(nm.strip())

            ctk = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), Mapping) else {}
            enable_thinking = ctk.get("enable_thinking")
            if enable_thinking is not None:
                enable_thinking = bool(enable_thinking)

            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 0.95))
            seed = body.get("seed")
            stop = body.get("stop")
            stop_strings = [stop] if isinstance(stop, str) else (list(stop) if isinstance(stop, list) else [])
            stream = bool(body.get("stream", False))

            max_prompt_len = max(512, engine.max_seq_len - min(max_tokens, engine.max_seq_len // 2))
            prompt_ids = build_origo_prompt_ids(
                engine.fast_enc,
                messages,
                tools=tools,
                enable_thinking=enable_thinking,
                max_prompt_len=max_prompt_len,
            )

            res = engine.generate(
                prompt_ids,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                rep_penalty=default_rep_penalty,
                seed=seed,
                stop_strings=stop_strings,
            )

            visible, reasoning, tool_calls = parse_origo_completion(
                res["decoded"],
                allowed_tool_names=allowed_tool_names,
            )
            finish_reason = "tool_calls" if tool_calls else res["finish_reason"]
            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            msg_obj: dict[str, Any] = {"role": "assistant", "content": visible}
            if reasoning:
                msg_obj["reasoning_content"] = reasoning
            if tool_calls:
                msg_obj["tool_calls"] = tool_calls

            usage = {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                "prompt_tokens_details": {"cached_tokens": res["cached_tokens"]},
            }

            tc_preview = "; ".join(
                f"{tc['function']['name']}({tc['function']['arguments'][:80]})" for tc in tool_calls
            )
            sys.stderr.write(
                f"[origo-server] req={req_id} prompt={res['prompt_tokens']} (cached={res['cached_tokens']}) "
                f"gen={res['completion_tokens']} ({res['decode_tok_s']} tok/s, prefill={res['prefill_s']}s) "
                f"tools={len(tool_calls)} [{tc_preview}] finish={finish_reason}\n"
            )
            sys.stderr.flush()

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                delta: dict[str, Any] = {"role": "assistant", "content": visible}
                if reasoning:
                    delta["reasoning_content"] = reasoning
                if tool_calls:
                    delta["tool_calls"] = [{"index": i, **tc} for i, tc in enumerate(tool_calls)]
                chunk1 = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
                chunk2 = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    "usage": usage,
                }
                self.wfile.write(f"data: {json.dumps(chunk1, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.write(f"data: {json.dumps(chunk2, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            self._send_json(
                200,
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
                    "usage": usage,
                    "timings": {
                        "cache_n": res["cached_tokens"],
                        "prefill_s": res["prefill_s"],
                        "decode_s": res["decode_s"],
                        "decode_tok_s": res["decode_tok_s"],
                    },
                },
            )

    return OrigoHTTPHandler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OpenAI-compatible server for native Origo (PrimeLM) checkpoints.")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--model-name", default="origo-v0.1")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32", "q8"))
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = auto, capped at 8)")
    ap.add_argument("--max-cache-len", type=int, default=4096)
    ap.add_argument("--rep-penalty", type=float, default=1.05)
    ap.add_argument("--no-cuda-graph", action="store_true", help="Disable automatic CUDA Graph decode on GPU")
    args = ap.parse_args(argv)

    print(
        f"[origo-server] Loading {args.weights} (dtype={args.dtype}, device={args.device}, threads={args.threads})...",
        flush=True,
    )
    engine = OrigoEngine(
        args.weights,
        args.tokenizer,
        device=args.device,
        dtype=args.dtype,
        num_threads=args.threads,
        max_cache_len=args.max_cache_len,
        use_cuda_graph=not args.no_cuda_graph,
    )
    print(
        f"[origo-server] Ready in {engine.load_seconds}s on {engine.device} "
        f"(bf16={engine.use_bf16}, max_seq={engine.max_seq_len}) -> http://{args.host}:{args.port}/v1",
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, args.model_name, args.rep_penalty))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[origo-server] Shutting down.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
