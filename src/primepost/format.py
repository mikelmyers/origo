"""Canonical Gen 7 D0 / Origo conversation & raw-continuation formatter bridged to `primetok.specials`.

`primetok.bpe.Tokenizer.encode()` (and Rust `primetok.train.fast_encode()`) intentionally never
produces reserved special IDs from plain text. This module:
  1. Wraps `primetok.train.fast(tok)` via `make_fast_encode(tok)` with transparent fallback to
     `tok.encode` only if `tokenizers` is unavailable.
  2. Blocks special-token injection in untrusted `user` / `tool` / `system` (and raw) text so
     literal `<|doc_start|>`, `<|doc_end|>`, `<|assistant|>`, `<|turn_end|>`, etc. stay normal
     plain-text BPE tokens and can never corrupt `doc_mask` or loss masking.
  3. Supports 3 training/inference lanes:
     - Chat Thinking (`mode="thinking"`, default): `<|think_start|>...<|think_end|>`
     - Chat Direct (`mode="direct"`): concise direct answers without forced thinking tags
     - Raw Non-Chat Continuation (`format_raw_completion`): `[doc_start, *enc(prompt), *enc(completion), doc_end]`
       with prompt masked `-100` and zero chat special tokens.
"""
from __future__ import annotations

import re
import weakref
from typing import Any, Callable, Collection, Sequence

from primetok.specials import ID as SPECIAL_ID, NAMED as SPECIAL_NAMES, text_of

# Literal marker -> canonical special ID (only named tokens, longest-first regex for exact matching)
LITERAL_TO_ID: dict[str, int] = {text_of(name): SPECIAL_ID[name] for name in SPECIAL_NAMES}
ID_TO_LITERAL: dict[int, str] = {v: k for k, v in LITERAL_TO_ID.items()}

_SPECIAL_SPLIT_RE = re.compile(
    "(" + "|".join(re.escape(lit) for lit in sorted(LITERAL_TO_ID, key=len, reverse=True)) + ")"
)
_ALLOWED_REGEX_CACHE: dict[frozenset[str], re.Pattern[str]] = {}

# Role-permitted content specials: structural/framing tokens (doc_start, doc_end, system, user,
# assistant, turn_end, tool_result_*, pad, unk) are NEVER permitted inside turn content.
ASSISTANT_ALLOWED_SPECIALS: frozenset[str] = frozenset(
    {"think_start", "think_end", "tool_call_start", "tool_call_end", "cite"}
)
SYSTEM_ALLOWED_SPECIALS: frozenset[str] = frozenset(
    {"think_start", "think_end", "tool_call_start", "tool_call_end", "cite"}
)
RECORD_SPECIALS: frozenset[str] = frozenset({"record_start", "record_end"})
USER_ALLOWED_SPECIALS: frozenset[str] = frozenset()
TOOL_ALLOWED_SPECIALS: frozenset[str] = frozenset()

ROLE_TO_SPECIAL: dict[str, int] = {
    "system": SPECIAL_ID["system"],
    "user": SPECIAL_ID["user"],
    "assistant": SPECIAL_ID["assistant"],
    "tool": SPECIAL_ID["tool_result_start"],
}

DEFAULT_SYSTEM_PROMPT = (
    "You are Origo, a precise scientific and engineering assistant. "
    "Use <|think_start|>...<|think_end|> for step-by-step verification when needed, "
    "cite provided records accurately, and say when evidence is insufficient."
)

DIRECT_SYSTEM_PROMPT = (
    "You are Origo, a precise scientific and engineering assistant. "
    "Answer directly and concisely, cite provided records accurately, "
    "and say when evidence is insufficient."
)

SYSTEM_PROMPTS: dict[str, str] = {
    "thinking": DEFAULT_SYSTEM_PROMPT,
    "direct": DIRECT_SYSTEM_PROMPT,
}

_UNSET: Any = object()


class FastEncoder:
    """Callable tokenizer adapter wrapping Rust `primetok.train.fast(tok)` with fallback to `tok.encode`.

    Supports both function-call style `enc(text)` and tokenizer-style `enc.encode(text)` / `enc.decode(ids)`.
    """

    def __init__(
        self,
        encode_fn: Callable[[str], list[int]],
        *,
        decode_fn: Callable[[Sequence[int]], str] | None = None,
        encode_batch_fn: Callable[[Sequence[str]], list[list[int]]] | None = None,
        is_rust: bool = False,
    ) -> None:
        self._encode_fn = encode_fn
        self._decode_fn = decode_fn
        self._encode_batch_fn = encode_batch_fn
        self.is_rust = is_rust

    def __call__(self, text: str) -> list[int]:
        if not text:
            return []
        return self._encode_fn(text)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return self._encode_fn(text)

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        if self._encode_batch_fn is not None:
            return self._encode_batch_fn(texts)
        return [self.encode(t) for t in texts]

    def decode(self, ids: Sequence[int]) -> str:
        if self._decode_fn is None:
            raise TypeError("This FastEncoder has no decode() function attached.")
        return self._decode_fn(ids)


_FAST_ENCODER_CACHE: weakref.WeakKeyDictionary[Any, FastEncoder] = weakref.WeakKeyDictionary()


def make_fast_encode(tok: Any) -> FastEncoder:
    """Build (and cache per tokenizer instance) a fast Rust encoder wrapping `primetok.train.fast(tok)`.

    Falls back transparently to `tok.encode` only if the `tokenizers` package is unavailable or
    `tok` is a custom/mock tokenizer or plain callable.
    """
    if isinstance(tok, FastEncoder):
        return tok
    if callable(tok) and not hasattr(tok, "encode"):
        return FastEncoder(tok, decode_fn=getattr(tok, "decode", None), is_rust=False)

    try:
        cached = _FAST_ENCODER_CACHE.get(tok)
    except TypeError:
        cached = None
    if cached is not None:
        return cached

    decode_fn = getattr(tok, "decode", None)
    enc: FastEncoder | None = None
    if hasattr(tok, "tokens") and hasattr(tok, "merges"):
        try:
            from primetok.train import (
                fast as _primetok_fast,
                fast_encode as _primetok_fast_encode,
                fast_encode_batch as _primetok_fast_encode_batch,
            )

            rust = _primetok_fast(tok)
            enc = FastEncoder(
                lambda text, _r=rust, _fe=_primetok_fast_encode: _fe(_r, text),
                decode_fn=decode_fn,
                encode_batch_fn=lambda texts, _r=rust, _feb=_primetok_fast_encode_batch: _feb(_r, list(texts)),
                is_rust=True,
            )
        except (ImportError, AttributeError, RuntimeError, TypeError):
            enc = None

    if enc is None:
        if not hasattr(tok, "encode"):
            raise TypeError(f"Expected a Tokenizer or callable encoder, got {type(tok).__name__}")
        enc = FastEncoder(tok.encode, decode_fn=decode_fn, is_rust=False)

    try:
        _FAST_ENCODER_CACHE[tok] = enc
    except TypeError:
        pass
    return enc


def _split_regex_for(allowed: frozenset[str]) -> re.Pattern[str]:
    pat = _ALLOWED_REGEX_CACHE.get(allowed)
    if pat is None:
        lits = sorted((text_of(name) for name in allowed if name in SPECIAL_ID), key=len, reverse=True)
        pat = re.compile("(" + "|".join(re.escape(lit) for lit in lits) + ")")
        _ALLOWED_REGEX_CACHE[allowed] = pat
    return pat


def _resolve_system_prompt(system_prompt: Any, mode: str) -> str | None:
    if mode not in SYSTEM_PROMPTS:
        raise ValueError(f"Unknown chat mode {mode!r}; expected one of {tuple(SYSTEM_PROMPTS)}")
    if system_prompt is _UNSET:
        return SYSTEM_PROMPTS[mode]
    return system_prompt


def encode_with_specials(
    tokenizer: Any,
    text: str,
    *,
    allowed_specials: Collection[str] | None = None,
) -> list[int]:
    """Encode `text`, mapping permitted literal `<|...|>` markers to exact special token IDs.

    - `allowed_specials=None`: maps all named specials (backward-compatible default).
    - `allowed_specials=frozenset()` (empty): encodes strictly as plain text (0 reserved IDs).
    - `allowed_specials={...}`: maps ONLY the listed special names; all other `<|...|>` literals
      stay ordinary BPE text and never emit reserved IDs.
    """
    if not text:
        return []
    enc = make_fast_encode(tokenizer)
    if allowed_specials is None:
        split_re = _SPECIAL_SPLIT_RE
        allowed_lits = LITERAL_TO_ID
    else:
        allowed_set = frozenset(allowed_specials)
        if not allowed_set:
            return enc(text)
        allowed_lits = {text_of(name): SPECIAL_ID[name] for name in allowed_set if name in SPECIAL_ID}
        if not allowed_lits:
            return enc(text)
        split_re = _split_regex_for(allowed_set)

    out: list[int] = []
    for part in split_re.split(text):
        if not part:
            continue
        sid = allowed_lits.get(part)
        if sid is not None:
            out.append(sid)
        else:
            out.extend(enc(part))
    return out


def decode_with_specials(tokenizer: Any, ids: Sequence[int]) -> str:
    """Decode `ids`, preserving named reserved tokens as `<|name|>` literals for verifiers."""
    chunks: list[str] = []
    buf: list[int] = []

    def _flush() -> None:
        if buf:
            chunks.append(tokenizer.decode(buf))
            buf.clear()

    for tid in ids:
        t = int(tid)
        lit = ID_TO_LITERAL.get(t)
        if lit is not None:
            _flush()
            chunks.append(lit)
        else:
            buf.append(t)
    _flush()
    return "".join(chunks)


def format_sft_conversation(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    *,
    system_prompt: str | None = _UNSET,
    mode: str = "thinking",
    max_seq_len: int | None = None,
    allow_record_specials: bool = False,
    drop_truncated: bool = False,
) -> tuple[list[int], list[int]]:
    """Format a multi-turn conversation into `(input_ids, labels)` with strict assistant-only loss masking.

    Layout:
      `<|doc_start|>`
      [optional `<|system|>` ... `<|turn_end|>`]
      for each turn:
        role=`user`:      `<|user|>` content `<|turn_end|>` (masked to -100; special-token injection blocked)
        role=`tool`:      `<|tool_result_start|>` content `<|tool_result_end|>` `<|turn_end|>` (masked; injection blocked)
        role=`assistant`: `<|assistant|>` content `<|turn_end|>` (supervised: content + turn_end)
      `<|doc_end|>` (supervised if final turn was assistant)

    `mode="thinking"` uses `DEFAULT_SYSTEM_PROMPT` when `system_prompt` is omitted; `mode="direct"`
    uses `DIRECT_SYSTEM_PROMPT` (no forced `<|think_start|>`). Pass `system_prompt=None` to omit the
    default system turn entirely. Set `drop_truncated=True` to return `([], [])` instead of slicing
    over-length sequences that would lose `<|turn_end|><|doc_end|>`.
    """
    enc = make_fast_encode(tokenizer)
    resolved_sys = _resolve_system_prompt(system_prompt, mode)
    untrusted_allowed = RECORD_SPECIALS if allow_record_specials else USER_ALLOWED_SPECIALS

    ids: list[int] = [SPECIAL_ID["doc_start"]]
    labels: list[int] = [-100]

    has_sys = any(str(m.get("role", "")).strip().lower() == "system" for m in messages)
    if resolved_sys and not has_sys:
        sys_body = encode_with_specials(enc, resolved_sys, allowed_specials=SYSTEM_ALLOWED_SPECIALS)
        sys_toks = [SPECIAL_ID["system"], *sys_body, SPECIAL_ID["turn_end"]]
        ids.extend(sys_toks)
        labels.extend([-100] * len(sys_toks))

    last_role = ""
    for msg in messages:
        role = str(msg.get("role", "")).strip().lower()
        content = str(msg.get("content", ""))
        if role == "system":
            body = encode_with_specials(enc, content, allowed_specials=SYSTEM_ALLOWED_SPECIALS)
            toks = [SPECIAL_ID["system"], *body, SPECIAL_ID["turn_end"]]
            ids.extend(toks)
            labels.extend([-100] * len(toks))
        elif role == "user":
            body = encode_with_specials(enc, content, allowed_specials=untrusted_allowed)
            toks = [SPECIAL_ID["user"], *body, SPECIAL_ID["turn_end"]]
            ids.extend(toks)
            labels.extend([-100] * len(toks))
        elif role == "tool":
            body = encode_with_specials(enc, content, allowed_specials=untrusted_allowed)
            toks = [
                SPECIAL_ID["tool_result_start"],
                *body,
                SPECIAL_ID["tool_result_end"],
                SPECIAL_ID["turn_end"],
            ]
            ids.extend(toks)
            labels.extend([-100] * len(toks))
        elif role == "assistant":
            body = encode_with_specials(enc, content, allowed_specials=ASSISTANT_ALLOWED_SPECIALS)
            # `<|assistant|>` header is prompt-masked; assistant body + `<|turn_end|>` are supervised.
            ids.append(SPECIAL_ID["assistant"])
            labels.append(-100)
            ids.extend(body)
            labels.extend(body)
            ids.append(SPECIAL_ID["turn_end"])
            labels.append(SPECIAL_ID["turn_end"])
        else:
            continue
        last_role = role

    ids.append(SPECIAL_ID["doc_end"])
    labels.append(SPECIAL_ID["doc_end"] if last_role == "assistant" else -100)

    if max_seq_len is not None and len(ids) > max_seq_len:
        if drop_truncated:
            return [], []
        ids = ids[:max_seq_len]
        labels = labels[:max_seq_len]
    return ids, labels


def format_raw_completion(
    prompt: str,
    completion: str,
    encode: Any,
    *,
    max_seq_len: int | None = None,
    add_doc_end: bool = True,
    drop_truncated: bool = False,
) -> tuple[list[int], list[int]]:
    """Format a raw non-chat continuation example (Lane C: HumanEval / MMLU / SciQ / D0 replay).

    Layout: `[<|doc_start|>, *enc(prompt), *enc(completion), <|doc_end|>]`
    - ZERO chat special tokens (`<|system|>`, `<|user|>`, `<|assistant|>`, `<|turn_end|>`, etc.).
    - Neither `prompt` nor `completion` can inject reserved IDs (plain BPE encoding only).
    - `<|doc_start|>` and all `prompt` tokens are masked `-100`; `completion` tokens (and `<|doc_end|>`
      when `completion` is non-empty and `add_doc_end=True`) are supervised.
    """
    enc = make_fast_encode(encode)
    p_ids = enc(prompt) if prompt else []
    c_ids = enc(completion) if completion else []

    ids: list[int] = [SPECIAL_ID["doc_start"], *p_ids, *c_ids]
    labels: list[int] = [-100, *([-100] * len(p_ids)), *c_ids]
    if add_doc_end:
        ids.append(SPECIAL_ID["doc_end"])
        labels.append(SPECIAL_ID["doc_end"] if c_ids else -100)

    if max_seq_len is not None and len(ids) > max_seq_len:
        if drop_truncated:
            return [], []
        ids = ids[:max_seq_len]
        labels = labels[:max_seq_len]
    return ids, labels


def format_sft_row(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    system_prompt: str | None = _UNSET,
    mode: str = "thinking",
    max_seq_len: int | None = None,
    allow_record_specials: bool = False,
    drop_truncated: bool = False,
) -> tuple[list[int], list[int]]:
    """Dispatch an SFT JSONL row to chat (`messages`) or raw continuation (`prompt`/`completion` or `text`)."""
    if isinstance(row.get("messages"), list):
        row_mode = str(row.get("mode", mode)).strip().lower() or mode
        return format_sft_conversation(
            tokenizer,
            row["messages"],
            system_prompt=system_prompt,
            mode=row_mode,
            max_seq_len=max_seq_len,
            allow_record_specials=allow_record_specials,
            drop_truncated=drop_truncated,
        )
    if "completion" in row:
        return format_raw_completion(
            str(row.get("prompt", "")),
            str(row["completion"]),
            tokenizer,
            max_seq_len=max_seq_len,
            drop_truncated=drop_truncated,
        )
    if "text" in row:
        return format_raw_completion(
            "",
            str(row["text"]),
            tokenizer,
            max_seq_len=max_seq_len,
            drop_truncated=drop_truncated,
        )
    raise ValueError("SFT row must contain 'messages', 'completion', or 'text'.")


def format_rlvr_prompt(
    tokenizer: Any,
    prompt: str,
    *,
    system_prompt: str | None = _UNSET,
    mode: str = "thinking",
    max_prompt_len: int | None = None,
    allow_record_specials: bool = False,
) -> list[int]:
    """Format an RLVR user prompt ending at `<|assistant|>` ready for rollout generation.

    Blocks special-token injection in `prompt` (and structural injection in `system_prompt`).
    When `max_prompt_len` is exceeded, truncates cleanly from the middle of user content while
    ALWAYS preserving `<|doc_start|>`, `<|system|>...<|turn_end|>`, and `<|user|>...<|turn_end|><|assistant|>`.
    """
    enc = make_fast_encode(tokenizer)
    resolved_sys = _resolve_system_prompt(system_prompt, mode)
    untrusted_allowed = RECORD_SPECIALS if allow_record_specials else USER_ALLOWED_SPECIALS

    sys_body = (
        encode_with_specials(enc, resolved_sys, allowed_specials=SYSTEM_ALLOWED_SPECIALS)
        if resolved_sys
        else None
    )
    user_body = encode_with_specials(enc, prompt, allowed_specials=untrusted_allowed)

    if max_prompt_len is not None:
        if sys_body is not None:
            min_wrappers = 6  # doc_start, system, turn_end, user, turn_end, assistant
            if max_prompt_len < min_wrappers:
                raise ValueError(f"max_prompt_len={max_prompt_len} is smaller than required wrapper length {min_wrappers}")
            overhead = min_wrappers + len(sys_body)
            if overhead > max_prompt_len:
                sys_body = sys_body[: max_prompt_len - min_wrappers]
                user_body = []
            else:
                avail_user = max_prompt_len - overhead
                if len(user_body) > avail_user:
                    head_n = (avail_user + 1) // 2
                    tail_n = avail_user - head_n
                    user_body = (user_body[:head_n] + user_body[-tail_n:]) if tail_n > 0 else user_body[:head_n]
        else:
            min_wrappers = 4  # doc_start, user, turn_end, assistant
            if max_prompt_len < min_wrappers:
                raise ValueError(f"max_prompt_len={max_prompt_len} is smaller than required wrapper length {min_wrappers}")
            avail_user = max_prompt_len - min_wrappers
            if len(user_body) > avail_user:
                head_n = (avail_user + 1) // 2
                tail_n = avail_user - head_n
                user_body = (user_body[:head_n] + user_body[-tail_n:]) if tail_n > 0 else user_body[:head_n]

    ids: list[int] = [SPECIAL_ID["doc_start"]]
    if sys_body is not None:
        ids.append(SPECIAL_ID["system"])
        ids.extend(sys_body)
        ids.append(SPECIAL_ID["turn_end"])
    ids.append(SPECIAL_ID["user"])
    ids.extend(user_body)
    ids.append(SPECIAL_ID["turn_end"])
    ids.append(SPECIAL_ID["assistant"])
    return ids
