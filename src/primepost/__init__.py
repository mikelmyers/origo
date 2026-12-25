"""Public inference, formatting, and serving runtime for Primordia Origo v0.1 (`PrimeLM`)."""
from __future__ import annotations

from .format import (
    DEFAULT_SYSTEM_PROMPT,
    DIRECT_SYSTEM_PROMPT,
    FastEncoder,
    SYSTEM_PROMPTS,
    decode_with_specials,
    encode_with_specials,
    format_raw_completion,
    format_rlvr_prompt,
    format_sft_conversation,
    format_sft_row,
    make_fast_encode,
)
from .serve_origo import (
    OrigoEngine,
    build_origo_prompt_ids,
    format_tools_block,
    parse_origo_completion,
)

__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "DIRECT_SYSTEM_PROMPT",
    "SYSTEM_PROMPTS",
    "FastEncoder",
    "make_fast_encode",
    "encode_with_specials",
    "decode_with_specials",
    "format_sft_conversation",
    "format_raw_completion",
    "format_sft_row",
    "format_rlvr_prompt",
    "OrigoEngine",
    "build_origo_prompt_ids",
    "format_tools_block",
    "parse_origo_completion",
]
