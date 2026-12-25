"""Smoke tests for the standalone Primordia Origo v0.1 public package."""
from __future__ import annotations

import json
import torch

from primelm.model import PrimeLM
from primelm.rungs import d0_gen7, tiny
from primetok.specials import ID as SPECIAL_ID, N_SPECIALS
from primepost.chat_origo import _safe_calc
from primepost.serve_origo import format_tools_block, parse_origo_completion


def test_d0_gen7_exact_parameter_counts() -> None:
    cfg = d0_gen7(depth=16, vocab_size=65536, mtp_depth=1)
    assert cfg.d_model == 1024
    assert cfg.n_layers == 16
    assert cfg.n_heads == 8
    assert cfg.n_kv_heads == 2
    assert cfg.n_experts == 47
    assert cfg.expert_size == 512
    assert cfg.k_active == 7
    assert cfg.n_shared_experts == 1
    assert N_SPECIALS == 1280


def test_tiny_primelm_forward_and_kv_cache_truncate() -> None:
    cfg = tiny("d0")
    model = PrimeLM(cfg)
    model.eval()
    model.set_backends(expert_kernel="loop", attn_backend="sdpa", loss_backend="auto")

    ids = torch.tensor([[SPECIAL_ID["doc_start"], 10, 11, 12, 13]], dtype=torch.long)
    with torch.inference_mode():
        full = model(ids, mtp_active=False)["logits"]

        cache = model.new_cache(max_len=32, batch_size=1, dtype=torch.float32, device=torch.device("cpu"))
        _ = model(ids[:, :3], cache=cache, mtp_active=False)
        out_part = model(ids[:, 3:], cache=cache, mtp_active=False)["logits"]
        assert torch.allclose(full[:, 3:, :], out_part, atol=1e-4)

        cache.truncate(2)
        out_trunc = model(ids[:, 2:], cache=cache, mtp_active=False)["logits"]
        assert torch.allclose(full[:, 2:, :], out_trunc, atol=1e-4)


def test_thinking_and_tool_call_parser() -> None:
    call_json = json.dumps({"name": "calculate", "arguments": {"expressions": ["24**2 / 4.8"]}})
    raw = f"<|think_start|>Use P = V^2 / R.<|think_end|>\n<|tool_call_start|>{call_json}<|tool_call_end|>"
    visible, reasoning, tool_calls = parse_origo_completion(raw, allowed_tool_names={"calculate"})
    assert visible == ""
    assert "V^2 / R" in reasoning
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "calculate"


def test_safe_calculator() -> None:
    res = _safe_calc(["I = 24 / 4.8", "P = I * 24"])
    assert res["ok"] is True
    assert abs(res["values"]["P"] - 120.0) < 1e-6


def test_format_tools_block_renders_schema() -> None:
    block = format_tools_block([
        {
            "type": "function",
            "function": {
                "name": "calculate",
                "description": "Evaluate exact arithmetic.",
                "parameters": {"type": "object", "properties": {"expressions": {"type": "array"}}, "required": ["expressions"]},
            },
        }
    ])
    assert '"name":"calculate"' in block
    assert "<|tool_call_start|>" in block
