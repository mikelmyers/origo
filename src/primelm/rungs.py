"""Starting configurations for every rung of the Prime ladder, and tiny copies of them.

Rungs (docs/plans/prime-program/PRIME_PROGRAM.md section 5):

- P:  five dense proxies. They are named by the size of the model body (everything except the
      embedding tables), because at these sizes a 128K-262K vocabulary is larger than the body.
- D0 to D4: mixture-of-experts models, from 1.5B to about 500B stored parameters.

These are starting shapes. The tokenizer size is chosen by test at rung P, and depth, width, expert
count and the active share are re-derived from the scaling fit at each rung. Nothing here authorizes
a run.

``tiny(name)`` returns a model with the same structure (dense or mixture, the same expert count
ratio, heads, switches) at a size that trains on a CPU in seconds. Tiny copies catch design bugs;
they say nothing about quality.
"""
from __future__ import annotations

from dataclasses import replace

from .model import Config

VOCAB = 131072          # starting value; the plan's range is 128K-262K

_DENSE = {  # name: (d_model, layers, heads, kv_heads); FFN is 4 x width
    "p-60m": (512, 16, 4, 1),
    "p-120m": (768, 14, 6, 2),
    "p-250m": (1024, 16, 8, 2),
    "p-493m": (1024, 32, 8, 2),
    "p-1b": (1536, 30, 12, 3),
}
_MOE = {  # name: (d_model, layers, heads, kv_heads, expert_size, experts, k_active, context)
    "d0": (1024, 16, 8, 2, 512, 48, 8, 4096),
    "d1": (2048, 24, 16, 4, 1024, 40, 6, 8192),
    "d2": (3072, 40, 24, 6, 1536, 52, 5, 8192),
    "d3": (5120, 60, 40, 8, 2048, 62, 6, 8192),
    "d4": (8192, 80, 64, 8, 2048, 120, 8, 8192),
}
NAMES = tuple(_DENSE) + tuple(_MOE)


def rung(name: str, vocab_size: int = VOCAB, **over) -> Config:
    """The starting configuration for a rung. ``over`` replaces any field."""
    if name in _DENSE:
        d, layers, heads, kv = _DENSE[name]
        c = Config(vocab_size=vocab_size, d_model=d, n_layers=layers, n_heads=heads, n_kv_heads=kv,
                   max_seq_len=4096, intermediate_size=4 * d, tie_embeddings=True)
    elif name in _MOE:
        d, layers, heads, kv, f, e, k, ctx = _MOE[name]
        c = Config(vocab_size=vocab_size, d_model=d, n_layers=layers, n_heads=heads, n_kv_heads=kv,
                   max_seq_len=ctx, n_experts=e, expert_size=f, k_active=k, k_min=k, k_max=2 * k,
                   tie_embeddings=False)
    else:
        raise KeyError(f"unknown rung {name!r}; known: {', '.join(NAMES)}")
    c = replace(c, **over)
    c.validate()
    return c


def d0_gen7(*, depth: int = 16, vocab_size: int = 65536, attn_gate: str = "head", **over) -> Config:
    """Upgraded Gen 7 D0 candidate (2026-12-17 swarm audit + Mike's 64K & RNoPE-SWA lock):
    - 64K untied vocab (`primetok-d0-64k`: +18.8% more real bytes trained per $1,000)
    - 3:1 (16L) or 4:1 (20L) Hybrid Sliding-Window (sw=1024) + Global NoPE (`RNoPE-SWA`: 4x smaller KV,
      128K FP8 = 0.26 GiB on L4, 4K->128K ext ~$79 without CP)
    - Dense Layer 0 (`n_dense_layers=1`) + 1 always-on shared expert + routed k=7 (+4-7% faster MFU)
    - DeepSeek-V3 Sigmoid router + `route_bias` (`balance_bias_rate=1e-2`, `balance_coeff=1e-2`:
      empirically chosen on 2026-12-17 real-B2 L4 sweep where `1e-3`/`1e-4` left 9-64/235 experts
      idle while `1e-2`/`1e-2` + MuonAdamW 7e-4 achieved 0 idle experts and -0.104 dev BPB; open to change)
    - Gated Attention (`G1-head`, ~0% FLOPs, eliminates attention sinks)

    `depth=16` uses `47 routed + 1 shared` x `512` (1.32B stored / 311M active; +12.7% faster & -1.8 GiB vs 20L).
    `depth=20` uses `51 routed + 1 shared` x `384` (1.33B stored / 310M active, +25% depth at iso-FLOP).
    """
    if depth == 16:
        c = Config(
            vocab_size=vocab_size, d_model=1024, n_layers=16, n_heads=8, n_kv_heads=2,
            max_seq_len=4096, n_experts=47, expert_size=512, k_active=7, k_min=7, k_max=7,
            n_shared_experts=1, n_dense_layers=1,
            router_activation="sigmoid", balance_coeff=1e-2, balance_bias_rate=1e-2,
            tie_embeddings=False, rope_theta=10000.0, global_rope=False,
            sliding_window=1024, global_every=4, attn_gate=attn_gate, qk_norm=True, doc_mask=True,
        )
    elif depth == 20:
        c = Config(
            vocab_size=vocab_size, d_model=1024, n_layers=20, n_heads=8, n_kv_heads=2,
            max_seq_len=4096, n_experts=51, expert_size=384, k_active=7, k_min=7, k_max=7,
            n_shared_experts=1, n_dense_layers=1,
            router_activation="sigmoid", balance_coeff=1e-2, balance_bias_rate=1e-2,
            tie_embeddings=False, rope_theta=10000.0, global_rope=False,
            sliding_window=1024, global_every=5, attn_gate=attn_gate, qk_norm=True, doc_mask=True,
        )
    else:
        raise ValueError("depth must be 16 or 20")
    c = replace(c, **over)
    c.validate()
    return c


def tiny(name: str, **over) -> Config:
    """A CPU-sized copy of a rung: width 64, head width 16, three layers, a 257-token vocabulary.
    Dense rungs keep the 4x FFN. Mixture rungs keep their expert count up to 16 and scale the
    active count with it, so routing and the dial are exercised the same way."""
    base = rung(name)
    kw = dict(vocab_size=257, d_model=64, n_layers=3, n_heads=4, n_kv_heads=2, max_seq_len=96,
              tie_embeddings=base.tie_embeddings)
    if base.is_moe:
        e = min(base.n_experts, 16)
        k = max(1, round(base.k_active * e / base.n_experts))
        kw.update(n_experts=e, expert_size=48, k_active=k, k_min=k, k_max=min(e, 2 * k))
    else:
        kw.update(intermediate_size=256)
    c = replace(Config(**kw), **over)
    c.validate()
    return c
