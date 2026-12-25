"""PrimeLM: one model definition for every rung of the Prime ladder (docs/plans/prime-program).

It starts from Gen6LM (draft PR #82): pre-norm RMSNorm in float32 with an explicit eps, QK-norm,
grouped-query attention, rotate-half RoPE with a configurable base, intra-document masking, an
optional sliding window, and one forward shared by training and cached decoding. Gen5LM and Gen6LM
are not edited; their receipts stay as they are.

What PrimeLM adds, each from MODEL_SPEC.md:

- Mixture-of-experts feed-forward: ``n_experts`` SwiGLU experts per layer and a linear router that
  sends each token to ``k`` of them. ``n_experts == 0`` gives the dense block, so the dense proxies
  (rung P) and the mixture rungs (D0 to D4) share this file.
- An elastic number of active experts: ``forward(..., k=...)`` runs any k from 1 to ``n_experts``.
  Training varies k inside ``[k_min, k_max]``; that policy lives in the trainer, not here.
- Untied input and output embeddings (``tie_embeddings`` keeps the Gen 5 behaviour for proxies).
- Continuous inputs beside tokens: image or map patches and sensor windows are projected to the
  model width and written into the sequence at placeholder positions.
- RoPE over up to three axes (sequence, height, width). Text leaves height and width at zero, so
  with ``rope_dims`` at its default the positions are exactly Gen6LM's.

Requirements taken from other teams' failures (TRAINING_SYSTEM.md section 9):

- Router weights are never initialised to zero.
- An expert that receives no tokens is skipped explicitly; it contributes nothing and gets a zero
  gradient, with no NaN.
- Load across experts is returned from every forward, per layer.

The math is deterministic on CPU. GPU kernel determinism is a training-host question.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import torch
import torch.nn.functional as F
from torch import nn

ARCHITECTURE = "primelm/1"


@dataclass(frozen=True)
class Config:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    max_seq_len: int
    # feed-forward: dense when n_experts == 0, else a mixture of experts
    intermediate_size: int = 0       # dense FFN width (dense models only)
    n_experts: int = 0
    expert_size: int = 0             # width of each expert's SwiGLU
    k_active: int = 0                # routed experts per token when forward() is given no k
    k_min: int = 0                   # range the trainer may vary k over (0: fixed at k_active)
    k_max: int = 0
    n_shared_experts: int = 0        # always-on dense SwiGLU shared experts alongside routed experts
    n_dense_layers: int = 0          # first N layers use dense SwiGLU (active width) instead of MoE
    router_activation: str = "softmax"  # "softmax" or "sigmoid" (DeepSeek-V3 aux-loss-free)
    router_init_std: float = 0.02
    balance_coeff: float = 0.1       # weight of the load-balancing term in the returned aux loss.
                                     # 0.1 from the three-way test of 2026-11-15 (README); 0.01 before
    balance_bias_rate: float = 0.0   # step of the per-expert routing bias; 0 = no bias (see ExpertFFN)
    # embeddings
    tie_embeddings: bool = False
    # attention and positions
    rope_theta: float = 500000.0
    rope_dims: tuple = ()            # head dims per axis (sequence, height, width); () = all sequence
    rope_theta_hw: float = 10000.0
    global_rope: bool = True         # False = RNoPE-SWA (NoPE on global layers, RoPE on local SWA layers)
    nope_temp_beta: float = 0.0      # optional Llama-4 log-position Q scaling on NoPE global layers
    nope_temp_scale: float = 8192.0
    attn_gate: str = "none"          # "none", "head" (G1-head), or "elem" (G1-elem)
    qk_norm: bool = True
    norm_eps: float = 1e-6
    doc_mask: bool = True
    doc_start_id: int = 2
    sliding_window: int = 0
    global_every: int = 1
    # continuous inputs (0 = that input is off)
    patch_dim: int = 0               # size of one image/map patch vector from the encoder or raw
    sensor_dim: int = 0              # size of one sensor window vector
    # multi-token prediction (DeepSeek-V3 style; 0 = off, 1 = 1-step native MTP)
    mtp_depth: int = 0
    mtp_loss_weight: float = 0.3
    mtp_ce_stride: int = 1           # subsample MTP vocab CE every N positions (1=all, 4=25% -> ~3x cheaper lm_head)

    # -- derived ---------------------------------------------------------------------------
    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def is_moe(self) -> bool:
        return self.n_experts > 0

    @property
    def axes(self) -> tuple:
        return tuple(self.rope_dims) if self.rope_dims else (self.head_dim, 0, 0)

    def is_global(self, layer: int) -> bool:
        return self.sliding_window == 0 or (layer + 1) % self.global_every == 0

    def is_moe_layer(self, layer: int) -> bool:
        return self.is_moe and layer >= self.n_dense_layers

    def dense_ffn_width(self) -> int:
        if self.is_moe:
            return (self.k_active + self.n_shared_experts) * self.expert_size
        return self.intermediate_size

    def k_range(self) -> tuple:
        if not self.is_moe:
            return (0, 0)
        return (self.k_min or self.k_active, self.k_max or self.k_active)

    # -- checks ----------------------------------------------------------------------------
    def validate(self) -> None:
        for name in ("vocab_size", "d_model", "n_layers", "n_heads", "n_kv_heads", "max_seq_len"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.head_dim % 2:
            raise ValueError("attention head dimension must be even for RoPE")
        if self.is_moe:
            if self.intermediate_size:
                raise ValueError("a mixture model sets expert_size, not intermediate_size")
            if self.expert_size <= 0:
                raise ValueError("expert_size must be positive")
            lo, hi = self.k_range()
            if not 1 <= lo <= self.k_active <= hi <= self.n_experts:
                raise ValueError("need 1 <= k_min <= k_active <= k_max <= n_experts")
            if not self.router_init_std > 0:
                raise ValueError("router weights are never initialised to zero")
            if self.balance_coeff < 0 or self.balance_bias_rate < 0:
                raise ValueError("balance_coeff and balance_bias_rate cannot be negative")
            if self.n_shared_experts < 0:
                raise ValueError("n_shared_experts cannot be negative")
            if not 0 <= self.n_dense_layers < self.n_layers:
                raise ValueError("need 0 <= n_dense_layers < n_layers for a mixture model")
            if self.router_activation not in ("softmax", "sigmoid"):
                raise ValueError('router_activation must be "softmax" or "sigmoid"')
        else:
            if self.intermediate_size <= 0:
                raise ValueError("a dense model needs intermediate_size")
            if self.expert_size or self.k_active or self.k_min or self.k_max or self.n_shared_experts or self.n_dense_layers:
                raise ValueError("expert settings on a dense model")
        if self.attn_gate not in ("none", "head", "elem"):
            raise ValueError('attn_gate must be "none", "head", or "elem"')
        if self.nope_temp_beta < 0 or self.nope_temp_scale <= 0:
            raise ValueError("nope_temp_beta >= 0 and nope_temp_scale > 0")
        ax = self.axes
        if len(ax) != 3 or sum(ax) != self.head_dim or any(a < 0 or a % 2 for a in ax):
            raise ValueError("rope_dims must be three even numbers that sum to the head dimension")
        for name in ("rope_theta", "rope_theta_hw"):
            v = getattr(self, name)
            if not math.isfinite(v) or v <= 0:
                raise ValueError(f"{name} must be a finite positive number")
        if not 0 < self.norm_eps < 1:
            raise ValueError("norm_eps must be in (0, 1)")
        if not 0 <= self.doc_start_id < self.vocab_size:
            raise ValueError("doc_start_id must be a token id")
        if self.sliding_window < 0 or self.global_every < 1:
            raise ValueError("sliding_window must be >= 0 and global_every >= 1")
        if self.patch_dim < 0 or self.sensor_dim < 0:
            raise ValueError("input dimensions cannot be negative")
        if isinstance(self.mtp_depth, bool) or not isinstance(self.mtp_depth, int) or not 0 <= self.mtp_depth <= 4:
            raise ValueError("mtp_depth must be an integer in 0..4")
        if not math.isfinite(self.mtp_loss_weight) or self.mtp_loss_weight < 0:
            raise ValueError("mtp_loss_weight must be finite and >= 0")
        if isinstance(self.mtp_ce_stride, bool) or not isinstance(self.mtp_ce_stride, int) or self.mtp_ce_stride < 1:
            raise ValueError("mtp_ce_stride must be an integer >= 1")

    def to_json(self) -> dict:
        d = asdict(self)
        d["rope_dims"] = list(self.rope_dims)
        return {"architecture": ARCHITECTURE, **d}

    @staticmethod
    def from_json(d: dict) -> "Config":
        if d.get("architecture") != ARCHITECTURE:
            raise ValueError(f"not a {ARCHITECTURE} config")
        known = {f.name for f in fields(Config)}
        extra = set(d) - known - {"architecture"}
        if extra:
            raise ValueError("unknown config fields: " + ", ".join(sorted(extra)))
        kw = {k: v for k, v in d.items() if k in known}
        kw["rope_dims"] = tuple(kw.get("rope_dims", ()))
        c = Config(**kw)
        c.validate()
        return c


class RMSNorm(nn.Module):
    """Computed in float32 with an explicit eps, then cast back."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight.to(dtype) * x32.to(dtype)


def _axis_angles(pos: torch.Tensor, dim: int, theta: float) -> torch.Tensor:
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=pos.device, dtype=torch.float32) / dim))
    return pos.float()[..., None] * inv                                   # [B, T, dim/2]


def rope_tables(c: Config, seq: torch.Tensor, hw: torch.Tensor | None, dtype: torch.dtype):
    """cos and sin for rotate-half RoPE over (sequence, height, width).

    ``seq`` is [B, T]; ``hw`` is [B, T, 2] or None (all zero, which is what text uses). Each axis
    owns a block of the head dimension. The halves are laid out so that rotate_half pairs
    dimension i with i + head_dim/2, as in Gen6LM."""
    dt, dh, dw = c.axes
    parts = [_axis_angles(seq, dt, c.rope_theta)] if dt else []
    if dh or dw:
        if hw is None:
            hw = torch.zeros(*seq.shape, 2, dtype=torch.long, device=seq.device)
        if dh:
            parts.append(_axis_angles(hw[..., 0], dh, c.rope_theta_hw))
        if dw:
            parts.append(_axis_angles(hw[..., 1], dw, c.rope_theta_hw))
    half = torch.cat(parts, dim=-1)                                       # [B, T, hd/2]
    angles = torch.cat((half, half), dim=-1)                              # [B, T, hd]
    return angles.cos().to(dtype)[:, None], angles.sin().to(dtype)[:, None]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class Cache:
    """Keys (after QK-norm and RoPE) and values per layer, plus each cached token's document id.

    When ``max_len`` is None (default), buffers grow dynamically via ``torch.cat`` (backward-compatible).
    When ``max_len`` is a positive int, buffers are pre-allocated (eagerly if shape/dtype/device are
    given, otherwise lazily on the first write) and updated in-place via slice writes
    ``buf[:, :, past:past+t] = ...`` with zero per-token reallocations.
    """

    def __init__(
        self,
        n_layers: int,
        max_len: int | None = None,
        *,
        batch_size: int | None = None,
        n_kv_heads: int | None = None,
        head_dim: int | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ):
        if max_len is not None and (isinstance(max_len, bool) or not isinstance(max_len, int) or max_len <= 0):
            raise ValueError("max_len must be a positive integer or None")
        self.n_layers = n_layers
        self.max_len = max_len
        self.k: list[torch.Tensor | None] = [None] * n_layers
        self.v: list[torch.Tensor | None] = [None] * n_layers
        self.doc: torch.Tensor | None = None
        self.pos_offset: torch.Tensor | None = None
        self.length = 0
        self._single_doc = True
        if (
            max_len is not None
            and batch_size is not None
            and n_kv_heads is not None
            and head_dim is not None
            and dtype is not None
            and device is not None
        ):
            for i in range(n_layers):
                self.k[i] = torch.empty((batch_size, n_kv_heads, max_len, head_dim), dtype=dtype, device=device)
                self.v[i] = torch.empty((batch_size, n_kv_heads, max_len, head_dim), dtype=dtype, device=device)
            self.doc = torch.empty((batch_size, max_len), dtype=torch.long, device=device)

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append ``k, v`` of shape ``[B, H_kv, T, D]`` starting at ``self.length`` and return active prefix."""
        past = self.length
        b, h_kv, t, hd = k.shape
        end = past + t
        if self.max_len is not None:
            if end > self.max_len:
                raise ValueError(f"cache overflow: {end} exceeds static max_len={self.max_len}")
            buf_k = self.k[layer]
            buf_v = self.v[layer]
            if (
                buf_k is None
                or buf_v is None
                or (past == 0 and (buf_k.shape[0] != b or buf_k.dtype != k.dtype or buf_k.device != k.device))
            ):
                buf_k = torch.empty((b, h_kv, self.max_len, hd), dtype=k.dtype, device=k.device)
                buf_v = torch.empty((b, h_kv, self.max_len, hd), dtype=v.dtype, device=v.device)
                self.k[layer] = buf_k
                self.v[layer] = buf_v
            elif buf_k.shape[0] != b:
                raise ValueError(f"cache batch size mismatch: expected {buf_k.shape[0]}, got {b}")
            with torch.no_grad():
                buf_k[:, :, past:end] = k
                buf_v[:, :, past:end] = v
            return buf_k[:, :, :end], buf_v[:, :, :end]
        if self.k[layer] is not None and past > 0:
            k = torch.cat((self.k[layer], k), dim=2)
            v = torch.cat((self.v[layer], v), dim=2)
        self.k[layer], self.v[layer] = k, v
        return k, v

    def update_doc(self, doc_new: torch.Tensor) -> torch.Tensor:
        """Append ``doc_new`` of shape ``[B, T]`` starting at ``self.length`` and return active prefix."""
        past = self.length
        b, t = doc_new.shape
        end = past + t
        if self.max_len is not None:
            if end > self.max_len:
                raise ValueError(f"cache overflow: {end} exceeds static max_len={self.max_len}")
            if self.doc is None or (past == 0 and (self.doc.shape[0] != b or self.doc.device != doc_new.device)):
                self.doc = torch.empty((b, self.max_len), dtype=torch.long, device=doc_new.device)
            elif self.doc.shape[0] != b:
                raise ValueError(f"cache batch size mismatch: expected {self.doc.shape[0]}, got {b}")
            self.doc[:, past:end] = doc_new
            return self.doc[:, :end]
        doc_all = doc_new if (self.doc is None or past == 0) else torch.cat((self.doc, doc_new), dim=1)
        self.doc = doc_all
        return doc_all

    def truncate(self, new_length: int) -> None:
        if new_length < 0 or new_length > self.length:
            raise ValueError(f"invalid truncate length {new_length} for cache length {self.length}")
        if self.max_len is None:
            self.k = [None if (t is None or new_length == 0) else t[:, :, :new_length] for t in self.k]
            self.v = [None if (t is None or new_length == 0) else t[:, :, :new_length] for t in self.v]
            if self.doc is not None:
                self.doc = None if new_length == 0 else self.doc[:, :new_length]
        self.length = new_length
        if new_length == 0:
            self.pos_offset = None
            self._single_doc = True

    def reset(self) -> None:
        """Reset active length to 0 while keeping any static pre-allocated buffers."""
        self.truncate(0)


_COMPILED_FLEX = None
_RAW_FLEX = None
_FLEX_BWD_PATCHED = False


@torch.compiler.disable
def _patch_flex_bwd_torch26() -> None:
    """Work around PyTorch 2.6.0 #141603 where SM80/SM90 head_dim=128 default bwd uses num_warps=8
    and flex_attention_backward unconditionally filters out num_warps==8 -> NoValidChoicesError.
    Using (64, 64, 4, 2) avoids both the crash and (64, 128, 4, *) register spills (5.6ms vs 146ms)."""
    global _FLEX_BWD_PATCHED
    if _FLEX_BWD_PATCHED or not torch.__version__.startswith("2.6."):
        return
    _FLEX_BWD_PATCHED = True
    try:
        import importlib

        importlib.import_module("torch._inductor.lowering")  # avoid circular import in torch 2.6
        _fa_mod = importlib.import_module("torch._inductor.kernel.flex_attention")

        _orig_bwd = _fa_mod._get_default_config_bwd

        def _safe_bwd(query):
            b1, b2, w, s = _orig_bwd(query)
            if w == 8:
                return (64, 64, 4, 2)
            return (b1, b2, w, s)

        _fa_mod._get_default_config_bwd = _safe_bwd
    except Exception:
        pass


def _get_flex_attention():
    """Return raw flex_attention when already inside torch.compile, else a Triton-compiled wrapper."""
    global _COMPILED_FLEX, _RAW_FLEX
    _patch_flex_bwd_torch26()
    if _RAW_FLEX is None:
        from torch.nn.attention.flex_attention import flex_attention

        _RAW_FLEX = flex_attention
    if torch.compiler.is_compiling():
        return _RAW_FLEX
    if _COMPILED_FLEX is None:
        _COMPILED_FLEX = torch.compile(_RAW_FLEX)
    return _COMPILED_FLEX


class Attention(nn.Module):
    def __init__(self, c: Config, layer: int):
        super().__init__()
        self.c, self.local = c, not c.is_global(layer)
        self.use_rope = self.local or c.global_rope
        self.attn_backend = "sdpa"  # "sdpa" (default reference) or "flex" (block-sparse FlashAttention)
        hd = c.head_dim
        self.q = nn.Linear(c.d_model, c.n_heads * hd, bias=False)
        self.k = nn.Linear(c.d_model, c.n_kv_heads * hd, bias=False)
        self.v = nn.Linear(c.d_model, c.n_kv_heads * hd, bias=False)
        self.proj = nn.Linear(c.n_heads * hd, c.d_model, bias=False)
        if c.attn_gate == "head":
            self.gate = nn.Linear(c.d_model, c.n_heads, bias=False)
        elif c.attn_gate == "elem":
            self.gate = nn.Linear(c.d_model, c.n_heads * hd, bias=False)
        else:
            self.gate = None
        if c.qk_norm:
            self.q_norm, self.k_norm = RMSNorm(hd, c.norm_eps), RMSNorm(hd, c.norm_eps)

    def forward(self, x, cos, sin, allowed, cache: Cache | None, layer: int, positions: torch.Tensor | None = None):
        b, t, _ = x.shape
        c, hd = self.c, self.c.head_dim
        q = self.q(x).view(b, t, c.n_heads, hd)
        k = self.k(x).view(b, t, c.n_kv_heads, hd)
        v = self.v(x).view(b, t, c.n_kv_heads, hd)
        if c.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if self.use_rope:
            cos_q, sin_q = cos.to(q.dtype), sin.to(q.dtype)
            q = q * cos_q + rotate_half(q) * sin_q
            k = k * cos_q + rotate_half(k) * sin_q
        elif c.nope_temp_beta > 0 and positions is not None:
            # Llama-4 log-position temperature scaling for long-context NoPE global layers
            scale = 1.0 + c.nope_temp_beta * torch.log(
                1.0 + torch.floor((positions.float() + 1.0) / c.nope_temp_scale)
            )
            q = q * scale.to(q.dtype)[:, None, :, None]
        if cache is not None:
            k, v = cache.update(layer, k, v)
        rep = c.n_heads // c.n_kv_heads
        mask = allowed["local" if self.local else "global"]
        if self.local and c.sliding_window and mask is None and cache is not None and t == 1 and k.shape[2] > c.sliding_window:
            k = k[:, :, -c.sliding_window:]
            v = v[:, :, -c.sliding_window:]
        if self.attn_backend == "flex" and cache is None and mask is not None and not isinstance(mask, torch.Tensor):
            out = _get_flex_attention()(q, k, v, block_mask=mask, enable_gqa=(rep > 1))
        else:
            use_gqa = rep > 1 and (mask is None or isinstance(mask, torch.Tensor))
            if use_gqa:
                if mask is None:
                    out = F.scaled_dot_product_attention(q, k, v, is_causal=(t > 1), enable_gqa=True)
                else:
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
            else:
                k_att, v_att = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
                if mask is None:
                    out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=(t > 1))
                else:
                    out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=mask)
        if self.gate is not None:
            if c.attn_gate == "head":
                g = torch.sigmoid(self.gate(x)).transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]
                out = out * g
            else:
                g = torch.sigmoid(self.gate(x)).view(b, t, c.n_heads, hd).transpose(1, 2)
                out = out * g
        return self.proj(out.transpose(1, 2).reshape(b, t, c.n_heads * hd))


class DenseFFN(nn.Module):
    def __init__(self, c: Config, width: int | None = None):
        super().__init__()
        w = c.dense_ffn_width() if width is None else int(width)
        self.gate = nn.Linear(c.d_model, w, bias=False)
        self.up = nn.Linear(c.d_model, w, bias=False)
        self.down = nn.Linear(w, c.d_model, bias=False)

    def forward(self, z, k=None):
        return self.down(F.silu(self.gate(z)) * self.up(z)), None


class _FP32Linear(nn.Linear):
    """Linear projection that always runs in float32 (even under autocast or with bf16 weights)."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=input.device.type, enabled=False):
            return F.linear(
                input.float(),
                self.weight.float(),
                None if self.bias is None else self.bias.float(),
            )


class ExpertFFN(nn.Module):
    """``n_experts`` SwiGLU experts and a router. Each token is sent to its top-k experts and their
    outputs are combined with the router's weights renormalised over the chosen k.

    Experts are stored as stacked tensors so that a model of any size has the same handful of
    parameters per layer.

    Two kernels compute the same thing. ``kernel = "loop"`` visits the experts one at a time; it
    is the plain reference. ``kernel = "grouped"`` sorts the work by expert first (see
    ``_grouped``) and has to match the reference to rounding. The trainer picks; the default here
    is the reference.

    Timings that shaped this, one D0 layer, forward and backward, RTX A6000, bf16, 2026-11-14:
    the loop as first written 113 ms; the loop with the weights split once 35 ms; sorted and cut
    once 24 ms; padded batched product 14 ms when routing is even and 42 ms when one expert has six
    times its share.

    Two ways to keep the experts' loads even, both off or on by config, for the three-way test:

    - the **penalty** (``balance_coeff``): a term added to the loss that is zero when load and mean
      router probability are even. It pulls on the router's weights through the gradient.
    - the **bias** (``balance_bias_rate``): one number per expert, ``route_bias``, added to the
      router's probabilities only when choosing which experts a token goes to. The mixing weights
      still come from the probabilities without it, and no gradient touches it. After each step
      the trainer calls ``PrimeLM.balance_step`` with the step's counts: an expert above the even
      share has its bias lowered by the rate, one below has it raised (Wang et al. 2024,
      "Auxiliary-loss-free load balancing"). It is a buffer, so checkpoints carry it."""

    WASTE_LIMIT = 1.5                # padding beyond this multiple of the real work: cut, don't pad

    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        e, d, f = c.n_experts, c.d_model, c.expert_size
        self.router = _FP32Linear(d, e, bias=False)
        # Fused [E, 2*F, D] gate+up projection (rows [:f] = gate, [f:] = up) so every MoE kernel
        # runs 2 grouped GEMMs per layer instead of 3 and reads x from HBM once.
        self.gate_up = nn.Parameter(torch.empty(e, 2 * f, d))
        self.down = nn.Parameter(torch.empty(e, d, f))
        for i in range(e):
            nn.init.kaiming_uniform_(self.gate_up[i, :f], a=math.sqrt(5))  # as nn.Linear's default
        for i in range(e):
            nn.init.kaiming_uniform_(self.gate_up[i, f:], a=math.sqrt(5))
        for i in range(e):
            nn.init.kaiming_uniform_(self.down[i], a=math.sqrt(5))
        nn.init.normal_(self.router.weight, mean=0.0, std=c.router_init_std)
        self.register_buffer("route_bias", torch.zeros(e))
        self.shared = DenseFFN(c, width=c.n_shared_experts * f) if c.n_shared_experts > 0 else None
        self.kernel = "loop"
        self.last_kernel = None      # which kernel the last forward really used

    def _grouped(self, flat: torch.Tensor, top_i: torch.Tensor, weights: torch.Tensor):
        """The experts' work, sorted by expert first.

        Each token has k (token, expert) pairs. The pairs are sorted by expert, so each expert's
        tokens sit together. Then one of two things, whichever is cheaper for this batch:

        - **padded**: when the experts' loads are close to even, the pairs are laid out as one row
          per expert, padded with zeros to the busiest expert's length, and three batched products
          do every expert at once. A padded slot is a zero vector: it comes out as zero and sends
          no gradient anywhere.
        - **cut**: when one expert is much busier than the rest, padding would cost more than the
          work. The sorted pairs are cut once into one piece per expert and each piece goes through
          its expert. Nothing is padded, so the cost does not depend on how uneven the routing is.

        Either way the results go back to token order and each token's k outputs are added with
        the router's weights. Returns the output, the count per expert, and which way was used."""
        n, k = top_i.shape
        e = self.c.n_experts
        expert = top_i.reshape(-1)                                    # [n * k], token order
        counts = torch.bincount(expert, minlength=e)
        longest = int(counts.max())
        order = torch.argsort(expert, stable=True)                    # pairs grouped by expert
        token = torch.arange(n, device=flat.device).repeat_interleave(k)[order]
        back = torch.empty_like(order)
        back[order] = torch.arange(n * k, device=flat.device)
        if e * longest <= self.WASTE_LIMIT * n * k:
            way = "grouped-padded"
            e_sorted = expert[order]
            place = torch.arange(n * k, device=flat.device) - (counts.cumsum(0) - counts)[e_sorted]
            x = flat.new_zeros(e, longest, flat.shape[1])
            x[e_sorted, place] = flat[token]
            g, u = torch.bmm(x, self.gate_up.transpose(1, 2)).chunk(2, dim=-1)
            hidden = F.silu(g) * u
            y = torch.bmm(hidden, self.down.transpose(1, 2))[e_sorted, place]   # [n * k, d], sorted order
        else:
            way = "grouped-cut"
            gate_up, down = self.gate_up.unbind(0), self.down.unbind(0)
            pieces = torch.split(flat[token], counts.tolist())
            ys = []
            for i, x in enumerate(pieces):
                if len(x):
                    g, u = F.linear(x, gate_up[i]).chunk(2, dim=-1)
                    ys.append(F.linear(F.silu(g) * u, down[i]))
            y = torch.cat(ys)
        y = y[back].view(n, k, -1)                                    # token order again
        return (y * weights.unsqueeze(-1)).sum(dim=1).to(flat.dtype), counts.to(torch.float32), way

    @staticmethod
    @torch.compiler.disable
    def _run_torch_grouped_mm(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        kind = x.device.type
        dt = torch.get_autocast_dtype(kind) if torch.is_autocast_enabled(kind) else x.dtype
        x_c = x if x.dtype == dt else x.to(dt)
        w_t = (w if w.dtype == dt else w.to(dt)).transpose(1, 2)
        return torch._grouped_mm(x_c, w_t, offs=offs)

    def _grouped_mm(self, flat: torch.Tensor, top_i: torch.Tensor, weights: torch.Tensor):
        """Zero-sync grouped GEMM MoE via torch._grouped_mm (PyTorch 2.9 optimizes SM90+ Hopper
        via CUTLASS and falls back on SM80/SM89; prefer 'triton' on SM80/SM89)."""
        n, k = top_i.shape
        e = self.c.n_experts
        expert = top_i.reshape(-1)
        counts = flat.new_zeros(e, dtype=torch.int32)
        counts.scatter_add_(0, expert, torch.ones_like(expert, dtype=torch.int32))
        offs = counts.cumsum(0, dtype=torch.int32)
        order = torch.argsort(expert, stable=True)
        token = torch.div(order, k, rounding_mode="floor")
        back = torch.empty_like(order)
        back.scatter_(0, order, torch.arange(n * k, device=flat.device, dtype=order.dtype))

        x = flat.index_select(0, token)
        g, u = self._run_torch_grouped_mm(x, self.gate_up, offs).chunk(2, dim=-1)
        h = F.silu(g) * u
        y = self._run_torch_grouped_mm(h, self.down, offs)
        y = y[back].view(n, k, -1)
        return (y * weights.unsqueeze(-1)).sum(dim=1).to(flat.dtype), counts.to(torch.float32), "grouped-mm"

    def _triton_grouped(self, flat: torch.Tensor, top_i: torch.Tensor, weights: torch.Tensor):
        """Single-launch persistent Triton grouped GEMM MoE (SM80 A100 / SM89 L4 / SM90 H100)."""
        from .moe_triton import triton_grouped_linear

        n, k = top_i.shape
        e = self.c.n_experts
        expert = top_i.reshape(-1)
        counts = flat.new_zeros(e, dtype=torch.int32)
        counts.scatter_add_(0, expert, torch.ones_like(expert, dtype=torch.int32))
        offs = counts.cumsum(0, dtype=torch.int32)
        order = torch.argsort(expert, stable=True)
        token = torch.div(order, k, rounding_mode="floor")
        back = torch.empty_like(order)
        back.scatter_(0, order, torch.arange(n * k, device=flat.device, dtype=order.dtype))

        x = flat.index_select(0, token)
        g, u = triton_grouped_linear(x, self.gate_up, offs).chunk(2, dim=-1)
        h = F.silu(g) * u
        y = triton_grouped_linear(h, self.down, offs)
        y = y[back].view(n, k, -1)
        return (y * weights.unsqueeze(-1)).sum(dim=1).to(flat.dtype), counts.to(torch.float32), "triton"

    def _decode_one(self, flat: torch.Tensor, top_i: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Fast single-token MoE inference path (n == 1, no grad).

        - CUDA: zero-sync static-shape ``index_select`` + ``torch.bmm`` over the ``k`` active
          experts (CUDA-Graph / ``torch.compile`` friendly, avoids ``BLOCK_M=64`` Triton padding
          and ``argsort``/``scatter`` overhead).
        - CPU: direct ``F.linear`` over the ``k`` selected expert views (avoids 47-expert loop,
          ``unbind(0)``, and ``nonzero()`` calls, and avoids copying expert weights into a new
          tensor).
        """
        idx = top_i[0]
        w0 = weights[0]
        if flat.is_cuda:
            w_gu = self.gate_up.index_select(0, idx)
            w_dn = self.down.index_select(0, idx)
            x_k = flat.expand(idx.shape[0], -1).unsqueeze(-1)
            g, u = torch.bmm(w_gu, x_k).squeeze(-1).chunk(2, dim=-1)
            y = torch.bmm(w_dn, (F.silu(g) * u).unsqueeze(-1)).squeeze(-1)
            return (y * w0.unsqueeze(-1)).sum(dim=0, keepdim=True).to(flat.dtype)
        acc: torch.Tensor | None = None
        for j, e_id in enumerate(idx.tolist()):
            g, u = F.linear(flat, self.gate_up[e_id]).chunk(2, dim=-1)
            y = F.linear(F.silu(g) * u, self.down[e_id])
            term = y * w0[j]
            acc = term if acc is None else acc + term
        assert acc is not None
        return acc.to(flat.dtype)

    def _route_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """Compute float32 router logits through ``self.router`` so hooks fire in both fp32 and bf16."""
        return self.router(flat.float())

    def forward(
        self,
        z: torch.Tensor,
        k: int | None = None,
        *,
        _eager: bool = False,
        collect_stats: bool = True,
    ):
        c = self.c
        k = c.k_active if k is None else int(k)
        if not 1 <= k <= c.n_experts:
            raise ValueError("k must be between 1 and n_experts")
        b, t, d = z.shape
        flat = z.reshape(b * t, d)
        with torch.autocast(device_type=z.device.type, enabled=False):
            scores = self._route_logits(flat)
            if c.router_activation == "sigmoid":
                probs = scores.sigmoid()                              # [N, E] in (0, 1), non-competing
                norm_probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-9) if collect_stats else probs
            else:
                probs = scores.softmax(dim=-1)                        # [N, E]
                norm_probs = probs
            if c.balance_bias_rate > 0:                               # the bias chooses; it does not weigh
                top_i = (probs + self.route_bias.float()).topk(k, dim=-1).indices
                top_p = probs.gather(-1, top_i)
            else:
                top_p, top_i = probs.topk(k, dim=-1)                  # [N, k]
            weights = (top_p / top_p.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(z.dtype)
        if flat.shape[0] == 1 and not torch.is_grad_enabled():
            out = self._decode_one(flat, top_i, weights)
            self.last_kernel = "decode-one"
            if not collect_stats:
                routed_out = out.view(b, t, d)
                if self.shared is not None:
                    shared = PrimeLM._unwrap_submod(self.shared) if _eager else self.shared
                    shared_out, _ = shared(z)
                    routed_out = routed_out + shared_out
                return routed_out, None
            counts = flat.new_zeros(c.n_experts, dtype=torch.float32)
            counts.scatter_add_(0, top_i[0], torch.ones(k, device=flat.device, dtype=torch.float32))
        elif self.kernel == "triton":
            out, counts, self.last_kernel = self._triton_grouped(flat, top_i, weights)
        elif self.kernel == "grouped_mm":
            out, counts, self.last_kernel = self._grouped_mm(flat, top_i, weights)
        elif self.kernel == "grouped":
            out, counts, self.last_kernel = self._grouped(flat, top_i, weights)
        else:
            self.last_kernel = "loop"
            # the weights are split once here; picking gate_up[e] inside the loop made autograd build a
            # full-size zero block for every pick, which was most of a D0 step (measured 2026-11-14)
            gate_up, down = self.gate_up.unbind(0), self.down.unbind(0)
            out = torch.zeros_like(flat)
            counts = torch.zeros(c.n_experts, device=z.device)
            for e in range(c.n_experts):
                rows, slot = (top_i == e).nonzero(as_tuple=True)
                if rows.numel() == 0:                                 # an idle expert: nothing to do
                    continue
                x = flat[rows]
                g, u = F.linear(x, gate_up[e]).chunk(2, dim=-1)
                y = F.linear(F.silu(g) * u, down[e])
                out.index_add_(0, rows, y * weights[rows, slot][:, None])
                counts[e] = rows.numel()
        if not collect_stats and not torch.is_grad_enabled():
            routed_out = out.view(b, t, d)
            if self.shared is not None:
                shared = PrimeLM._unwrap_submod(self.shared) if _eager else self.shared
                shared_out, _ = shared(z)
                routed_out = routed_out + shared_out
            return routed_out, None
        load = counts / counts.sum().clamp_min(1.0)                   # share of routed tokens
        importance = norm_probs.mean(dim=0)                           # mean normalized router probability
        # zero when every expert has equal load and equal mean probability, positive otherwise
        balance = c.n_experts * (load.detach() * importance).sum() - 1.0
        if not self.router.weight.requires_grad:
            balance = balance.detach()
        entropy = -(norm_probs * norm_probs.clamp_min(1e-9).log()).sum(-1).mean() / math.log(c.n_experts) \
            if c.n_experts > 1 else norm_probs.new_zeros(())
        # Avoid per-layer CPU-GPU synchronization stall when running zero-sync GPU MoE kernels
        idle_val = (counts == 0).sum().detach() if self.kernel in ("grouped_mm", "triton") else int((counts == 0).sum())
        stats = {"load": load.detach(), "counts": counts.detach(), "balance": balance,
                 "entropy": entropy.detach(), "idle": idle_val, "k": k}
        routed_out = out.view(b, t, d)
        if self.shared is not None:
            shared = PrimeLM._unwrap_submod(self.shared) if _eager else self.shared
            shared_out, _ = shared(z)
            routed_out = routed_out + shared_out
        return routed_out, stats


class Block(nn.Module):
    def __init__(self, c: Config, layer: int, *, force_dense: bool = False):
        super().__init__()
        self.pre_attn = RMSNorm(c.d_model, c.norm_eps)
        self.attn = Attention(c, layer)
        self.pre_ffn = RMSNorm(c.d_model, c.norm_eps)
        self.ffn = DenseFFN(c) if force_dense else (ExpertFFN(c) if c.is_moe_layer(layer) else DenseFFN(c))
        self.layer = layer

    @torch.compiler.disable
    def _forward_cached(self, x, cos, sin, allowed, cache, k, positions=None, *, collect_stats: bool = True):
        pre_attn = PrimeLM._unwrap_submod(self.pre_attn)
        attn = PrimeLM._unwrap_submod(self.attn)
        pre_ffn = PrimeLM._unwrap_submod(self.pre_ffn)
        ffn = PrimeLM._unwrap_submod(self.ffn)
        x = x + attn(pre_attn(x), cos, sin, allowed, cache, self.layer, positions=positions)
        if isinstance(ffn, ExpertFFN):
            y, stats = ffn(pre_ffn(x), k, _eager=True, collect_stats=collect_stats)
        else:
            y, stats = ffn(pre_ffn(x), k)
        return x + y, stats

    def forward(self, x, cos, sin, allowed, cache, k, positions=None, *, collect_stats: bool = True):
        if cache is not None:
            return self._forward_cached(x, cos, sin, allowed, cache, k, positions=positions, collect_stats=collect_stats)
        x = x + self.attn(self.pre_attn(x), cos, sin, allowed, cache, self.layer, positions=positions)
        if isinstance(self.ffn, ExpertFFN):
            y, stats = self.ffn(self.pre_ffn(x), k, collect_stats=collect_stats)
        else:
            y, stats = self.ffn(self.pre_ffn(x), k)
        return x + y, stats


class LossInPieces(torch.autograd.Function):
    """Next-token cross-entropy without holding every position's row of scores at once.

    The scores are ``positions x vocabulary`` numbers. With a 131,072-token vocabulary that table,
    and the copies the loss makes of it, is most of a small model's memory. Here the positions are
    taken ``chunk`` at a time: each piece's scores are made, its loss added up, and the two
    gradients that matter (with respect to the hidden states and to the output matrix) worked out
    there and then, after which the scores are thrown away. The backward pass hands back those
    stored gradients. The scores are computed once, and the result is the plain loss to within
    floating-point rounding.

    The gradients are written out by hand, not asked of autograd piece by piece. For cross-entropy
    the gradient with respect to the scores is ``softmax - one_hot``; the two that are kept follow
    from it by one matrix product each. A first version used autograd inside the loop and held a
    copy of the output matrix per piece, so small pieces cost more memory than no pieces
    (measured 2026-11-14). Under autocast the products run in the autocast type, as the plain
    path's do, and the output matrix is converted once."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk):
        kind = hidden.device.type
        dtype = torch.get_autocast_dtype(kind) if torch.is_autocast_enabled(kind) else weight.dtype
        w = weight.to(dtype)
        count = (targets != -100).sum().clamp_min(1)
        total = torch.zeros((), dtype=torch.float32, device=hidden.device)
        g_hidden = torch.zeros_like(hidden)
        g_weight = torch.zeros_like(weight)
        for a in range(0, hidden.shape[0], chunk):
            h = hidden[a:a + chunk].to(dtype)
            t = targets[a:a + chunk]
            rows = (t != -100).nonzero().squeeze(1)             # positions that are scored
            logp = F.log_softmax((h @ w.t()).float(), dim=-1)
            total -= logp[rows, t[rows]].sum()
            d = logp.exp_()                                     # softmax, in the same memory
            d[rows, t[rows]] -= 1.0                             # ... minus one at the right answer
            d[t == -100] = 0.0
            d = d.to(dtype)
            g_hidden[a:a + chunk] = (d @ w).to(g_hidden.dtype)
            g_weight += (d.t() @ h).to(g_weight.dtype)
        ctx.save_for_backward(g_hidden / count, g_weight / count)
        return total / count

    @staticmethod
    def backward(ctx, grad):
        g_hidden, g_weight = ctx.saved_tensors
        return grad * g_hidden, grad * g_weight, None, None


class MTPHead(nn.Module):
    """DeepSeek-V3 style Multi-Token Prediction module (shares embed & output head with PrimeLM).

    Fuses `[RMSNorm(h_prev) || RMSNorm(embed(x_{t+d}))]` via a linear projection into a single
    lightweight dense transformer block (local RoPE/SWA when sliding_window > 0), producing a
    hidden state predicting token `t + d + 1` with zero cross-document leakage.
    """

    def __init__(self, c: Config):
        super().__init__()
        self.norm_h = RMSNorm(c.d_model, c.norm_eps)
        self.norm_e = RMSNorm(c.d_model, c.norm_eps)
        self.proj = nn.Linear(2 * c.d_model, c.d_model, bias=False)
        self.block = Block(c, layer=0, force_dense=True)
        self.out_norm = RMSNorm(c.d_model, c.norm_eps)

    @torch.compiler.disable
    def _forward_cached(self, h_prev, e_next, cos, sin, allowed, cache, positions=None):
        nh = PrimeLM._unwrap_submod(self.norm_h)(h_prev)
        ne = PrimeLM._unwrap_submod(self.norm_e)(e_next)
        x = PrimeLM._unwrap_submod(self.proj)(torch.cat((nh, ne), dim=-1))
        x, _ = self.block(x, cos, sin, allowed, cache, None, positions=positions)
        return PrimeLM._unwrap_submod(self.out_norm)(x)

    def forward(self, h_prev, e_next, cos, sin, allowed, cache=None, positions=None):
        if cache is not None:
            return self._forward_cached(h_prev, e_next, cos, sin, allowed, cache, positions=positions)
        x = self.proj(torch.cat((self.norm_h(h_prev), self.norm_e(e_next)), dim=-1))
        x, _ = self.block(x, cos, sin, allowed, None, None, positions=positions)
        return self.out_norm(x)


class PrimeLM(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        c.validate()
        self.config = c
        self.embed = nn.Embedding(c.vocab_size, c.d_model)
        self.blocks = nn.ModuleList([Block(c, i) for i in range(c.n_layers)])
        self.norm = RMSNorm(c.d_model, c.norm_eps)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        if c.tie_embeddings:
            self.head.weight = self.embed.weight
        self.mtp_heads = nn.ModuleList([MTPHead(c) for _ in range(c.mtp_depth)])
        self.patch_in = nn.Linear(c.patch_dim, c.d_model, bias=False) if c.patch_dim else None
        self.sensor_in = nn.Linear(c.sensor_dim, c.d_model, bias=False) if c.sensor_dim else None
        self.attn_backend = "sdpa"   # "sdpa" (default) or "flex" (Triton block-sparse FlashAttention)
        self.loss_backend = "auto"   # "auto" (LossInPieces when loss_chunk>0), or "liger" (Triton fused linear+CE)
        self._liger_ce = None
        self._rope_cache: tuple[torch.device, torch.dtype, torch.Tensor, torch.Tensor] | None = None

    def _rope_for(self, positions: torch.Tensor, hw: torch.Tensor | None, dtype: torch.dtype):
        """Fast cached RoPE cos/sin lookup for text sequences (hw is None)."""
        if hw is not None:
            return rope_tables(self.config, positions, hw, dtype)
        rc = self._rope_cache
        dev = positions.device
        if rc is None or rc[0] != dev or rc[1] != dtype:
            seq_all = torch.arange(self.config.max_seq_len, device=dev, dtype=torch.long)[None, :]
            cos_all, sin_all = rope_tables(self.config, seq_all, None, dtype)
            rc = (dev, dtype, cos_all[0, 0], sin_all[0, 0])  # [max_seq_len, hd]
            self._rope_cache = rc
        return rc[2][positions][:, None], rc[3][positions][:, None]

    @staticmethod
    def _unwrap_submod(mod: nn.Module) -> nn.Module:
        while hasattr(mod, "_orig_mod"):
            mod = mod._orig_mod  # type: ignore[assignment]
        return mod

    def set_backends(self, *, expert_kernel: str | None = None, attn_backend: str | None = None,
                     loss_backend: str | None = None) -> None:
        """Configure high-throughput GPU kernels cleanly without changing model config/weights."""
        if attn_backend is not None:
            if attn_backend not in ("sdpa", "flex"):
                raise ValueError('attn_backend must be "sdpa" or "flex"')
            if attn_backend == "flex":
                _patch_flex_bwd_torch26()
            self.attn_backend = attn_backend
            for block in self.blocks:
                self._unwrap_submod(block.attn).attn_backend = attn_backend
            for mtp in self.mtp_heads:
                self._unwrap_submod(mtp.block.attn).attn_backend = attn_backend
        if expert_kernel is not None:
            if expert_kernel not in ("loop", "grouped", "grouped_mm", "triton"):
                raise ValueError('expert_kernel must be "loop", "grouped", "grouped_mm", or "triton"')
            for block in self.blocks:
                ffn = self._unwrap_submod(block.ffn)
                if isinstance(ffn, ExpertFFN):
                    ffn.kernel = expert_kernel
        if loss_backend is not None:
            if loss_backend not in ("auto", "liger"):
                raise ValueError('loss_backend must be "auto" or "liger"')
            self.loss_backend = loss_backend
            if loss_backend == "liger" and self._liger_ce is None:
                from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

                self._liger_ce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100)

    def compile_fast(self) -> None:
        """Apply the CUDA-verified per-submodule torch.compile recipe (FSDP2-safe, 3.56x L4 speedup).

        Compiles norms, attention (with FlexAttention), dense/shared FFNs, and ExpertFFN's router/
        permutation/SwiGLU/combine while keeping create_block_mask, Liger CE, and grouped GEMMs
        outside the outer Dynamo graph via @torch.compiler.disable.
        """
        if getattr(self, "_compiled_fast", False):
            return
        for block in self.blocks:
            block.pre_attn = torch.compile(block.pre_attn)
            block.pre_ffn = torch.compile(block.pre_ffn)
            block.attn = torch.compile(block.attn)
            ffn = self._unwrap_submod(block.ffn)
            if isinstance(ffn, ExpertFFN):
                if ffn.shared is not None:
                    ffn.shared = torch.compile(ffn.shared)
                block.ffn = torch.compile(block.ffn)
            else:
                block.ffn = torch.compile(block.ffn)
        for mtp in self.mtp_heads:
            mtp.norm_h = torch.compile(mtp.norm_h)
            mtp.norm_e = torch.compile(mtp.norm_e)
            mtp.proj = torch.compile(mtp.proj)
            mtp.block.pre_attn = torch.compile(mtp.block.pre_attn)
            mtp.block.pre_ffn = torch.compile(mtp.block.pre_ffn)
            mtp.block.attn = torch.compile(mtp.block.attn)
            mtp.block.ffn = torch.compile(mtp.block.ffn)
            mtp.out_norm = torch.compile(mtp.out_norm)
        self.norm = torch.compile(self.norm)
        self._compiled_fast = True

    @staticmethod
    def _strip_orig_mod(key: str) -> str:
        clean = key
        while "._orig_mod." in clean:
            clean = clean.replace("._orig_mod.", ".")
        while clean.startswith("_orig_mod."):
            clean = clean[len("_orig_mod."):]
        return clean

    def clean_state_dict(self) -> dict[str, torch.Tensor]:
        """Return state_dict with any torch.compile `_orig_mod.` wrappers stripped cleanly."""
        return {self._strip_orig_mod(k): v for k, v in self.state_dict().items()}

    def load_clean_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ):
        """Load a clean (or `_orig_mod.`-wrapped) state_dict into this model, mapping keys into any
        compiled submodule wrappers so `clean_state_dict()` round-trips cleanly after `compile_fast()`."""
        clean_to_live = {self._strip_orig_mod(k): k for k in self.state_dict().keys()}
        mapped: dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            clean = self._strip_orig_mod(k)
            mapped[clean_to_live.get(clean, k)] = v
        return self.load_state_dict(mapped, strict=strict, assign=assign)

    @torch.compiler.disable
    def _norm_cached(self, x: torch.Tensor) -> torch.Tensor:
        return self._unwrap_submod(self.norm)(x)

    # -- masks -----------------------------------------------------------------------------
    @torch.compiler.disable
    def _masks(
        self,
        input_ids: torch.Tensor,
        cache: Cache | None,
        *,
        need_global: bool = True,
        pos_offset: torch.Tensor | None = None,
    ):
        """Boolean masks [B, 1, T, K] (True = may attend) or FlexAttention BlockMask for packed docs."""
        c = self.config
        b, t = input_ids.shape
        past = cache.length if cache is not None else 0
        starts = (input_ids == c.doc_start_id).long()
        if cache is not None and past > 0 and cache.doc is not None:
            base = cache.doc[:, past - 1 : past]
        else:
            base = torch.zeros(b, 1, dtype=torch.long, device=input_ids.device)
        doc_new = base + starts.cumsum(dim=1)
        doc_all = cache.update_doc(doc_new) if cache is not None else doc_new
        if cache is not None and not input_ids.is_cuda:
            if past == 0:
                cache._single_doc = bool((doc_all == doc_all[:, :1]).all())
            elif cache._single_doc and bool((starts != 0).any()):
                cache._single_doc = False
            if t == 1 and pos_offset is None and (not c.doc_mask or cache._single_doc):
                return {"global": None, "local": None}
        elif cache is not None and t == 1 and pos_offset is None and not c.doc_mask:
            return {"global": None, "local": None}

        if self.attn_backend == "flex" and cache is None and input_ids.is_cuda:
            from torch.nn.attention.flex_attention import create_block_mask

            off = pos_offset
            global_mask = None
            if need_global or not c.sliding_window:
                if c.doc_mask and off is not None:
                    def _global_mod(bi, _h, qi, ki):
                        return (ki <= qi) & (doc_new[bi, qi] == doc_new[bi, ki]) & ((qi < off[bi]) | (ki >= off[bi]))
                elif c.doc_mask:
                    def _global_mod(bi, _h, qi, ki):
                        return (ki <= qi) & (doc_new[bi, qi] == doc_new[bi, ki])
                elif off is not None:
                    def _global_mod(bi, _h, qi, ki):
                        return (ki <= qi) & ((qi < off[bi]) | (ki >= off[bi]))
                else:
                    def _global_mod(_bi, _h, qi, ki):
                        return ki <= qi
                global_mask = create_block_mask(_global_mod, B=b, H=None, Q_LEN=t, KV_LEN=t, device=input_ids.device)
            local_mask = None
            if c.sliding_window:
                sw = c.sliding_window
                if c.doc_mask and off is not None:
                    def _local_mod(bi, _h, qi, ki):
                        return (ki <= qi) & ((qi - ki) < sw) & (doc_new[bi, qi] == doc_new[bi, ki]) & ((qi < off[bi]) | (ki >= off[bi]))
                elif c.doc_mask:
                    def _local_mod(bi, _h, qi, ki):
                        return (ki <= qi) & ((qi - ki) < sw) & (doc_new[bi, qi] == doc_new[bi, ki])
                elif off is not None:
                    def _local_mod(bi, _h, qi, ki):
                        return (ki <= qi) & ((qi - ki) < sw) & ((qi < off[bi]) | (ki >= off[bi]))
                else:
                    def _local_mod(_bi, _h, qi, ki):
                        return (ki <= qi) & ((qi - ki) < sw)
                local_mask = create_block_mask(_local_mod, B=b, H=None, Q_LEN=t, KV_LEN=t, device=input_ids.device)
            return {"global": global_mask, "local": local_mask}

        qpos = torch.arange(past, past + t, device=input_ids.device)
        kpos = torch.arange(past + t, device=input_ids.device)
        global_mask = (kpos[None, :] <= qpos[:, None])[None, None]
        if past > 0:
            one_doc = not c.doc_mask
        else:
            one_doc = not c.doc_mask or bool((doc_all == doc_all[:, :1]).all())
        if not one_doc:
            global_mask = global_mask & (doc_new[:, :, None] == doc_all[:, None, :])[:, None]
        if pos_offset is not None:
            q_is_pad = qpos[None, :] < pos_offset[:, None]            # [B, T]
            k_is_real = kpos[None, :] >= pos_offset[:, None]          # [B, K]
            global_mask = global_mask & (q_is_pad[:, :, None] | k_is_real[:, None, :])[:, None]
        local_mask = None
        if c.sliding_window:
            local_mask = global_mask & ((qpos[:, None] - kpos[None, :]) < c.sliding_window)[None, None]
        if one_doc and past == 0 and pos_offset is None:
            global_mask = None
        return {"global": global_mask, "local": local_mask}

    @torch.compiler.disable
    def _run_liger_ce(self, weight: torch.Tensor, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        kind = hidden.device.type
        w_dt = torch.get_autocast_dtype(kind) if torch.is_autocast_enabled(kind) else weight.dtype
        w = weight if weight.dtype == w_dt else weight.to(w_dt)
        h = hidden if hidden.dtype == w_dt else hidden.to(w_dt)
        return self._liger_ce(w, h, targets)

    # -- continuous inputs -----------------------------------------------------------------
    def _write(self, x, proj, values, where, what):
        """Project ``values`` [N, dim] and write them into x at ``where`` [N, 2] = (batch, time)."""
        if proj is None:
            raise ValueError(f"this model has no {what} input")
        if values.ndim != 2 or where.shape != (values.shape[0], 2):
            raise ValueError(f"{what} values must be [N, dim] with positions [N, 2]")
        x = x.clone()
        x[where[:, 0], where[:, 1]] = proj(values.to(proj.weight.dtype)).to(x.dtype)
        return x

    # -- forward ---------------------------------------------------------------------------
    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None,
                cache: Cache | None = None, k: int | None = None,
                patches: torch.Tensor | None = None, patch_at: torch.Tensor | None = None,
                sensors: torch.Tensor | None = None, sensor_at: torch.Tensor | None = None,
                hw: torch.Tensor | None = None, loss_chunk: int = 0,
                mtp_active: bool = True,
                pos_offset: torch.Tensor | None = None,
                *,
                return_logits: bool = True,
                return_hidden: bool = False,
                collect_stats: bool = True) -> dict:
        """``loss_chunk`` above zero computes the loss that many positions at a time and returns
        no logits (see ``LossInPieces``).

        ``patches`` / ``sensors`` are [N, dim] vectors written at ``patch_at`` / ``sensor_at``
        ([N, 2] of batch and time index). The token id at those positions is a placeholder and its
        embedding is replaced. ``hw`` [B, T, 2] gives height and width indices for RoPE; text
        leaves it None. Labels at continuous positions should be -100.

        ``pos_offset`` is an optional ``[B]`` long tensor of left-pad lengths (number of leading
        ``<|pad|>`` tokens before ``<|doc_start|>``). When provided (or persisted on ``cache``),
        RoPE positions are shifted by ``-pos_offset`` clamped at 0 and real tokens are masked from
        attending to left-pad slots, matching unpadded single-sequence forwards exactly.

        Set ``return_logits=False, return_hidden=True`` (with ``labels=None``) to obtain final
        normalized hidden states without projecting every position through ``self.head``.
        """
        c = self.config
        if input_ids.ndim != 2 or input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
            raise ValueError("invalid sequence")
        past = cache.length if cache is not None else 0
        b, t = input_ids.shape
        if past + t > c.max_seq_len:
            raise ValueError("sequence longer than max_seq_len")
        if pos_offset is None and cache is not None and cache.pos_offset is not None:
            pos_offset = cache.pos_offset
        if pos_offset is not None:
            if pos_offset.ndim != 1 or pos_offset.shape[0] != b:
                raise ValueError(f"pos_offset must have shape [{b}], got {tuple(pos_offset.shape)}")
            pos_offset = pos_offset.to(device=input_ids.device, dtype=torch.long)
            if cache is not None:
                cache.pos_offset = pos_offset
            positions = (
                torch.arange(past, past + t, device=input_ids.device)[None, :] - pos_offset[:, None]
            ).clamp_min(0)
        else:
            positions = torch.arange(past, past + t, device=input_ids.device).expand(b, t)
        x_emb = self.embed(input_ids)
        x = x_emb
        if patches is not None:
            x = self._write(x, self.patch_in, patches, patch_at, "patch")
        if sensors is not None:
            x = self._write(x, self.sensor_in, sensors, sensor_at, "sensor")
        cos, sin = self._rope_for(positions, hw, x.dtype)
        allowed = self._masks(input_ids, cache, pos_offset=pos_offset)
        layer_stats = []
        for block in self.blocks:
            x, stats = block(x, cos, sin, allowed, cache, k, positions=positions, collect_stats=collect_stats)
            if stats is not None:
                layer_stats.append(stats)
        if cache is not None:
            cache.length = past + t
            hidden = self._norm_cached(x)
        else:
            hidden = self.norm(x)
        use_liger = labels is not None and self.loss_backend == "liger" and self._liger_ce is not None
        in_pieces = labels is not None and not use_liger and loss_chunk > 0
        skip_head = use_liger or in_pieces or (not return_logits and labels is None)
        logits = None if skip_head else self.head(hidden)
        loss = aux = mtp_loss = None
        mtp_targets_count = 0
        if layer_stats:
            aux = c.balance_coeff * torch.stack([s["balance"] for s in layer_stats]).mean()
        if labels is not None:
            if t < 2:
                raise ValueError("at least two tokens are required for next-token loss")
            if labels.shape != input_ids.shape:
                raise ValueError("labels mismatch")
            main_targets = labels[:, 1:].reshape(-1)
            if use_liger:
                loss = self._run_liger_ce(
                    self.head.weight,
                    hidden[:, :-1].reshape(-1, hidden.size(-1)),
                    main_targets,
                )
            elif in_pieces:
                loss = LossInPieces.apply(hidden[:, :-1].reshape(-1, hidden.size(-1)), self.head.weight,
                                          main_targets, loss_chunk)
            elif bool((main_targets != -100).any()):
                loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                       main_targets, ignore_index=-100)
            else:
                loss = logits[:, :-1].float().sum() * 0.0

            # DeepSeek-V3 style sequential Multi-Token Prediction (strictly doc-boundary isolated)
            if mtp_active and len(self.mtp_heads) > 0 and t > 2:
                mtp_losses: list[torch.Tensor] = []
                mtp_counts: list[torch.Tensor] = []
                h_prev = hidden
                stride = int(c.mtp_ce_stride)
                mtp_need_global = c.is_global(0)
                for depth_idx, mtp in enumerate(self.mtp_heads, start=1):
                    if t <= depth_idx + 1:
                        break
                    # Pad right by depth_idx dummy doc_start_id tokens so MTP keeps exact contiguous
                    # length T (FlexAttention 128-tile aligned, zero odd-length recompile) while
                    # strictly isolating padded slots via doc_mask and not_doc_start.
                    ids_d = F.pad(input_ids[:, depth_idx:], (0, depth_idx), value=c.doc_start_id).contiguous()
                    e_next = F.pad(x_emb[:, depth_idx:], (0, 0, 0, depth_idx)).contiguous()
                    if c.doc_mask:
                        keep_h = (ids_d != c.doc_start_id).to(h_prev.dtype).unsqueeze(-1)
                    else:
                        keep_h = torch.ones((b, t, 1), dtype=h_prev.dtype, device=h_prev.device)
                        keep_h[:, t - depth_idx :] = 0.0
                    h_in = h_prev * keep_h
                    allowed_d = self._masks(ids_d, None, need_global=mtp_need_global)
                    pos_d = F.pad(positions[:, depth_idx:], (0, depth_idx), value=max(0, t - 1)).contiguous()
                    cos_d = F.pad(cos[:, :, depth_idx:], (0, 0, 0, depth_idx)).contiguous()
                    sin_d = F.pad(sin[:, :, depth_idx:], (0, 0, 0, depth_idx)).contiguous()
                    h_mtp = mtp(h_in, e_next, cos_d, sin_d, allowed_d, None, positions=pos_d)
                    h_prev = h_mtp

                    # Predict labels[:, depth_idx + 1:] from h_mtp[:, :t - depth_idx - 1];
                    # mask out doc starts & ignored intermediates
                    valid_len = t - depth_idx - 1
                    mtp_targets = labels[:, depth_idx + 1:].clone()
                    if c.doc_mask:
                        mtp_targets[ids_d[:, :valid_len] == c.doc_start_id] = -100
                    for inter in range(1, depth_idx + 1):
                        mtp_targets[labels[:, inter : inter + valid_len] == -100] = -100
                    h_valid = h_mtp[:, :valid_len]
                    if stride > 1 and valid_len >= stride:
                        h_valid = h_valid[:, ::stride]
                        mtp_targets = mtp_targets[:, ::stride]
                    h_pred = h_valid.contiguous().reshape(-1, h_mtp.size(-1))
                    t_pred = mtp_targets.contiguous().reshape(-1)
                    valid_cnt_t = (t_pred != -100).sum()
                    if use_liger:
                        l_d = self._run_liger_ce(self.head.weight, h_pred, t_pred)
                    elif bool((valid_cnt_t > 0).item()):
                        if in_pieces:
                            l_d = LossInPieces.apply(h_pred, self.head.weight, t_pred, loss_chunk)
                        else:
                            l_d = F.cross_entropy(
                                self.head(h_pred).float(), t_pred, ignore_index=-100
                            )
                    else:
                        l_d = h_mtp.sum() * 0.0
                    mtp_losses.append(l_d)
                    mtp_counts.append(valid_cnt_t)
                if mtp_losses:
                    cnt_stack = torch.stack(mtp_counts)
                    tot_cnt = cnt_stack.sum()
                    mtp_targets_count = int(tot_cnt.item())
                    if len(mtp_losses) == 1:
                        mtp_loss = mtp_losses[0]
                    elif mtp_targets_count > 0:
                        w_d = cnt_stack.to(mtp_losses[0].dtype) / tot_cnt.to(mtp_losses[0].dtype)
                        mtp_loss = (torch.stack(mtp_losses) * w_d).sum()
                    else:
                        mtp_loss = torch.stack(mtp_losses).sum() * 0.0

        return {
            "logits": logits,
            "hidden": hidden if (cache is not None or return_hidden) else None,
            "loss": loss,
            "mtp_loss": mtp_loss,
            "mtp_targets": mtp_targets_count,
            "aux_loss": aux,
            "experts": layer_stats,
        }

    @torch.compiler.disable
    @torch.no_grad()
    def generate_speculative(
        self,
        prompt_ids: torch.Tensor,
        *,
        max_new_tokens: int = 32,
        eos_ids: set[int] | None = None,
        k: int | None = None,
    ) -> dict:
        """Exact greedy decoding accelerated by native 1-step MTP self-speculation (batch_size=1).

        Drafts token `t+2` via `self.mtp_heads[0]` and verifies `[t+1, t+2]` in a single backbone
        forward pass. Guaranteed token-for-token identical to standard greedy decoding.
        """
        c = self.config
        if len(self.mtp_heads) == 0:
            raise ValueError("generate_speculative requires config.mtp_depth >= 1")
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or prompt_ids.shape[1] < 1:
            raise ValueError("prompt_ids must have shape [1, P] with P >= 1")
        eos = set(eos_ids) if eos_ids is not None else set()
        dev = prompt_ids.device
        was_training = self.training
        self.eval()
        try:
            main_cache = self.new_cache()
            mtp_cache = Cache(1)
            mtp0 = self.mtp_heads[0]

            out = self.forward(prompt_ids, cache=main_cache, k=k)
            h_prompt = out["hidden"]                                      # [1, P, D]
            tok_cur = int(torch.argmax(out["logits"][0, -1].float()).item())
            h_last = h_prompt[:, -1:]                                     # [1, 1, D]

            p_len = prompt_ids.shape[1]
            if p_len >= 2:
                ids_shift = prompt_ids[:, 1:]
                e_shift = self.embed(ids_shift)
                h_in = h_prompt[:, :-1] * (ids_shift != c.doc_start_id).to(h_prompt.dtype).unsqueeze(-1) if c.doc_mask else h_prompt[:, :-1]
                pos_shift = torch.arange(1, p_len, device=dev).unsqueeze(0)
                cos_s, sin_s = rope_tables(c, pos_shift, None, h_in.dtype)
                allowed_s = self._masks(ids_shift, mtp_cache)
                _ = mtp0(h_in, e_shift, cos_s, sin_s, allowed_s, mtp_cache, positions=pos_shift)
                mtp_cache.length = p_len - 1

            generated: list[int] = []
            accepted = 0
            rejected = 0
            backbone_steps = 1

            while len(generated) < max_new_tokens:
                generated.append(tok_cur)
                if tok_cur in eos or len(generated) >= max_new_tokens or main_cache.length >= c.max_seq_len:
                    break

                cur_t = torch.tensor([[tok_cur]], dtype=torch.long, device=dev)
                if main_cache.length + 2 <= c.max_seq_len:
                    # Draft next token via MTP[0]
                    pos_cur = torch.tensor([[main_cache.length]], dtype=torch.long, device=dev)
                    e_cur = self.embed(cur_t)
                    h_in_cur = h_last * (cur_t != c.doc_start_id).to(h_last.dtype).unsqueeze(-1) if c.doc_mask else h_last
                    cos_c, sin_c = rope_tables(c, pos_cur, None, h_in_cur.dtype)
                    allowed_c = self._masks(cur_t, mtp_cache)
                    h_mtp = mtp0(h_in_cur, e_cur, cos_c, sin_c, allowed_c, mtp_cache, positions=pos_cur)
                    mtp_cache.length += 1
                    tok_draft = int(torch.argmax(self.head(h_mtp)[0, -1].float()).item())

                    pair = torch.tensor([[tok_cur, tok_draft]], dtype=torch.long, device=dev)
                    out_p = self.forward(pair, cache=main_cache, k=k)
                    backbone_steps += 1
                    verify_tok = int(torch.argmax(out_p["logits"][0, 0].float()).item())
                    if verify_tok == tok_draft:
                        accepted += 1
                        generated.append(tok_draft)
                        if tok_draft in eos or len(generated) >= max_new_tokens:
                            break
                        next_tok = int(torch.argmax(out_p["logits"][0, 1].float()).item())
                        if main_cache.length >= c.max_seq_len:
                            # Context is full, but logits[0, 1] already predicted the exact next greedy token!
                            generated.append(next_tok)
                            break
                        # Sync mtp_cache for accepted tok_draft
                        dr_t = torch.tensor([[tok_draft]], dtype=torch.long, device=dev)
                        pos_dr = torch.tensor([[main_cache.length - 1]], dtype=torch.long, device=dev)
                        h_p0 = out_p["hidden"][:, 0:1]
                        h_in_dr = h_p0 * (dr_t != c.doc_start_id).to(h_p0.dtype).unsqueeze(-1) if c.doc_mask else h_p0
                        cos_d, sin_d = rope_tables(c, pos_dr, None, h_in_dr.dtype)
                        allowed_d = self._masks(dr_t, mtp_cache)
                        _ = mtp0(h_in_dr, self.embed(dr_t), cos_d, sin_d, allowed_d, mtp_cache, positions=pos_dr)
                        mtp_cache.length += 1
                        h_last = out_p["hidden"][:, 1:2]
                        tok_cur = next_tok
                    else:
                        rejected += 1
                        main_cache.truncate(main_cache.length - 1)
                        h_last = out_p["hidden"][:, 0:1]
                        tok_cur = verify_tok
                else:
                    # Only 1 context slot remaining -> single-token step
                    out_1 = self.forward(cur_t, cache=main_cache, k=k)
                    backbone_steps += 1
                    h_last = out_1["hidden"][:, -1:]
                    tok_cur = int(torch.argmax(out_1["logits"][0, -1].float()).item())

            return {
                "generated_ids": generated,
                "accepted": accepted,
                "rejected": rejected,
                "backbone_steps": backbone_steps,
                "tokens_per_backbone_step": round(len(generated) / max(backbone_steps, 1), 3),
            }
        finally:
            self.train(was_training)

    def _moe_blocks(self) -> list[Block]:
        return [b for b in self.blocks if isinstance(self._unwrap_submod(b.ffn), ExpertFFN)]

    def route_bias(self) -> torch.Tensor | None:
        """Every MoE layer's routing bias as one [moe_layers, experts] tensor; None for a dense model."""
        moe = self._moe_blocks()
        if not moe:
            return None
        return torch.stack([self._unwrap_submod(b.ffn).route_bias for b in moe])

    @torch.no_grad()
    def set_route_bias(self, bias: torch.Tensor) -> None:
        for block, row in zip(self._moe_blocks(), bias):
            self._unwrap_submod(block.ffn).route_bias.copy_(row)

    @torch.no_grad()
    def balance_step(self, counts: torch.Tensor, *, rate: float | None = None) -> None:
        """Move the routing bias one step. ``counts`` is [moe_layers, experts]: how many tokens each
        expert took in the step just finished, summed over every copy of the model. Does nothing
        when ``rate`` (defaults to ``config.balance_bias_rate``) is zero."""
        r = self.config.balance_bias_rate if rate is None else float(rate)
        moe = self._moe_blocks()
        if r <= 0 or not moe:
            return
        counts = counts.to(self._unwrap_submod(moe[0].ffn).route_bias)
        even = counts.mean(dim=1, keepdim=True)
        self.set_route_bias(self.route_bias() + r * torch.sign(even - counts))

    def new_cache(
        self,
        max_len: int | None = None,
        *,
        batch_size: int | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> Cache:
        c = self.config
        if max_len is not None and max_len > c.max_seq_len:
            max_len = c.max_seq_len
        return Cache(
            c.n_layers,
            max_len=max_len,
            batch_size=batch_size,
            n_kv_heads=c.n_kv_heads,
            head_dim=c.head_dim,
            dtype=dtype,
            device=device,
        )


def initialize(model: PrimeLM, seed: int) -> dict:
    """Gen 5's ``embed002_residual`` policy, extended: embeddings (and an untied output matrix)
    N(0, 0.02) from an isolated seed; attention output and every FFN or expert down projection
    scaled by 1/sqrt(2 * n_layers); router weights N(0, router_init_std), never zero."""
    c = model.config
    scale = 1 / math.sqrt(2 * c.n_layers)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 100000)
        nn.init.normal_(model.embed.weight, mean=0.0, std=0.02)
        if not c.tie_embeddings:
            nn.init.normal_(model.head.weight, mean=0.0, std=0.02)
        for block in model.blocks:
            if isinstance(block.ffn, ExpertFFN):
                nn.init.normal_(block.ffn.router.weight, mean=0.0, std=c.router_init_std)
    with torch.no_grad():
        for block in model.blocks:
            block.attn.proj.weight.mul_(scale)
            if isinstance(block.ffn, ExpertFFN):
                block.ffn.down.mul_(scale)
                if block.ffn.shared is not None:
                    block.ffn.shared.down.weight.mul_(scale)
            else:
                block.ffn.down.weight.mul_(scale)
        for mtp in model.mtp_heads:
            mtp.block.attn.proj.weight.mul_(scale)
            mtp.block.ffn.down.weight.mul_(scale)
    return {"policy": "embed002_residual", "architecture": ARCHITECTURE,
            "initialization_seed": seed + 100000, "residual_multiplier": scale}


def parameter_count(c: Config, k: int | None = None) -> dict:
    """Stored and active parameters, by formula.

    Stored is every unique parameter. Active is what one token passes through with ``k`` experts
    (default ``k_active``): attention, norms, the router, k experts per layer, the final norm and
    the output matrix. The input embedding is a table lookup and is counted in stored only."""
    hd, d = c.head_dim, c.d_model
    attn = d * c.n_heads * hd + 2 * d * c.n_kv_heads * hd + c.n_heads * hd * d
    if c.attn_gate == "head":
        attn += d * c.n_heads
    elif c.attn_gate == "elem":
        attn += d * c.n_heads * hd
    attn += 2 * hd if c.qk_norm else 0
    norms = 2 * d
    emb = c.vocab_size * d
    if c.is_moe:
        k = c.k_active if k is None else k
        expert = 3 * d * c.expert_size
        router = d * c.n_experts
        shared = c.n_shared_experts * expert
        moe_layers = c.n_layers - c.n_dense_layers
        dense_ffn = 3 * d * c.dense_ffn_width()
        body_stored = (
            c.n_dense_layers * (attn + norms + dense_ffn)
            + moe_layers * (attn + norms + router + c.n_experts * expert + shared)
        )
        body_active = (
            c.n_dense_layers * (attn + norms + dense_ffn)
            + moe_layers * (attn + norms + router + k * expert + shared)
        )
    else:
        layer = attn + norms + 3 * d * c.intermediate_size
        body_stored = body_active = c.n_layers * layer
    inputs = c.patch_dim * d + c.sensor_dim * d
    dense_ffn_w = 3 * d * c.dense_ffn_width()
    mtp_per_head = (2 * d * d + 3 * d + attn + norms + dense_ffn_w) if c.mtp_depth > 0 else 0
    mtp_total = c.mtp_depth * mtp_per_head
    stored = body_stored + mtp_total + d + emb * (1 if c.tie_embeddings else 2) + inputs
    active = body_active + mtp_total + d + emb
    return {"stored": stored, "active": active, "embedding": emb,
            "mtp_params": mtp_total,
            "training_state_bytes": 16 * stored, "checkpoint_bytes": 12 * stored}
