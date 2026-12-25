"""Ultra-fast Numba AVX2 Q8_0 CPU inference engine for native Origo (`PrimeLM`) checkpoints.

Quantizes 2D/3D linear and MoE weights in-memory on load to symmetric per-row INT8 (`Q8_0`:
int8 weights + float32 per-row scale -> ~1.3 GiB RAM for Origo v0.1, half of BF16, with near-zero
accuracy delta) and executes single-token autoregressive decode with fused parallel Numba kernels:
  - Fused QKV + attention gate single-launch Q8_0 matvec per layer
  - In-place float32 KV cache + QK-norm + cached RoPE / NoPE temperature scaling + GQA attention
  - Fused single-launch MoE `gate_up` + SwiGLU + `down` combining all `k` routed experts AND the
    shared expert (when same width) in 2 parallel loops per layer (eliminating per-expert barriers)
  - Single-launch Q8_0 LM head (skipped on non-final prefill tokens)

Optional dependency: requires `numba` and `numpy`. When unavailable, `serve_origo.py` uses the
standard PyTorch BF16/FP32 engine.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

try:
    import numba as nb

    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    nb = None
    HAS_NUMBA = False


def quantize_rowwise_q8(w: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization along the last dimension.

    Input shape: ``[..., out_dim, in_dim]`` -> returns ``(w_q int8, scale float32[..., out_dim])``.
    """
    wf = w.detach().to(device="cpu", dtype=torch.float32)
    max_abs = wf.abs().amax(dim=-1)
    scale = torch.where(max_abs > 0, max_abs / 127.0, torch.ones_like(max_abs))
    q = torch.round(wf / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return np.ascontiguousarray(q.numpy()), np.ascontiguousarray(scale.numpy())


if HAS_NUMBA:

    @nb.njit(parallel=True, fastmath=True, cache=True)
    def _q8_matvec(x: np.ndarray, w_q: np.ndarray, scale: np.ndarray) -> np.ndarray:
        n, k = w_q.shape
        out = np.empty(n, dtype=np.float32)
        for i in nb.prange(n):
            acc = np.float32(0.0)
            for j in range(k):
                acc += np.float32(w_q[i, j]) * x[j]
            out[i] = acc * scale[i]
        return out

    @nb.njit(parallel=True, fastmath=True, cache=True)
    def _q8_matvec_add(x: np.ndarray, w_q: np.ndarray, scale: np.ndarray, dst: np.ndarray) -> None:
        n, k = w_q.shape
        for i in nb.prange(n):
            acc = np.float32(0.0)
            for j in range(k):
                acc += np.float32(w_q[i, j]) * x[j]
            dst[i] += acc * scale[i]

    @nb.njit(fastmath=True, cache=True)
    def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
        d = x.shape[0]
        ss = np.float32(0.0)
        for i in range(d):
            v = x[i]
            ss += v * v
        inv = np.float32(1.0 / math.sqrt(float(ss) / d + eps))
        out = np.empty(d, dtype=np.float32)
        for i in range(d):
            out[i] = x[i] * inv * weight[i]
        return out

    @nb.njit(fastmath=True, cache=True)
    def _qk_norm_and_rope_update(
        qkvg: np.ndarray,
        q_norm_w: np.ndarray,
        k_norm_w: np.ndarray,
        use_qk_norm: bool,
        use_rope: bool,
        cos_row: np.ndarray,
        sin_row: np.ndarray,
        nope_scale: float,
        n_heads: int,
        n_kv_heads: int,
        hd: int,
        eps: float,
        cache_k_layer: np.ndarray,
        cache_v_layer: np.ndarray,
        pos: int,
    ) -> np.ndarray:
        """Normalize Q/K, apply RoPE or NoPE scaling, write K/V into cache[pos], return Q[H, hd]."""
        q_size = n_heads * hd
        kv_size = n_kv_heads * hd
        half = hd // 2
        q_out = np.empty((n_heads, hd), dtype=np.float32)

        for h in range(n_heads):
            base = h * hd
            if use_qk_norm:
                ss = np.float32(0.0)
                for i in range(hd):
                    v = qkvg[base + i]
                    ss += v * v
                inv = np.float32(1.0 / math.sqrt(float(ss) / hd + eps))
                for i in range(hd):
                    q_out[h, i] = qkvg[base + i] * inv * q_norm_w[i]
            else:
                for i in range(hd):
                    q_out[h, i] = qkvg[base + i]
            if use_rope:
                for i in range(half):
                    a = q_out[h, i]
                    b = q_out[h, i + half]
                    c0 = cos_row[i]
                    s0 = sin_row[i]
                    c1 = cos_row[i + half]
                    s1 = sin_row[i + half]
                    q_out[h, i] = a * c0 - b * s0
                    q_out[h, i + half] = b * c1 + a * s1
            elif nope_scale != 1.0:
                sc = np.float32(nope_scale)
                for i in range(hd):
                    q_out[h, i] *= sc

        k_base_all = q_size
        v_base_all = q_size + kv_size
        k_tmp = np.empty(hd, dtype=np.float32)
        for kh in range(n_kv_heads):
            kb = k_base_all + kh * hd
            vb = v_base_all + kh * hd
            if use_qk_norm:
                ss = np.float32(0.0)
                for i in range(hd):
                    v = qkvg[kb + i]
                    ss += v * v
                inv = np.float32(1.0 / math.sqrt(float(ss) / hd + eps))
                for i in range(hd):
                    k_tmp[i] = qkvg[kb + i] * inv * k_norm_w[i]
            else:
                for i in range(hd):
                    k_tmp[i] = qkvg[kb + i]
            if use_rope:
                for i in range(half):
                    a = k_tmp[i]
                    b = k_tmp[i + half]
                    cache_k_layer[kh, pos, i] = a * cos_row[i] - b * sin_row[i]
                    cache_k_layer[kh, pos, i + half] = b * cos_row[i + half] + a * sin_row[i + half]
            else:
                for i in range(hd):
                    cache_k_layer[kh, pos, i] = k_tmp[i]
            for i in range(hd):
                cache_v_layer[kh, pos, i] = qkvg[vb + i]

        return q_out

    @nb.njit(parallel=True, fastmath=True, cache=True)
    def _gqa_attention_and_gate(
        q: np.ndarray,
        cache_k_layer: np.ndarray,
        cache_v_layer: np.ndarray,
        qkvg: np.ndarray,
        gate_offset: int,
        gate_mode: int,  # 0=none, 1=head, 2=elem
        start_pos: int,
        end_pos: int,
        rep: int,
    ) -> np.ndarray:
        n_heads, hd = q.shape
        inv_sqrt_hd = np.float32(1.0 / math.sqrt(float(hd)))
        out = np.empty(n_heads * hd, dtype=np.float32)
        seq_len = end_pos - start_pos
        for h in nb.prange(n_heads):
            kh = h // rep
            scores = np.empty(seq_len, dtype=np.float32)
            max_s = np.float32(-1e30)
            for idx in range(seq_len):
                p = start_pos + idx
                dot = np.float32(0.0)
                for i in range(hd):
                    dot += q[h, i] * cache_k_layer[kh, p, i]
                s = dot * inv_sqrt_hd
                scores[idx] = s
                if s > max_s:
                    max_s = s
            sum_e = np.float32(0.0)
            for idx in range(seq_len):
                e = np.float32(math.exp(float(scores[idx] - max_s)))
                scores[idx] = e
                sum_e += e
            inv_sum = np.float32(1.0) / sum_e
            base = h * hd
            for i in range(hd):
                out[base + i] = np.float32(0.0)
            for idx in range(seq_len):
                w = scores[idx] * inv_sum
                p = start_pos + idx
                for i in range(hd):
                    out[base + i] += w * cache_v_layer[kh, p, i]
            if gate_mode == 1:
                g = np.float32(1.0 / (1.0 + math.exp(-float(qkvg[gate_offset + h]))))
                for i in range(hd):
                    out[base + i] *= g
            elif gate_mode == 2:
                gb = gate_offset + base
                for i in range(hd):
                    g = np.float32(1.0 / (1.0 + math.exp(-float(qkvg[gb + i]))))
                    out[base + i] *= g
        return out

    @nb.njit(parallel=True, fastmath=True, cache=True)
    def _q8_dense_swiglu(
        x: np.ndarray, gu_q: np.ndarray, gu_s: np.ndarray, width: int
    ) -> np.ndarray:
        d = x.shape[0]
        h = np.empty(width, dtype=np.float32)
        for i in nb.prange(width):
            ag = np.float32(0.0)
            au = np.float32(0.0)
            for j in range(d):
                xj = x[j]
                ag += np.float32(gu_q[i, j]) * xj
                au += np.float32(gu_q[width + i, j]) * xj
            g = ag * gu_s[i]
            u = au * gu_s[width + i]
            h[i] = (g / (np.float32(1.0) + np.float32(math.exp(-float(g))))) * u
        return h

    @nb.njit(fastmath=True, cache=True)
    def _route_topk(
        x: np.ndarray,
        router_w: np.ndarray,
        route_bias: np.ndarray,
        k: int,
        use_sigmoid: bool,
        use_bias: bool,
        append_shared_idx: int,  # >= 0 to append shared expert with weight 1.0
    ) -> tuple[np.ndarray, np.ndarray]:
        e_total, d = router_w.shape
        scores = np.empty(e_total, dtype=np.float32)
        for e in range(e_total):
            acc = np.float32(0.0)
            for j in range(d):
                acc += router_w[e, j] * x[j]
            scores[e] = acc

        probs = np.empty(e_total, dtype=np.float32)
        if use_sigmoid:
            for e in range(e_total):
                probs[e] = np.float32(1.0 / (1.0 + math.exp(-float(scores[e]))))
        else:
            mx = scores[0]
            for e in range(1, e_total):
                if scores[e] > mx:
                    mx = scores[e]
            sm = np.float32(0.0)
            for e in range(e_total):
                v = np.float32(math.exp(float(scores[e] - mx)))
                probs[e] = v
                sm += v
            inv_sm = np.float32(1.0) / sm
            for e in range(e_total):
                probs[e] *= inv_sm

        pick = np.empty(e_total, dtype=np.float32)
        if use_bias:
            for e in range(e_total):
                pick[e] = probs[e] + route_bias[e]
        else:
            for e in range(e_total):
                pick[e] = probs[e]

        n_out = k + (1 if append_shared_idx >= 0 else 0)
        idx = np.empty(n_out, dtype=np.int64)
        wts = np.empty(n_out, dtype=np.float32)
        used = np.zeros(e_total, dtype=np.uint8)
        wsum = np.float32(0.0)
        for slot in range(k):
            best_e = -1
            best_v = np.float32(-1e30)
            for e in range(e_total):
                if used[e] == 0 and pick[e] > best_v:
                    best_v = pick[e]
                    best_e = e
            used[best_e] = 1
            idx[slot] = best_e
            p = probs[best_e]
            wts[slot] = p
            wsum += p
        inv_w = np.float32(1.0) / (wsum if wsum > np.float32(1e-9) else np.float32(1e-9))
        for slot in range(k):
            wts[slot] *= inv_w
        if append_shared_idx >= 0:
            idx[k] = append_shared_idx
            wts[k] = np.float32(1.0)
        return idx, wts

    @nb.njit(parallel=True, fastmath=True, cache=True)
    def _q8_moe_gate_up_swiglu(
        x: np.ndarray,
        gu_q: np.ndarray,
        gu_s: np.ndarray,
        idx: np.ndarray,
    ) -> np.ndarray:
        """Compute SwiGLU hidden [K, F] for K selected experts (+ optional shared) in ONE parallel launch."""
        k_n = idx.shape[0]
        f = gu_q.shape[1] // 2
        d = gu_q.shape[2]
        h = np.empty((k_n, f), dtype=np.float32)
        for flat_i in nb.prange(k_n * f):
            slot = flat_i // f
            row = flat_i % f
            e = idx[slot]
            ag = np.float32(0.0)
            au = np.float32(0.0)
            for j in range(d):
                xj = x[j]
                ag += np.float32(gu_q[e, row, j]) * xj
                au += np.float32(gu_q[e, f + row, j]) * xj
            g = ag * gu_s[e, row]
            u = au * gu_s[e, f + row]
            h[slot, row] = (g / (np.float32(1.0) + np.float32(math.exp(-float(g))))) * u
        return h

    @nb.njit(parallel=True, fastmath=True, cache=True)
    def _q8_moe_down_add(
        h: np.ndarray,
        dn_q: np.ndarray,
        dn_s: np.ndarray,
        idx: np.ndarray,
        wts: np.ndarray,
        dst: np.ndarray,
    ) -> None:
        """Compute weighted sum over K selected experts' down projections and accumulate into dst[D]."""
        k_n = idx.shape[0]
        d = dn_q.shape[1]
        f = dn_q.shape[2]
        for row in nb.prange(d):
            total = np.float32(0.0)
            for slot in range(k_n):
                e = idx[slot]
                acc = np.float32(0.0)
                for j in range(f):
                    acc += np.float32(dn_q[e, row, j]) * h[slot, j]
                total += (acc * dn_s[e, row]) * wts[slot]
            dst[row] += total


@dataclass
class _LayerQ8:
    pre_attn_w: np.ndarray
    qkvg_q: np.ndarray
    qkvg_s: np.ndarray
    gate_offset: int
    gate_mode: int
    q_norm_w: np.ndarray
    k_norm_w: np.ndarray
    use_qk_norm: bool
    use_rope: bool
    local: bool
    proj_q: np.ndarray
    proj_s: np.ndarray
    pre_ffn_w: np.ndarray
    is_moe: bool
    # Dense FFN fields (when not is_moe)
    dense_gu_q: np.ndarray | None = None
    dense_gu_s: np.ndarray | None = None
    dense_dn_q: np.ndarray | None = None
    dense_dn_s: np.ndarray | None = None
    dense_w: int = 0
    # MoE FFN fields (when is_moe)
    router_w: np.ndarray | None = None
    route_bias: np.ndarray | None = None
    moe_gu_q: np.ndarray | None = None
    moe_gu_s: np.ndarray | None = None
    moe_dn_q: np.ndarray | None = None
    moe_dn_s: np.ndarray | None = None
    shared_appended_idx: int = -1
    # Separate shared expert if n_shared_experts > 1 (width != expert_size)
    sep_shared_gu_q: np.ndarray | None = None
    sep_shared_gu_s: np.ndarray | None = None
    sep_shared_dn_q: np.ndarray | None = None
    sep_shared_dn_s: np.ndarray | None = None
    sep_shared_w: int = 0


class OrigoCPUQ8Runtime:
    """Fused Numba AVX2 Q8_0 CPU runtime for `PrimeLM` single-stream serving."""

    def __init__(self, model: Any, max_seq_len: int, num_threads: int = 0) -> None:
        if not HAS_NUMBA:
            raise RuntimeError("Numba is required for dtype='q8'. Install with `pip install numba`.")
        t0 = time.monotonic()
        eff_threads = int(num_threads) if num_threads > 0 else min(8, os.cpu_count() or 4)
        nb.set_num_threads(eff_threads)
        self.num_threads = eff_threads

        c = model.config
        self.c = c
        self.max_seq_len = int(min(c.max_seq_len, max_seq_len))
        self.d_model = int(c.d_model)
        self.n_layers = int(c.n_layers)
        self.n_heads = int(c.n_heads)
        self.n_kv_heads = int(c.n_kv_heads)
        self.hd = int(c.head_dim)
        self.rep = self.n_heads // self.n_kv_heads
        self.eps = float(c.norm_eps)
        self.sliding_window = int(c.sliding_window)
        self.k_active = int(c.k_active)
        self.use_sigmoid = c.router_activation == "sigmoid"
        self.use_bias = float(c.balance_bias_rate) > 0.0
        self.nope_temp_beta = float(c.nope_temp_beta)
        self.nope_temp_scale = float(c.nope_temp_scale)

        from primelm.model import PrimeLM, rope_tables

        # Embedding kept in float32 (only 1 row read per token)
        self.embed = np.ascontiguousarray(
            PrimeLM._unwrap_submod(model.embed).weight.detach().to("cpu", dtype=torch.float32).numpy()
        )
        self.norm_w = np.ascontiguousarray(
            PrimeLM._unwrap_submod(model.norm).weight.detach().to("cpu", dtype=torch.float32).numpy()
        )
        self.head_q, self.head_s = quantize_rowwise_q8(PrimeLM._unwrap_submod(model.head).weight)

        # Precompute RoPE cos/sin [max_seq_len, hd] in float32
        pos_all = torch.arange(self.max_seq_len, dtype=torch.long)[None, :]
        cos_t, sin_t = rope_tables(c, pos_all, None, torch.float32)
        self.cos = np.ascontiguousarray(cos_t[0, 0].numpy())
        self.sin = np.ascontiguousarray(sin_t[0, 0].numpy())

        self.layers: list[_LayerQ8] = []
        dummy_norm = np.ones(self.hd, dtype=np.float32)
        for li, blk in enumerate(model.blocks):
            attn = PrimeLM._unwrap_submod(blk.attn)
            pre_attn_w = np.ascontiguousarray(
                PrimeLM._unwrap_submod(blk.pre_attn).weight.detach().to("cpu", dtype=torch.float32).numpy()
            )
            pre_ffn_w = np.ascontiguousarray(
                PrimeLM._unwrap_submod(blk.pre_ffn).weight.detach().to("cpu", dtype=torch.float32).numpy()
            )
            # Fuse Q, K, V, and optional attention gate into ONE matrix
            q_w = attn.q.weight
            k_w = attn.k.weight
            v_w = attn.v.weight
            parts = [q_w, k_w, v_w]
            gate_offset = q_w.shape[0] + k_w.shape[0] + v_w.shape[0]
            if attn.gate is not None:
                parts.append(attn.gate.weight)
                gate_mode = 1 if c.attn_gate == "head" else 2
            else:
                gate_mode = 0
            qkvg_q, qkvg_s = quantize_rowwise_q8(torch.cat(parts, dim=0))
            proj_q, proj_s = quantize_rowwise_q8(attn.proj.weight)
            if c.qk_norm:
                qn_w = np.ascontiguousarray(attn.q_norm.weight.detach().to("cpu", dtype=torch.float32).numpy())
                kn_w = np.ascontiguousarray(attn.k_norm.weight.detach().to("cpu", dtype=torch.float32).numpy())
            else:
                qn_w = dummy_norm
                kn_w = dummy_norm

            ffn = PrimeLM._unwrap_submod(blk.ffn)
            if hasattr(ffn, "router"):
                router_w = np.ascontiguousarray(ffn.router.weight.detach().to("cpu", dtype=torch.float32).numpy())
                route_bias = np.ascontiguousarray(ffn.route_bias.detach().to("cpu", dtype=torch.float32).numpy())
                gu_t = ffn.gate_up
                dn_t = ffn.down
                shared_idx = -1
                sep_gu_q = sep_gu_s = sep_dn_q = sep_dn_s = None
                sep_w = 0
                if ffn.shared is not None:
                    sh = PrimeLM._unwrap_submod(ffn.shared)
                    sh_gu = torch.cat((sh.gate.weight, sh.up.weight), dim=0)
                    sh_dn = sh.down.weight
                    if sh_gu.shape == gu_t.shape[1:] and sh_dn.shape == dn_t.shape[1:]:
                        # Append shared expert as slot E so routed + shared execute in ONE fused launch!
                        shared_idx = int(gu_t.shape[0])
                        gu_t = torch.cat((gu_t, sh_gu.unsqueeze(0)), dim=0)
                        dn_t = torch.cat((dn_t, sh_dn.unsqueeze(0)), dim=0)
                    else:
                        sep_gu_q, sep_gu_s = quantize_rowwise_q8(sh_gu)
                        sep_dn_q, sep_dn_s = quantize_rowwise_q8(sh_dn)
                        sep_w = int(sh.gate.weight.shape[0])
                moe_gu_q, moe_gu_s = quantize_rowwise_q8(gu_t)
                moe_dn_q, moe_dn_s = quantize_rowwise_q8(dn_t)
                self.layers.append(
                    _LayerQ8(
                        pre_attn_w=pre_attn_w,
                        qkvg_q=qkvg_q,
                        qkvg_s=qkvg_s,
                        gate_offset=gate_offset,
                        gate_mode=gate_mode,
                        q_norm_w=qn_w,
                        k_norm_w=kn_w,
                        use_qk_norm=bool(c.qk_norm),
                        use_rope=bool(attn.use_rope),
                        local=bool(attn.local),
                        proj_q=proj_q,
                        proj_s=proj_s,
                        pre_ffn_w=pre_ffn_w,
                        is_moe=True,
                        router_w=router_w,
                        route_bias=route_bias,
                        moe_gu_q=moe_gu_q,
                        moe_gu_s=moe_gu_s,
                        moe_dn_q=moe_dn_q,
                        moe_dn_s=moe_dn_s,
                        shared_appended_idx=shared_idx,
                        sep_shared_gu_q=sep_gu_q,
                        sep_shared_gu_s=sep_gu_s,
                        sep_shared_dn_q=sep_dn_q,
                        sep_shared_dn_s=sep_dn_s,
                        sep_shared_w=sep_w,
                    )
                )
            else:
                gu_t = torch.cat((ffn.gate.weight, ffn.up.weight), dim=0)
                dense_gu_q, dense_gu_s = quantize_rowwise_q8(gu_t)
                dense_dn_q, dense_dn_s = quantize_rowwise_q8(ffn.down.weight)
                self.layers.append(
                    _LayerQ8(
                        pre_attn_w=pre_attn_w,
                        qkvg_q=qkvg_q,
                        qkvg_s=qkvg_s,
                        gate_offset=gate_offset,
                        gate_mode=gate_mode,
                        q_norm_w=qn_w,
                        k_norm_w=kn_w,
                        use_qk_norm=bool(c.qk_norm),
                        use_rope=bool(attn.use_rope),
                        local=bool(attn.local),
                        proj_q=proj_q,
                        proj_s=proj_s,
                        pre_ffn_w=pre_ffn_w,
                        is_moe=False,
                        dense_gu_q=dense_gu_q,
                        dense_gu_s=dense_gu_s,
                        dense_dn_q=dense_dn_q,
                        dense_dn_s=dense_dn_s,
                        dense_w=int(ffn.gate.weight.shape[0]),
                    )
                )

        # Pre-allocate KV cache [L, H_kv, max_seq_len, hd] in float32
        self.cache_k = np.empty((self.n_layers, self.n_kv_heads, self.max_seq_len, self.hd), dtype=np.float32)
        self.cache_v = np.empty((self.n_layers, self.n_kv_heads, self.max_seq_len, self.hd), dtype=np.float32)
        self.length = 0

        # Warm up Numba JIT kernels once so the very first user token is already full speed
        _ = self.step(0, compute_logits=True)
        self.length = 0
        self.quantize_seconds = round(time.monotonic() - t0, 2)

    def truncate(self, new_length: int) -> None:
        if new_length < 0 or new_length > self.length:
            raise ValueError(f"invalid truncate length {new_length} for length {self.length}")
        self.length = new_length

    def step(self, token_id: int, *, compute_logits: bool = True) -> np.ndarray | None:
        pos = self.length
        if pos >= self.max_seq_len:
            raise ValueError(f"sequence length {pos + 1} exceeds max_seq_len={self.max_seq_len}")
        x = self.embed[token_id].copy()
        cos_row = self.cos[pos]
        sin_row = self.sin[pos]
        nope_scale = (
            1.0 + self.nope_temp_beta * math.log(1.0 + math.floor((pos + 1.0) / self.nope_temp_scale))
            if self.nope_temp_beta > 0.0
            else 1.0
        )
        end_pos = pos + 1
        local_start = max(0, end_pos - self.sliding_window) if self.sliding_window > 0 else 0

        for li, ly in enumerate(self.layers):
            xn = _rms_norm(x, ly.pre_attn_w, self.eps)
            qkvg = _q8_matvec(xn, ly.qkvg_q, ly.qkvg_s)
            q = _qk_norm_and_rope_update(
                qkvg,
                ly.q_norm_w,
                ly.k_norm_w,
                ly.use_qk_norm,
                ly.use_rope,
                cos_row,
                sin_row,
                nope_scale,
                self.n_heads,
                self.n_kv_heads,
                self.hd,
                self.eps,
                self.cache_k[li],
                self.cache_v[li],
                pos,
            )
            start_pos = local_start if ly.local else 0
            attn_out = _gqa_attention_and_gate(
                q,
                self.cache_k[li],
                self.cache_v[li],
                qkvg,
                ly.gate_offset,
                ly.gate_mode,
                start_pos,
                end_pos,
                self.rep,
            )
            _q8_matvec_add(attn_out, ly.proj_q, ly.proj_s, x)

            zn = _rms_norm(x, ly.pre_ffn_w, self.eps)
            if ly.is_moe:
                idx, wts = _route_topk(
                    zn,
                    ly.router_w,
                    ly.route_bias,
                    self.k_active,
                    self.use_sigmoid,
                    self.use_bias,
                    ly.shared_appended_idx,
                )
                h_k = _q8_moe_gate_up_swiglu(zn, ly.moe_gu_q, ly.moe_gu_s, idx)
                _q8_moe_down_add(h_k, ly.moe_dn_q, ly.moe_dn_s, idx, wts, x)
                if ly.sep_shared_gu_q is not None:
                    h_s = _q8_dense_swiglu(zn, ly.sep_shared_gu_q, ly.sep_shared_gu_s, ly.sep_shared_w)
                    _q8_matvec_add(h_s, ly.sep_shared_dn_q, ly.sep_shared_dn_s, x)
            else:
                h_d = _q8_dense_swiglu(zn, ly.dense_gu_q, ly.dense_gu_s, ly.dense_w)
                _q8_matvec_add(h_d, ly.dense_dn_q, ly.dense_dn_s, x)

        self.length = end_pos
        if not compute_logits:
            return None
        h_final = _rms_norm(x, self.norm_w, self.eps)
        return _q8_matvec(h_final, self.head_q, self.head_s)

    def prefill(self, token_ids: list[int]) -> np.ndarray:
        n = len(token_ids)
        for i in range(n - 1):
            self.step(int(token_ids[i]), compute_logits=False)
        logits = self.step(int(token_ids[-1]), compute_logits=True)
        assert logits is not None
        return logits
