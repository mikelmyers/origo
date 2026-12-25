"""Single-launch persistent Triton Grouped GEMM for MoE (SM80 A100, SM89 L4, SM90 H100).

Why this exists (measured on NVIDIA L4, torch 2.14.1+cu130, 2026-12-17):
  PyTorch's ``torch._grouped_mm`` falls back to launching 47 separate tiny ``aten::mm`` calls per
  projection on Ada (L4) and Ampere (A100) -- 6,345 tiny GEMM launches per 16-layer step eating
  38.2% of GPU time and 105 ms of CPU launch overhead.

This module replaces all E per-expert matmuls with ONE zero-sync Triton kernel launch:
  - Forward / dX: persistent grid iterating over all E experts' variable-length slices in ``offs``,
    zero CPU-GPU sync, zero padding waste.
  - dW: static 2D grid ``(E, n_tiles * k_tiles)`` accumulating ``dY_e^T @ X_e`` in float32; idle
    experts (``start == end``) write exact zeros with no NaN.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # CPU-only machines (e.g. local Windows unit tests)
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _grouped_gemm_kernel(
        A_ptr, B_ptr, C_ptr, offs_ptr,
        E, N: tl.constexpr, K: tl.constexpr,
        stride_am, stride_ak,
        stride_be, stride_bn, stride_bk,
        stride_cm, stride_cn,
        NUM_SMS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        """Compute C[start_e:end_e, :] = A[start_e:end_e, :] @ B[e, :, :]^T for all e in 0..E-1."""
        pid = tl.program_id(0)
        num_n_tiles = tl.cdiv(N, BLOCK_N)
        tile_offset = 0

        for e in range(0, E):
            end_m = tl.load(offs_ptr + e)
            start_m = tl.load(offs_ptr + e - 1, mask=e > 0, other=0)
            m_len = end_m - start_m
            if m_len > 0:
                num_m_tiles = tl.cdiv(m_len, BLOCK_M)
                n_tiles_e = num_m_tiles * num_n_tiles
                local_tile = (pid - (tile_offset % NUM_SMS) + NUM_SMS) % NUM_SMS
                while local_tile < n_tiles_e:
                    tm = local_tile // num_n_tiles
                    tn = local_tile % num_n_tiles
                    offs_m = start_m + tm * BLOCK_M + tl.arange(0, BLOCK_M)
                    offs_n = tn * BLOCK_N + tl.arange(0, BLOCK_N)
                    mask_m = offs_m < end_m
                    mask_n = offs_n < N

                    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                    b_base = B_ptr + e * stride_be
                    for k0 in range(0, K, BLOCK_K):
                        offs_k = k0 + tl.arange(0, BLOCK_K)
                        mask_k = offs_k < K
                        a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
                        b_ptrs = b_base + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk
                        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                        b = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
                        acc = tl.dot(a, b, acc)

                    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
                    tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])
                    local_tile += NUM_SMS
                tile_offset += n_tiles_e


    @triton.jit
    def _grouped_gemm_dw_kernel(
        dY_ptr, X_ptr, dW_ptr, offs_ptr,
        N: tl.constexpr, K: tl.constexpr,
        stride_ym, stride_yn,
        stride_xm, stride_xk,
        stride_we, stride_wn, stride_wk,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        """Compute dW[e, n, k] = sum_{m in start_e..end_e} dY[m, n] * X[m, k] in float32.

        Loads both dY [BLOCK_M, BLOCK_N] and X [BLOCK_M, BLOCK_K] with fully coalesced inner
        strides and transposes dY in registers via tl.trans(dy) before tl.dot.
        """
        e = tl.program_id(0)
        tile_id = tl.program_id(1)
        num_k_tiles = tl.cdiv(K, BLOCK_K)
        tn = tile_id // num_k_tiles
        tk = tile_id % num_k_tiles

        offs_n = tn * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tk * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_n = offs_n < N
        mask_k = offs_k < K

        end_m = tl.load(offs_ptr + e)
        start_m = tl.load(offs_ptr + e - 1, mask=e > 0, other=0)
        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)

        m0 = start_m
        while m0 < end_m:
            offs_m = m0 + tl.arange(0, BLOCK_M)
            mask_m = offs_m < end_m
            dy_ptrs = dY_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
            x_ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
            dy = tl.load(dy_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0)
            x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            acc = tl.dot(tl.trans(dy), x, acc)
            m0 += BLOCK_M

        dw_ptrs = dW_ptr + e * stride_we + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
        tl.store(dw_ptrs, acc.to(dW_ptr.dtype.element_ty), mask=mask_n[:, None] & mask_k[None, :])


def _launch_grouped_gemm(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, *, transpose_b: bool = True) -> torch.Tensor:
    """Single-launch persistent Triton grouped GEMM.

    a: [M, K] contiguous
    b: [E, N, K] if transpose_b else [E, K, N]
    offs: [E] int32 cumulative end offsets
    """
    a = a.contiguous()
    if transpose_b:
        e, n, k = b.shape
        stride_be, stride_bn, stride_bk = b.stride(0), b.stride(1), b.stride(2)
    else:
        e, k, n = b.shape
        stride_be, stride_bn, stride_bk = b.stride(0), b.stride(2), b.stride(1)

    out = torch.empty((a.shape[0], n), device=a.device, dtype=a.dtype)
    num_sms = torch.cuda.get_device_properties(a.device).multi_processor_count
    # Use 2x SMs for good occupancy across variable expert sizes without launch bloat
    num_progs = min(256, max(64, num_sms * 2))
    BLOCK_M, BLOCK_N, BLOCK_K = 64, 128, 64
    _grouped_gemm_kernel[(num_progs,)](
        a, b, out, offs,
        e, N=n, K=k,
        stride_am=a.stride(0), stride_ak=a.stride(1),
        stride_be=stride_be, stride_bn=stride_bn, stride_bk=stride_bk,
        stride_cm=out.stride(0), stride_cn=out.stride(1),
        NUM_SMS=num_progs,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        num_warps=4, num_stages=3,
    )
    return out


def _launch_grouped_dw(dy: torch.Tensor, x: torch.Tensor, offs: torch.Tensor, e: int, out_dtype: torch.dtype) -> torch.Tensor:
    """Static-grid Triton dW[e] = dY_e^T @ X_e -> [E, N, K] with coalesced 128x128 tiles."""
    dy = dy.contiguous()
    x = x.contiguous()
    n = dy.shape[1]
    k = x.shape[1]
    dw = torch.empty((e, n, k), device=x.device, dtype=out_dtype)
    BLOCK_M, BLOCK_N, BLOCK_K = 64, 128, 128
    grid = (e, triton.cdiv(n, BLOCK_N) * triton.cdiv(k, BLOCK_K))
    _grouped_gemm_dw_kernel[grid](
        dy, x, dw, offs,
        N=n, K=k,
        stride_ym=dy.stride(0), stride_yn=dy.stride(1),
        stride_xm=x.stride(0), stride_xk=x.stride(1),
        stride_we=dw.stride(0), stride_wn=dw.stride(1), stride_wk=dw.stride(2),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        num_warps=8, num_stages=3,
    )
    return dw


class _TritonGroupedLinear(torch.autograd.Function):
    """Differentiable y[e] = x[e] @ w[e]^T for stacked weights w: [E, out_dim, in_dim]."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        kind = x.device.type
        dt = torch.get_autocast_dtype(kind) if torch.is_autocast_enabled(kind) else x.dtype
        x_cast = x if x.dtype == dt else x.to(dt)
        w_cast = w if w.dtype == dt else w.to(dt)
        y = _launch_grouped_gemm(x_cast, w_cast, offs, transpose_b=True)
        ctx.save_for_backward(x_cast, w_cast, offs)
        ctx.w_dtype = w.dtype
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, w_cast, offs = ctx.saved_tensors
        dy = dy.to(x.dtype)
        # dX[e] = dY[e] @ W[e]  (W[e] is [N, K], so transpose_b=False treats it as [K_in=N, N_out=K])
        dx = _launch_grouped_gemm(dy, w_cast, offs, transpose_b=False)
        dw = _launch_grouped_dw(dy, x, offs, w_cast.shape[0], ctx.w_dtype)
        return dx, dw, None


@torch.compiler.disable
def triton_grouped_linear(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Single-launch differentiable Triton grouped linear: y[start_e:end_e] = x[start_e:end_e] @ w[e]^T."""
    if not HAS_TRITON or not x.is_cuda:
        raise RuntimeError("triton_grouped_linear requires CUDA and triton")
    return _TritonGroupedLinear.apply(x, w, offs)
