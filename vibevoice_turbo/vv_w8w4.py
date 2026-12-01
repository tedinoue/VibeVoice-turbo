# SPDX-License-Identifier: MIT
"""Drop-in CUDA-graph-safe W8A16 (FP8 e4m3) and W4A16 (INT4 group-128) split-K Triton
linear kernels tuned for NVIDIA GB10 (DGX Spark, sm_121, 48 SMs, 273 GB/s LPDDR5X).

Designed specifically for VibeVoice-7B merged-CFG decode and 7-step diffusion head
where M = 2 * batch spans M = 1..16 (and prefill M > 16).

Key properties:
- Keeps near-peak DRAM weight bandwidth across ALL M in 1..16 (single BLOCK_M=16
  Tensor Core tile streams weights once for all M rows; never falls back to
  dequantize-then-matmul like Inductor at M >= 2).
- Deterministic two-stage split-K into a shared static FP32 workspace (no atomicAdd
  non-determinism, no zeroing pass, zero allocations during forward when `out` is
  supplied, zero host syncs -> 100% CUDA-graph safe).
- W8A16 supports per-output-channel scaling (default, zero inner-loop scale overhead)
  and optional per-group-128 scaling (factored outside tl.dot).
- W4A16 uses symmetric INT4 group-128 (4.125 bpw, packed 2 nibbles/uint8 along K)
  with group scales factored outside tl.dot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

FP8_MAX = 448.0


# ---------------------------------------------------------------------------
# Fixed config table for NVIDIA GB10 (sm_121, 48 SMs)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class KernelConfig:
    block_n: int
    block_k: int
    split_k: int
    num_warps: int
    num_stages: int


def m_bucket(m: int) -> int:
    """Map runtime M to a fixed bucket (1, 2, 4, 8, 16) for static CUDA-graph dispatch."""
    if m <= 1:
        return 1
    if m <= 2:
        return 2
    if m <= 4:
        return 4
    if m <= 8:
        return 8
    return 16


# (N, K) -> KernelConfig for M in 1..16 on GB10 (48 SMs).
# K values in VibeVoice-7B:
#   3584  = 28 * 128  (divides cleanly by 1, 2, 4, 7, 14, 28)
#   10752 = 84 * 128  (divides cleanly by 1, 2, 3, 4, 6, 7, 12)
#   18944 = 148 * 128 (divides cleanly by 1, 2, 4, 37)
# Run `python3 bench_vv_w8w4.py --tune` on Spark to refine these on live hardware.
_BASE_W8A16_SHAPES: dict[tuple[int, int], KernelConfig] = {
    # LLM attention
    (512, 3584):   KernelConfig(block_n=32,  block_k=128, split_k=4, num_warps=4, num_stages=3),  # k, v (16*4=64 CTAs)
    (3584, 3584):  KernelConfig(block_n=64,  block_k=128, split_k=2, num_warps=4, num_stages=3),  # q, o (56*2=112 CTAs)
    (4608, 3584):  KernelConfig(block_n=64,  block_k=128, split_k=2, num_warps=4, num_stages=3),  # fused qkv (72*2=144 = 3 waves)
    # LLM MLP
    (18944, 3584): KernelConfig(block_n=64,  block_k=128, split_k=1, num_warps=4, num_stages=3),  # gate, up (296 CTAs)
    (37888, 3584): KernelConfig(block_n=128, block_k=128, split_k=1, num_warps=4, num_stages=3),  # fused gate_up (296 CTAs)
    (3584, 18944): KernelConfig(block_n=64,  block_k=128, split_k=4, num_warps=4, num_stages=3),  # down (56*4=224 CTAs)
    # Diffusion prediction head (4 layers x 7 steps)
    (10752, 3584): KernelConfig(block_n=64,  block_k=128, split_k=2, num_warps=4, num_stages=3),  # adaLN, gate, up (168*2=336 = 7 waves)
    (3584, 10752): KernelConfig(block_n=64,  block_k=128, split_k=4, num_warps=4, num_stages=3),  # down (56*4=224 CTAs)
}

_BASE_W4A16_SHAPES: dict[tuple[int, int], KernelConfig] = {
    (512, 3584):   KernelConfig(block_n=32,  block_k=128, split_k=4, num_warps=4, num_stages=3),
    (3584, 3584):  KernelConfig(block_n=64,  block_k=128, split_k=2, num_warps=4, num_stages=3),
    (4608, 3584):  KernelConfig(block_n=64,  block_k=128, split_k=2, num_warps=4, num_stages=3),
    (18944, 3584): KernelConfig(block_n=64,  block_k=128, split_k=1, num_warps=4, num_stages=3),
    (37888, 3584): KernelConfig(block_n=128, block_k=128, split_k=1, num_warps=4, num_stages=3),
    (3584, 18944): KernelConfig(block_n=64,  block_k=128, split_k=4, num_warps=4, num_stages=3),
    (10752, 3584): KernelConfig(block_n=64,  block_k=128, split_k=2, num_warps=4, num_stages=3),
    (3584, 10752): KernelConfig(block_n=64,  block_k=128, split_k=4, num_warps=4, num_stages=3),
}

# Explicit (M_bucket, N, K) lookup tables so per-M autotune overrides drop straight in.
SM121_W8A16_CONFIGS: dict[tuple[int, int, int], KernelConfig] = {
    (mb, n, k): cfg for mb in (1, 2, 4, 8, 16) for (n, k), cfg in _BASE_W8A16_SHAPES.items()
}
SM121_W4A16_CONFIGS: dict[tuple[int, int, int], KernelConfig] = {
    (mb, n, k): cfg for mb in (1, 2, 4, 8, 16) for (n, k), cfg in _BASE_W4A16_SHAPES.items()
}


def pick_config(m: int, n: int, k: int, *, kind: str = "w8a16") -> KernelConfig:
    table = SM121_W8A16_CONFIGS if kind == "w8a16" else SM121_W4A16_CONFIGS
    cfg = table.get((m_bucket(m), n, k))
    if cfg is not None:
        return cfg
    # Heuristic fallback for arbitrary shapes targeting >= 96 CTAs on 48 SMs
    block_k = 128
    block_n = 32 if n <= 1024 else (128 if n >= 32768 else 64)
    n_blocks = triton.cdiv(n, block_n)
    k_chunks = max(1, triton.cdiv(k, block_k))
    split_k = 1
    if n_blocks < 144 and k_chunks >= 4:
        for s in (4, 2):
            if k_chunks >= s * 4 and n_blocks * s <= 384:
                split_k = s
                break
    return KernelConfig(block_n=block_n, block_k=block_k, split_k=split_k, num_warps=4, num_stages=3)


# ---------------------------------------------------------------------------
# Static split-K workspace (CUDA-graph safe, zero runtime allocations)
# ---------------------------------------------------------------------------

class _SplitKWorkspace:
    """Single shared FP32 scratch buffer per CUDA device for split-K partials.

    Call `reserve_splitk_workspace(max_split_k, max_m, max_n, device)` once before
    CUDA graph capture so no allocation can ever occur inside a captured graph.
    """

    def __init__(self) -> None:
        self._bufs: dict[torch.device, torch.Tensor] = {}

    @staticmethod
    def _key(device) -> torch.device:
        """torch.device("cuda") and torch.device("cuda:0") compare unequal: store and look up under the indexed device."""
        d = torch.device(device)
        return torch.device("cuda", torch.cuda.current_device()) if d.type == "cuda" and d.index is None else d

    def reserve(self, max_elems: int, device: torch.device) -> torch.Tensor:
        device = self._key(device)
        buf = self._bufs.get(device)
        if buf is None or buf.numel() < max_elems:
            buf = torch.empty(max_elems, dtype=torch.float32, device=device)
            self._bufs[device] = buf
        return buf

    def view(self, split_k: int, m: int, n: int, device: torch.device) -> torch.Tensor:
        need = split_k * m * n
        device = self._key(device)
        buf = self._bufs.get(device)
        if buf is None or buf.numel() < need:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Split-K workspace too small during CUDA graph capture: need {need} floats "
                    f"({split_k}x{m}x{n}). Call reserve_splitk_workspace() before capture."
                )
            buf = self.reserve(need, device)
        return buf[:need].view(split_k, m, n)


_WORKSPACE = _SplitKWorkspace()


def reserve_splitk_workspace(
    max_split_k: int = 8,
    max_m: int = 16,
    max_n: int = 37888,
    device: torch.device | str = "cuda",
) -> None:
    """Preallocate the shared split-K FP32 workspace before CUDA graph capture."""
    _WORKSPACE.reserve(max_split_k * max_m * max_n, torch.device(device))


# ---------------------------------------------------------------------------
# Triton Kernels: W8A16 (FP8 e4m3 weights, BF16 activations, FP32 accum)
# ---------------------------------------------------------------------------

@triton.jit
def _w8a16_kernel(
    X, W, WScale, Bias, Out,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_sn, stride_sk,
    stride_om, stride_on,
    stride_op,  # partial stride along split_k dim (ignored when SPLIT_K == 1)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    GROUP_SCALE: tl.constexpr,  # True -> per-group-128 scales [N, K//128]; False -> per-channel [N]
    HAS_BIAS: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    k_chunks = tl.cdiv(K, BLOCK_K)
    chunks_per_split = tl.cdiv(k_chunks, SPLIT_K)
    c_start = pid_k * chunks_per_split
    c_end = tl.minimum(c_start + chunks_per_split, k_chunks)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for c in range(c_start, c_end):
        offs_k = c * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K

        # Activations [BLOCK_M, BLOCK_K] BF16: tiny, reused across all N blocks via L2.
        x = tl.load(
            X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
            eviction_policy="evict_last",
        )
        # Weights [BLOCK_N, BLOCK_K] FP8 e4m3: streamed once from DRAM, evict first from L2.
        w_fp8 = tl.load(
            W + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        w_bf16 = w_fp8.to(tl.bfloat16)

        if GROUP_SCALE:
            # BLOCK_K == group_size (128): factor group scale outside tl.dot (8x fewer muls, FP32 precision).
            gs = tl.load(WScale + offs_n * stride_sn + c * stride_sk, mask=mask_n, other=0.0).to(tl.float32)
            part = tl.dot(x, tl.trans(w_bf16), out_dtype=tl.float32)
            acc += part * gs[None, :]
        else:
            acc = tl.dot(x, tl.trans(w_bf16), acc, out_dtype=tl.float32)

    if SPLIT_K == 1:
        if not GROUP_SCALE:
            cs = tl.load(WScale + offs_n * stride_sn, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc * cs[None, :]
        if HAS_BIAS:
            b = tl.load(Bias + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + b[None, :]
        tl.store(
            Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc.to(tl.bfloat16),
            mask=mask_m[:, None] & mask_n[None, :],
        )
    else:
        tl.store(
            Out + pid_k * stride_op + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )


# ---------------------------------------------------------------------------
# Triton Kernels: W4A16 (INT4 symmetric group-128 weights, BF16 activations)
# ---------------------------------------------------------------------------

@triton.jit
def _w4a16_kernel(
    X, WPacked, WScale, Bias, Out,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_sn, stride_sk,
    stride_om, stride_on,
    stride_op,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,  # must equal group_size = 128
    SPLIT_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    HALF_K: tl.constexpr = BLOCK_K // 2
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    k_chunks = tl.cdiv(K, BLOCK_K)
    chunks_per_split = tl.cdiv(k_chunks, SPLIT_K)
    c_start = pid_k * chunks_per_split
    c_end = tl.minimum(c_start + chunks_per_split, k_chunks)
    half_k_total = K // 2

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for c in range(c_start, c_end):
        offs_k = c * BLOCK_K + tl.arange(0, BLOCK_K)
        offs_kh = c * HALF_K + tl.arange(0, HALF_K)
        mask_k = offs_k < K
        mask_kh = offs_kh < half_k_total

        x = tl.load(
            X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
            eviction_policy="evict_last",
        )
        # 2 signed nibbles packed per uint8 (biased by +8, so 0x88 unpacks to exact 0, 0).
        pk = tl.load(
            WPacked + offs_n[:, None] * stride_wn + offs_kh[None, :] * stride_wk,
            mask=mask_n[:, None] & mask_kh[None, :],
            other=0x88,
            eviction_policy="evict_first",
        ).to(tl.int32)
        lo = (pk & 0x0F) - 8
        hi = ((pk >> 4) & 0x0F) - 8
        w_bf16 = tl.reshape(tl.join(lo, hi), (BLOCK_N, BLOCK_K)).to(tl.bfloat16)

        gs = tl.load(WScale + offs_n * stride_sn + c * stride_sk, mask=mask_n, other=0.0).to(tl.float32)
        part = tl.dot(x, tl.trans(w_bf16), out_dtype=tl.float32)
        acc += part * gs[None, :]

    if SPLIT_K == 1:
        if HAS_BIAS:
            b = tl.load(Bias + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + b[None, :]
        tl.store(
            Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc.to(tl.bfloat16),
            mask=mask_m[:, None] & mask_n[None, :],
        )
    else:
        tl.store(
            Out + pid_k * stride_op + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )


# ---------------------------------------------------------------------------
# Deterministic Split-K Epilogue Reduction Kernel (L2-resident, ~3-5 us)
# ---------------------------------------------------------------------------

@triton.jit
def _splitk_reduce_kernel(
    Partials, WScale, Bias, Out,
    M, N,
    stride_p, stride_pm, stride_pn,
    stride_om, stride_on,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs_n = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(
            Partials + s * stride_p + row * stride_pm + offs_n * stride_pn,
            mask=mask_n,
            other=0.0,
        )
    if APPLY_SCALE:
        acc *= tl.load(WScale + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    if HAS_BIAS:
        acc += tl.load(Bias + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(Out + row * stride_om + offs_n * stride_on, acc.to(tl.bfloat16), mask=mask_n)


# ---------------------------------------------------------------------------
# Functional entry points (zero-alloc when `out` is provided, CUDA-graph safe)
# ---------------------------------------------------------------------------

def w8a16_linear(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
    config: KernelConfig | None = None,
    group_size: int = 0,
    prefill_threshold: int = 128,
) -> torch.Tensor:
    """BF16 activation [..., K] @ FP8 e4m3 weight [N, K]^T -> BF16 [..., N].

    `w_scale`: [N] fp32 (when group_size == 0) or [N, K // 128] bf16/fp32 (when group_size == 128).
    """
    orig_shape = x.shape
    k = orig_shape[-1]
    x2 = x.reshape(-1, k)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m = x2.shape[0]
    n = w_fp8.shape[0]

    # Large prefill (compute-bound): dequant to BF16 and let cuBLAS run Tensor Cores at full throughput.
    if m >= prefill_threshold and out is None:
        if group_size == 0:
            w_bf16 = (w_fp8.to(torch.float32) * w_scale[:, None]).to(torch.bfloat16)
        else:
            w_bf16 = (w_fp8.to(torch.bfloat16).view(n, k // group_size, group_size)
                      * w_scale.to(torch.bfloat16)[:, :, None]).reshape(n, k)
        return F.linear(x2, w_bf16, bias).view(*orig_shape[:-1], n)

    if out is None:
        out_2d = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        out_view = out_2d.view(*orig_shape[:-1], n)
    else:
        out_2d = out.view(m, n)
        out_view = out

    cfg = config or pick_config(m, n, k, kind="w8a16")
    block_k = 128 if group_size == 128 else cfg.block_k
    split_k = cfg.split_k if m <= 32 else 1
    group_scale = group_size == 128
    has_bias = bias is not None
    bias_arg = bias if has_bias else w_scale  # dummy valid pointer when HAS_BIAS=False
    stride_sk = w_scale.stride(1) if group_scale else 0

    grid = (triton.cdiv(n, cfg.block_n), triton.cdiv(m, 16), split_k)
    if split_k == 1:
        _w8a16_kernel[grid](
            x2, w_fp8, w_scale, bias_arg, out_2d,
            m, n, k,
            x2.stride(0), x2.stride(1),
            w_fp8.stride(0), w_fp8.stride(1),
            w_scale.stride(0), stride_sk,
            out_2d.stride(0), out_2d.stride(1),
            0,
            BLOCK_M=16, BLOCK_N=cfg.block_n, BLOCK_K=block_k,
            SPLIT_K=1, GROUP_SCALE=group_scale, HAS_BIAS=has_bias,
            num_warps=cfg.num_warps, num_stages=cfg.num_stages,
        )
    else:
        partials = _WORKSPACE.view(split_k, m, n, x.device)
        _w8a16_kernel[grid](
            x2, w_fp8, w_scale, bias_arg, partials,
            m, n, k,
            x2.stride(0), x2.stride(1),
            w_fp8.stride(0), w_fp8.stride(1),
            w_scale.stride(0), stride_sk,
            partials.stride(1), partials.stride(2),
            partials.stride(0),
            BLOCK_M=16, BLOCK_N=cfg.block_n, BLOCK_K=block_k,
            SPLIT_K=split_k, GROUP_SCALE=group_scale, HAS_BIAS=False,
            num_warps=cfg.num_warps, num_stages=cfg.num_stages,
        )
        red_blk = 256
        _splitk_reduce_kernel[(m, triton.cdiv(n, red_blk))](
            partials, w_scale, bias_arg, out_2d,
            m, n,
            partials.stride(0), partials.stride(1), partials.stride(2),
            out_2d.stride(0), out_2d.stride(1),
            SPLIT_K=split_k, BLOCK_N=red_blk,
            APPLY_SCALE=not group_scale, HAS_BIAS=has_bias,
            num_warps=4,
        )
    return out_view


def w4a16_linear(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
    config: KernelConfig | None = None,
    prefill_threshold: int = 128,
) -> torch.Tensor:
    """BF16 activation [..., K] @ packed INT4 g=128 weight [N, K//2]^T -> BF16 [..., N]."""
    orig_shape = x.shape
    k = orig_shape[-1]
    x2 = x.reshape(-1, k)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m = x2.shape[0]
    n = w_packed.shape[0]

    if m >= prefill_threshold and out is None:
        w_bf16 = unpack_w4a16(w_packed, w_scale)
        return F.linear(x2, w_bf16, bias).view(*orig_shape[:-1], n)

    if out is None:
        out_2d = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        out_view = out_2d.view(*orig_shape[:-1], n)
    else:
        out_2d = out.view(m, n)
        out_view = out

    cfg = config or pick_config(m, n, k, kind="w4a16")
    split_k = cfg.split_k if m <= 32 else 1
    has_bias = bias is not None
    bias_arg = bias if has_bias else w_scale

    grid = (triton.cdiv(n, cfg.block_n), triton.cdiv(m, 16), split_k)
    if split_k == 1:
        _w4a16_kernel[grid](
            x2, w_packed, w_scale, bias_arg, out_2d,
            m, n, k,
            x2.stride(0), x2.stride(1),
            w_packed.stride(0), w_packed.stride(1),
            w_scale.stride(0), w_scale.stride(1),
            out_2d.stride(0), out_2d.stride(1),
            0,
            BLOCK_M=16, BLOCK_N=cfg.block_n, BLOCK_K=128,
            SPLIT_K=1, HAS_BIAS=has_bias,
            num_warps=cfg.num_warps, num_stages=cfg.num_stages,
        )
    else:
        partials = _WORKSPACE.view(split_k, m, n, x.device)
        _w4a16_kernel[grid](
            x2, w_packed, w_scale, bias_arg, partials,
            m, n, k,
            x2.stride(0), x2.stride(1),
            w_packed.stride(0), w_packed.stride(1),
            w_scale.stride(0), w_scale.stride(1),
            partials.stride(1), partials.stride(2),
            partials.stride(0),
            BLOCK_M=16, BLOCK_N=cfg.block_n, BLOCK_K=128,
            SPLIT_K=split_k, HAS_BIAS=False,
            num_warps=cfg.num_warps, num_stages=cfg.num_stages,
        )
        red_blk = 256
        _splitk_reduce_kernel[(m, triton.cdiv(n, red_blk))](
            partials, w_scale, bias_arg, out_2d,
            m, n,
            partials.stride(0), partials.stride(1), partials.stride(2),
            out_2d.stride(0), out_2d.stride(1),
            SPLIT_K=split_k, BLOCK_N=red_blk,
            APPLY_SCALE=False, HAS_BIAS=has_bias,
            num_warps=4,
        )
    return out_view


# ---------------------------------------------------------------------------
# Packing helpers & drop-in nn.Module wrappers (bf16 weight freed immediately)
# ---------------------------------------------------------------------------

@torch.no_grad()
def pack_w8a16(weight: torch.Tensor, group_size: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack BF16/FP32 [N, K] weight -> (w_fp8 [N, K] float8_e4m3fn, scale).

    group_size=0   -> per-output-channel fp32 scale [N]
    group_size=128 -> per-group-128 bf16 scale [N, K // 128]
    """
    n, k = weight.shape
    wf = weight.detach().to(torch.float32)
    if group_size == 0:
        amax = wf.abs().amax(dim=1)
        scale = (amax / FP8_MAX).clamp(min=1e-12)
        q = (wf / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous()
        return q, scale.contiguous()
    if group_size != 128 or k % 128 != 0:
        raise ValueError(f"pack_w8a16: group_size must be 0 or 128 with K % 128 == 0, got group_size={group_size}, K={k}")
    wg = wf.view(n, k // 128, 128)
    scale = (wg.abs().amax(dim=2) / FP8_MAX).clamp(min=1e-12)
    q = (wg / scale[:, :, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).reshape(n, k).contiguous()
    return q, scale.to(torch.bfloat16).contiguous()


@torch.no_grad()
def pack_w4a16(weight: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack BF16/FP32 [N, K] weight -> (w_packed [N, K//2] uint8, scales [N, K//128] bf16).

    Symmetric signed INT4 in [-7, 7], stored biased +8 into [1, 15], 2 nibbles/byte along K
    (even k in low nibble, odd k in high nibble).
    """
    n, k = weight.shape
    if group_size != 128 or k % 128 != 0:
        raise ValueError(f"pack_w4a16 requires group_size=128 and K % 128 == 0, got group_size={group_size}, K={k}")
    wf = weight.detach().to(torch.float32).view(n, k // 128, 128)
    scale = (wf.abs().amax(dim=2) / 7.0).clamp(min=1e-12)
    q = torch.round(wf / scale[:, :, None]).clamp(-7, 7).to(torch.int8)
    u = (q + 8).to(torch.uint8).reshape(n, k)
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
    return packed, scale.to(torch.bfloat16).contiguous()


@torch.no_grad()
def unpack_w4a16(w_packed: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """Dequantize packed INT4 g=128 weights back to BF16 [N, K] (for prefill / tests)."""
    n, hk = w_packed.shape
    k = hk * 2
    lo = (w_packed & 0x0F).to(torch.int8) - 8
    hi = ((w_packed >> 4) & 0x0F).to(torch.int8) - 8
    w = torch.stack((lo, hi), dim=-1).reshape(n, k // 128, 128).to(torch.bfloat16)
    return (w * w_scale.to(torch.bfloat16)[:, :, None]).reshape(n, k)


class W8A16Linear(nn.Module):
    """Drop-in replacement for nn.Linear using W8A16 FP8 weights (no BF16 weight retained)."""

    def __init__(
        self,
        w_fp8: torch.Tensor,
        w_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        group_size: int = 0,
        config: KernelConfig | None = None,
    ) -> None:
        super().__init__()
        self.out_features, self.in_features = w_fp8.shape
        self.group_size = group_size
        self.config = config
        self.register_buffer("w_fp8", w_fp8)
        self.register_buffer("w_scale", w_scale)
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.register_buffer("bias", None)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, lin: nn.Linear, *, group_size: int = 0, config: KernelConfig | None = None) -> "W8A16Linear":
        w_fp8, w_scale = pack_w8a16(lin.weight, group_size=group_size)
        bias = lin.bias.detach().clone() if lin.bias is not None else None
        return cls(w_fp8, w_scale, bias, group_size=group_size, config=config)

    def forward(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        return w8a16_linear(
            x, self.w_fp8, self.w_scale, self.bias,
            out=out, config=self.config, group_size=self.group_size,
        )

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}, group_size={self.group_size}")


class W4A16Linear(nn.Module):
    """Drop-in replacement for nn.Linear using W4A16 INT4 g=128 weights (no BF16 weight retained)."""

    def __init__(
        self,
        w_packed: torch.Tensor,
        w_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        config: KernelConfig | None = None,
    ) -> None:
        super().__init__()
        self.out_features = w_packed.shape[0]
        self.in_features = w_packed.shape[1] * 2
        self.config = config
        self.register_buffer("w_packed", w_packed)
        self.register_buffer("w_scale", w_scale)
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.register_buffer("bias", None)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, lin: nn.Linear, *, config: KernelConfig | None = None) -> "W4A16Linear":
        w_packed, w_scale = pack_w4a16(lin.weight, group_size=128)
        bias = lin.bias.detach().clone() if lin.bias is not None else None
        return cls(w_packed, w_scale, bias, config=config)

    def forward(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        return w4a16_linear(x, self.w_packed, self.w_scale, self.bias, out=out, config=self.config)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, group_size=128"


@torch.no_grad()
def replace_linears(
    module: nn.Module,
    *,
    mode: str = "w8a16",
    group_size: int = 0,
    skip_names: Iterable[str] = ("lm_head",),
    min_in_features: int = 128,
) -> int:
    """Recursively swap eligible nn.Linear layers in place, freeing BF16 weights immediately.

    Example for VibeVoice-7B (both LLM backbone and diffusion prediction_head):
        replace_linears(model.model.language_model.layers, mode="w8a16")
        replace_linears(model.model.prediction_head, mode="w8a16")
        reserve_splitk_workspace(max_split_k=8, max_m=16, max_n=37888, device="cuda")
        torch.cuda.empty_cache()
    """
    skip = set(skip_names)
    replaced = 0
    for name, child in list(module.named_children()):
        if name in skip:
            continue
        if isinstance(child, nn.Linear) and child.in_features >= min_in_features and child.in_features % 128 == 0:
            if mode == "w8a16":
                new_mod = W8A16Linear.from_linear(child, group_size=group_size)
            elif mode == "w4a16":
                new_mod = W4A16Linear.from_linear(child)
            else:
                raise ValueError(f"unknown mode {mode!r} (expected 'w8a16' or 'w4a16')")
            setattr(module, name, new_mod)
            del child
            replaced += 1
        else:
            replaced += replace_linears(
                child, mode=mode, group_size=group_size, skip_names=skip, min_in_features=min_in_features,
            )
    return replaced
