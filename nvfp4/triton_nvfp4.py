#!/usr/bin/env python3
"""Fused Blackwell-compliant NVFP4 (FP4 E2M1 + block-16 FP8 E4M3 + FP32 reciprocal global scale) W4A16 Triton GEMV."""
import torch
from torch import nn
import triton
import triton.language as tl

FP4_E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
FP4_MAX = 6.0
FP8_MAX = 448.0


@torch.no_grad()
def quantize_to_nvfp4(weight: torch.Tensor):
    """Quantize a 2D weight [N, K] (K % 16 == 0) to standard NVIDIA NVFP4 format.

    Returns:
      weight_packed: uint8 [N, K // 2] (low nibble = even k, high nibble = odd k)
      weight_scale: float8_e4m3fn [N, K // 16]
      weight_global_scale: float32 scalar (reciprocal convention: real = q * s_fp8 / global_scale)
      rel_l2_err: float
    """
    assert weight.ndim == 2 and weight.shape[1] % 16 == 0, f"Invalid shape {weight.shape}"
    N, K = weight.shape
    dev = weight.device
    wf = weight.float()

    blocks = wf.view(N, K // 16, 16)
    block_amax = blocks.abs().amax(dim=-1).clamp(min=1e-12)
    tensor_amax = block_amax.max().clamp(min=1e-12)
    global_scale = (FP8_MAX * FP4_MAX) / tensor_amax  # reciprocal scale

    s_raw = (block_amax / FP4_MAX) * global_scale
    s_fp8 = s_raw.clamp(max=FP8_MAX).to(torch.float8_e4m3fn)
    s_eff = s_fp8.float().clamp(min=1e-12) / global_scale

    scaled = blocks / s_eff.unsqueeze(-1)
    signs = (scaled < 0).to(torch.uint8) << 3
    abs_val = scaled.abs()
    levels = FP4_E2M1_LEVELS.to(dev)
    idx = (abs_val.unsqueeze(-1) - levels).abs().argmin(dim=-1).to(torch.uint8)
    codes = (signs | idx).view(N, K)

    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()

    recon_abs = levels[idx.long()]
    recon = torch.where(signs != 0, -recon_abs, recon_abs) * s_eff.unsqueeze(-1)
    rel_err = float(((wf - recon.view(N, K)).norm() / wf.norm().clamp(min=1e-12)).item())

    return packed, s_fp8.contiguous(), global_scale.to(torch.float32), rel_err


@triton.jit
def _decode_fp4_e2m1(q):
    mag = q & 7
    e = mag >> 1
    m = (mag & 1).to(tl.float32)
    shift = tl.where(e > 0, e - 1, 0)
    val = tl.where(e == 0, 0.5 * m, (1.0 + 0.5 * m) * (1 << shift).to(tl.float32))
    return tl.where((q & 8) != 0, -val, val)


@triton.jit
def _nvfp4_gemv_kernel(
    X_ptr,
    W_ptr,
    S_ptr,
    Y_ptr,
    inv_gscale,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < N

    acc = tl.zeros((BN,), dtype=tl.float32)
    HALF_BK: tl.constexpr = BK // 2
    offs_hb = tl.arange(0, HALF_BK)

    x_row = X_ptr + pid_m * K
    w_base = W_ptr + offs_n[:, None] * (K // 2)
    s_base = S_ptr + offs_n[:, None] * (K // 16)

    for k0 in range(0, K, BK):
        wb = tl.load(w_base + (k0 // 2) + offs_hb[None, :], mask=mask_n[:, None], other=0)
        q_lo = wb & 0x0F
        q_hi = (wb >> 4) & 0x0F

        w_lo = _decode_fp4_e2m1(q_lo)
        w_hi = _decode_fp4_e2m1(q_hi)

        s_idx = (k0 // 16) + (offs_hb // 8)
        sc = tl.load(s_base + s_idx[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)

        x_lo = tl.load(x_row + k0 + offs_hb * 2).to(tl.float32)
        x_hi = tl.load(x_row + k0 + offs_hb * 2 + 1).to(tl.float32)

        acc += tl.sum((w_lo * x_lo[None, :] + w_hi * x_hi[None, :]) * sc, axis=1)

    out = acc * inv_gscale
    tl.store(Y_ptr + pid_m * N + offs_n, out, mask=mask_n)


class NVFP4Linear(nn.Module):
    """Drop-in W4A16 NVFP4 Linear layer using fused register-dequant Triton GEMV."""

    def __init__(self, packed: torch.Tensor, scale: torch.Tensor, global_scale: torch.Tensor):
        super().__init__()
        self.register_buffer("weight_packed", packed)
        self.register_buffer("weight_scale", scale)
        self.register_buffer("weight_global_scale", global_scale)
        self.N = packed.shape[0]
        self.K = packed.shape[1] * 2
        self.inv_gscale = float(1.0 / global_scale.item())

    @classmethod
    def from_weight(cls, weight: torch.Tensor):
        packed, scale, gscale, err = quantize_to_nvfp4(weight)
        return cls(packed, scale, gscale), err

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.K).contiguous()
        M = x2d.shape[0]
        y = torch.empty((M, self.N), device=x.device, dtype=x.dtype)
        BN = 32
        BK = 128 if self.K % 128 == 0 else 64
        grid = (triton.cdiv(self.N, BN), M)
        _nvfp4_gemv_kernel[grid](
            x2d,
            self.weight_packed,
            self.weight_scale,
            y,
            self.inv_gscale,
            M,
            self.N,
            self.K,
            BN=BN,
            BK=BK,
            num_warps=4,
            num_stages=2,
        )
        return y.reshape(*orig_shape[:-1], self.N)


if __name__ == "__main__":
    import time

    torch.manual_seed(0)
    w = torch.randn(6144, 2048, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1, 2048, device="cuda", dtype=torch.bfloat16)
    y_ref = torch.nn.functional.linear(x, w)
    lin, err = NVFP4Linear.from_weight(w)
    y_q = lin(x)
    out_err = (y_ref.float() - y_q.float()).norm() / y_ref.float().norm()
    print(f"Weight rel L2 err={err*100:.2f}%, Output rel L2 err={out_err.item()*100:.2f}%")

    w_f32, x_f32 = w.float(), x.float()
    for name, fn in [
        ("FP32 cuBLAS", lambda: torch.nn.functional.linear(x_f32, w_f32)),
        ("BF16 cuBLAS", lambda: torch.nn.functional.linear(x, w)),
        ("NVFP4 Triton", lambda: lin(x)),
    ]:
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(500):
            fn()
        torch.cuda.synchronize()
        us = (time.perf_counter() - t0) / 500 * 1e6
        print(f"  {name:14s}: {us:6.1f} us")
