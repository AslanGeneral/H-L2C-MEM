"""Tesla T4 (sm_75) Split-KV Triton Attention Kernel + SDPA Fallback.

Because flash-attn supports sm_80+ only, H-L2C-Adapter v2.0.4 uses:
- sm_80+ training GPUs: flash_attention_2 (position_ids=None after absolute RoPE)
- sm_75 Tesla T4: SDPA or Split-KV Triton kernel with BLOCK_M=BLOCK_N=16, num_stages=1
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _splitkv_decode_stage1_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Out_partial_ptr,
        Lse_partial_ptr,
        stride_qb, stride_qh, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_ob, stride_oh, stride_os, stride_od,
        stride_lb, stride_lh, stride_ls,
        kv_len,
        NUM_Q_HEADS: tl.constexpr,
        kv_group_size: tl.constexpr,
        sm_scale: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SPLIT_SIZE: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_split = tl.program_id(1)

        b = pid_bh // NUM_Q_HEADS
        h_q = pid_bh % NUM_Q_HEADS
        h_kv = h_q // kv_group_size

        offs_d = tl.arange(0, HEAD_DIM)
        q = tl.load(Q_ptr + b * stride_qb + h_q * stride_qh + offs_d * stride_qd).to(tl.float32)

        start_t = pid_split * SPLIT_SIZE
        end_t = tl.minimum(start_t + SPLIT_SIZE, kv_len)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        for t in range(start_t, end_t, BLOCK_N):
            offs_n = t + tl.arange(0, BLOCK_N)
            mask_n = offs_n < end_t
            k_ptrs = K_ptr + b * stride_kb + h_kv * stride_kh + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd
            v_ptrs = V_ptr + b * stride_vb + h_kv * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)

            scores = tl.sum(k * q[None, :], axis=1) * sm_scale
            scores = tl.where(mask_n, scores, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(scores, axis=0))
            p = tl.exp(scores - m_ij)
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_ij

        out = tl.where(l_i > 0.0, acc / l_i, 0.0)
        lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), -float("inf"))

        tl.store(Out_partial_ptr + b * stride_ob + h_q * stride_oh + pid_split * stride_os + offs_d * stride_od, out)
        tl.store(Lse_partial_ptr + b * stride_lb + h_q * stride_lh + pid_split * stride_ls, lse)


def attention_sm75_splitkv_or_sdpa(
    q: torch.Tensor,  # [B, n_q, T_q, d_h]
    k: torch.Tensor,  # [B, n_kv, T_kv, d_h]
    v: torch.Tensor,  # [B, n_kv, T_kv, d_h]
    num_splits: int = 8,
    prefer_triton: bool = True,
) -> torch.Tensor:
    """sm_75-safe attention dispatcher: Split-KV Triton for M=1 CUDA decode, SDPA fallback otherwise."""
    bsz, n_q, t_q, d_h = q.shape
    _, n_kv, t_kv, _ = k.shape
    n_rep = n_q // n_kv

    if (
        prefer_triton
        and _HAS_TRITON
        and q.is_cuda
        and t_q == 1
        and d_h in (64, 128, 256)
    ):
        split_size = max(16, ((t_kv + num_splits - 1) // num_splits + 15) // 16 * 16)
        actual_splits = (t_kv + split_size - 1) // split_size
        out_partial = torch.empty((bsz, n_q, actual_splits, d_h), device=q.device, dtype=torch.float32)
        lse_partial = torch.empty((bsz, n_q, actual_splits), device=q.device, dtype=torch.float32)
        q_s = q.squeeze(2).contiguous()
        grid = (bsz * n_q, actual_splits)
        _splitkv_decode_stage1_kernel[grid](
            q_s, k.contiguous(), v.contiguous(), out_partial, lse_partial,
            q_s.stride(0), q_s.stride(1), q_s.stride(2),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            out_partial.stride(0), out_partial.stride(1), out_partial.stride(2), out_partial.stride(3),
            lse_partial.stride(0), lse_partial.stride(1), lse_partial.stride(2),
            kv_len=t_kv,
            NUM_Q_HEADS=n_q,
            kv_group_size=n_rep,
            sm_scale=1.0 / math.sqrt(d_h),
            HEAD_DIM=d_h,
            BLOCK_N=16,
            SPLIT_SIZE=split_size,
            num_stages=1,
            num_warps=4,
        )
        # Stage-2 log-sum-exp reduction across splits
        lse_max = lse_partial.max(dim=-1, keepdim=True).values
        weights = torch.exp(lse_partial - lse_max)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-12)
        out = (out_partial * weights.unsqueeze(-1)).sum(dim=2).unsqueeze(2)
        return out.to(q.dtype)

    # Portable SDPA path (works on CPU, T4 sm_75, and sm_80+)
    if n_rep > 1:
        k_exp = k[:, :, None, :, :].expand(bsz, n_kv, n_rep, t_kv, d_h).reshape(bsz, n_q, t_kv, d_h)
        v_exp = v[:, :, None, :, :].expand(bsz, n_kv, n_rep, t_kv, d_h).reshape(bsz, n_q, t_kv, d_h)
    else:
        k_exp, v_exp = k, v
    return F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=(t_q > 1 and t_q == t_kv))
