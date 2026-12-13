"""Exact Qwen/Qwen3.5-2B text-only PyTorch backbone with v2.0.4 H-L2C-Adapter hooks.

Implements all four micro-architectural contracts verified against modeling_qwen3_5.py
(transformers==5.23.0) plus v2.0.4 patches:
- BUG-04: Offline-split in_proj_q / in_proj_kv + FP16-locked in_proj_a / in_proj_b
- BUG-05: Attention-Sink (N_sink=16) physical KV eviction supporting T_keep and T_keep_train
- BUG-06: Single-SiLU Qwen3_5RMSNormGated (raw weight initialized to 1.0)
- Exact 4-tap causal_conv1d 3-tap cross-chunk carry-over + read-only DeltaNet t>=1 reuse (+0 B)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hl2c_adapter.config import Qwen35TextConfig

try:
    from flash_attn import flash_attn_func as _flash_attn_func

    _HAS_FLASH_ATTN = True
except ImportError:
    _flash_attn_func = None
    _HAS_FLASH_ATTN = False

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdr

    _HAS_FLA = True
except ImportError:
    _fla_chunk_gdr = None
    _HAS_FLA = False


class UntiedInt8Linear(nn.Module):
    """Per-row symmetric INT8 weight-only linear layer for untied lm_head Day-1 delta-PPL checks."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_int8", torch.zeros((out_features, in_features), dtype=torch.int8))
        self.register_buffer("weight_scale", torch.ones((out_features, 1), dtype=torch.float32))

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear) -> "UntiedInt8Linear":
        w = linear.weight.detach().float()
        max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = max_abs / 127.0
        q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
        mod = cls(linear.in_features, linear.out_features).to(linear.weight.device)
        mod.weight_int8.copy_(q)
        mod.weight_scale.copy_(scale)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_dequant = (self.weight_int8.float() * self.weight_scale).to(x.dtype)
        return F.linear(x, w_dequant)


@torch.no_grad()
def measure_untied_int8_lm_head_delta_ppl(
    h23: torch.Tensor,          # [B, T, D]
    target_ids: torch.Tensor,   # [B, T]
    fp16_lm_head: nn.Linear,
) -> Dict[str, float]:
    """Day-1 check: measure exact delta-PPL and max logit error of untied INT8 lm_head vs FP16/FP32."""
    int8_head = UntiedInt8Linear.from_linear(fp16_lm_head)
    logits_fp = fp16_lm_head(h23).float()
    logits_i8 = int8_head(h23).float()
    nll_fp = F.cross_entropy(logits_fp.reshape(-1, logits_fp.shape[-1]), target_ids.reshape(-1), ignore_index=-100)
    nll_i8 = F.cross_entropy(logits_i8.reshape(-1, logits_i8.shape[-1]), target_ids.reshape(-1), ignore_index=-100)
    ppl_fp = float(torch.exp(nll_fp).item())
    ppl_i8 = float(torch.exp(nll_i8).item())
    delta_nll = float((nll_i8 - nll_fp).item())
    return {
        "nll_fp": float(nll_fp.item()),
        "nll_int8": float(nll_i8.item()),
        "delta_nll": delta_nll,
        "ppl_fp": ppl_fp,
        "ppl_int8": ppl_i8,
        "delta_ppl": ppl_i8 - ppl_fp,
        "rel_ppl_drift": abs(ppl_i8 - ppl_fp) / max(ppl_fp, 1e-12),
        "max_logit_err": float((logits_fp - logits_i8).abs().max().item()),
    }


class Qwen3_5RMSNorm(nn.Module):
    """Exact Qwen3_5RMSNorm: zero-initialized weight scaled via (1.0 + weight)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        x = hidden_states.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x * torch.rsqrt(var + self.eps)
        return (x_norm * (1.0 + self.weight.float())).to(dtype)


class Qwen3_5RMSNormGated(nn.Module):
    """Exact Qwen3_5RMSNormGated: ones-initialized RAW weight with internal SiLU(gate).

    BUG-06 fix: SiLU(gate) is applied exactly once inside this module; callers must
    never multiply the output by SiLU(gate) a second time.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        x = hidden_states.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x * torch.rsqrt(var + self.eps)
        out = x_norm * self.weight.float() * F.silu(gate.float())
        return out.to(dtype)


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """Exact Qwen3_5GatedDeltaNet L2 normalization matching modeling_qwen3_5.py."""
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


class Qwen3_5RotaryEmbedding(nn.Module):
    """Absolute-position partial RoPE (partial_rotary_factor=0.25, theta=1e7)."""

    def __init__(self, head_dim: int, partial_rotary_factor: float = 0.25, base: float = 10_000_000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.rotary_dim = int(head_dim * partial_rotary_factor)
        inv_freq = 1.0 / (base ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [B, T] absolute positions (never shifted to cache-relative indices)
        freqs = torch.einsum("bt,d->btd", position_ids.float(), self.inv_freq.to(position_ids.device))
        emb = torch.cat((freqs, freqs), dim=-1)  # [B, T, rotary_dim]
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_partial_rotary_pos_emb(
    q: torch.Tensor,
    k: Optional[torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Apply partial RoPE to leading rotary_dim channels, leaving trailing channels unrotated."""
    rot_dim = cos.shape[-1]
    cos_u = cos.unsqueeze(1)  # [B, 1, T, rot_dim]
    sin_u = sin.unsqueeze(1)
    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    q_out = torch.cat((q_rot * cos_u + _rotate_half(q_rot) * sin_u, q_pass), dim=-1)
    if k is None:
        return q_out, None
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]
    k_out = torch.cat((k_rot * cos_u + _rotate_half(k_rot) * sin_u, k_pass), dim=-1)
    return q_out, k_out


@dataclass
class Pass0DeltaNetSnapshot:
    """Detached pass-t=0 tensors enabling bit-exact chunk-parallel t>=1 read-only reuse."""

    q_raw_prev3: torch.Tensor   # [B, key_dim, 3]
    q_raw_chunk: torch.Tensor   # [B, key_dim, T]
    k_silu: torch.Tensor        # [B, H_v, T, d_k] (FP32, post-SiLU un-normalized for FLA kernel)
    k_norm: torch.Tensor        # [B, H_v, T, d_k] (FP32, L2-normalized for reference kernel)
    v_fp32: torch.Tensor        # [B, H_v, T, d_v] (FP32)
    g_fp32: torch.Tensor        # [B, H_v, T]      (FP32, <= 0)
    beta_fp32: torch.Tensor     # [B, H_v, T]      (FP32, in [0, 1])
    s_prev_fp32: torch.Tensor   # [B, H_v, d_k, d_v] (FP32 state BEFORE this chunk)


@dataclass
class HybridKVCache:
    """Fixed-O(1) hybrid cache for 6 Full Attn KV buffers + 18 FP32 DeltaNet states."""

    config: Qwen35TextConfig
    n_sink: int = 16
    t_keep: int = 4096
    key_cache: Dict[int, torch.Tensor] = field(default_factory=dict)
    value_cache: Dict[int, torch.Tensor] = field(default_factory=dict)
    recurrent_state: Dict[int, torch.Tensor] = field(default_factory=dict)
    conv_state: Dict[int, torch.Tensor] = field(default_factory=dict)
    pass0_dn_snapshot: Dict[int, Pass0DeltaNetSnapshot] = field(default_factory=dict)
    total_seen_tokens: int = 0
    total_evicted_tokens: int = 0

    def clone_state_summary(self) -> Dict[str, int]:
        kv_bytes = sum(t.numel() * t.element_size() for t in self.key_cache.values())
        kv_bytes += sum(t.numel() * t.element_size() for t in self.value_cache.values())
        dn_bytes = sum(t.numel() * t.element_size() for t in self.recurrent_state.values())
        dn_bytes += sum(t.numel() * t.element_size() for t in self.conv_state.values())
        return {
            "full_attn_kv_bytes": kv_bytes,
            "deltanet_state_bytes": dn_bytes,
            "total_bytes": kv_bytes + dn_bytes,
            "seen_tokens": self.total_seen_tokens,
            "evicted_tokens": self.total_evicted_tokens,
        }

    def update_full_kv(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in self.key_cache:
            k_all = torch.cat([self.key_cache[layer_idx], k], dim=2)
            v_all = torch.cat([self.value_cache[layer_idx], v], dim=2)
        else:
            k_all, v_all = k, v
        self.key_cache[layer_idx] = k_all
        self.value_cache[layer_idx] = v_all
        return k_all, v_all

    def get_full_kv(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def evict_full_kv_if_needed(self, w_chunk: int, t_keep_override: Optional[int] = None) -> int:
        """Attention-Sink-protected physical KV eviction from index n_sink onward (BUG-05 fix).

        Maintains contiguous [sinks(0..n_sink-1), recent(...)] KV tensors compatible with
        both FlashAttention-2 (is_causal=True, position_ids=None) and SDPA.
        Returns the number of tokens evicted from each full-attention layer.
        """
        cap = t_keep_override if t_keep_override is not None else self.t_keep
        if not self.key_cache:
            return 0
        any_layer = next(iter(self.key_cache))
        cur_len = self.key_cache[any_layer].shape[2]
        if cur_len <= cap:
            return 0

        overflow = cur_len - cap
        evict_len = max(overflow, w_chunk)
        max_evictable = max(0, cur_len - self.n_sink - 1)
        evict_len = min(evict_len, max_evictable)
        if evict_len <= 0:
            return 0

        keep_tail_start = self.n_sink + evict_len
        for idx in list(self.key_cache.keys()):
            k = self.key_cache[idx]
            v = self.value_cache[idx]
            self.key_cache[idx] = torch.cat([k[:, :, : self.n_sink, :], k[:, :, keep_tail_start:, :]], dim=2).contiguous()
            self.value_cache[idx] = torch.cat([v[:, :, : self.n_sink, :], v[:, :, keep_tail_start:, :]], dim=2).contiguous()
        self.total_evicted_tokens += evict_len
        return evict_len

    def apply_stochastic_deltanet_decay(
        self,
        reset_prob: float = 0.5,
        decay_min: float = 0.0,
        decay_max: float = 0.25,
    ) -> None:
        """Stage B DeltaNet Shortcut Fix: decay or reset all 18 DeltaNet states at eviction boundaries."""
        for idx, state in self.recurrent_state.items():
            if torch.rand(1).item() < reset_prob:
                self.recurrent_state[idx] = torch.zeros_like(state)
            else:
                alpha = decay_min + (decay_max - decay_min) * torch.rand(1).item()
                self.recurrent_state[idx] = state * alpha

    def detach_all_states(self) -> None:
        """Detach cached KV, DeltaNet recurrent_state, and conv_state between outer training chunks (TBPTT)."""
        for idx in list(self.key_cache.keys()):
            self.key_cache[idx] = self.key_cache[idx].detach()
            self.value_cache[idx] = self.value_cache[idx].detach()
        for idx in list(self.recurrent_state.keys()):
            self.recurrent_state[idx] = self.recurrent_state[idx].detach()
        for idx in list(self.conv_state.keys()):
            self.conv_state[idx] = self.conv_state[idx].detach()
        self.pass0_dn_snapshot.clear()

    def clear_pass0_snapshots(self) -> None:
        self.pass0_dn_snapshot.clear()


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)


def _run_deltanet_chunk_or_ref(
    q_silu: torch.Tensor,    # [B, H_v, T, d_k] post-SiLU un-normalized
    k_silu: torch.Tensor,    # [B, H_v, T, d_k] post-SiLU un-normalized
    v: torch.Tensor,         # [B, H_v, T, d_v]
    g: torch.Tensor,         # [B, H_v, T]
    beta: torch.Tensor,      # [B, H_v, T]
    initial_state: torch.Tensor,  # [B, H_v, d_k, d_v] FP32
    read_only: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dispatch to fla.ops.gated_delta_rule on CUDA (single kernel QK norm + A100 fla#1598 FP32 guard) or ref."""
    if _HAS_FLA and q_silu.is_cuda and q_silu.shape[2] > 1:
        # Guard against fla#1598 (BF16 early-layer gradient corruption on A100 sm_80 in fla 0.5.2)
        cap = torch.cuda.get_device_capability(q_silu.device)
        run_dtype = (
            torch.float32
            if cap == (8, 0)
            else (torch.bfloat16 if (cap[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float32)
        )
        # FLA expects [B, T, H, D] layout; delegate L2Norm + 1/sqrt(d_k) ONCE to kernel (no double scaling)
        out_bthd, final_state = _fla_chunk_gdr(
            q_silu.transpose(1, 2).to(run_dtype).contiguous(),
            k_silu.transpose(1, 2).to(run_dtype).contiguous(),
            v.transpose(1, 2).to(run_dtype).contiguous(),
            g.transpose(1, 2).float().contiguous(),
            beta.transpose(1, 2).float().contiguous(),
            scale=None,
            initial_state=initial_state.float().contiguous(),
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        out = out_bthd.transpose(1, 2).float()
        return out, (initial_state if read_only else final_state.float())

    scale = q_silu.shape[-1] ** -0.5
    q_scaled = l2norm(q_silu.float(), dim=-1) * scale
    k_norm = l2norm(k_silu.float(), dim=-1)
    return _gated_delta_rule_reference(
        q_scaled, k_norm, v.float(), g.float(), beta.float(), initial_state.float(), read_only=read_only
    )


def _gated_delta_rule_reference(
    q_scaled: torch.Tensor,  # [B, H_v, T, d_k] FP32 (already L2-normed and scaled by d_k^-0.5)
    k_norm: torch.Tensor,    # [B, H_v, T, d_k] FP32 (already L2-normed)
    v: torch.Tensor,         # [B, H_v, T, d_v] FP32
    g: torch.Tensor,         # [B, H_v, T]      FP32 (<= 0)
    beta: torch.Tensor,      # [B, H_v, T]      FP32 (in [0, 1])
    initial_state: torch.Tensor,  # [B, H_v, d_k, d_v] FP32
    read_only: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact reference Gated DeltaNet recurrence matching modeling_qwen3_5.py to < 1e-6."""
    b, h, t, d_v = v.shape
    state = initial_state.clone()
    outputs: List[torch.Tensor] = []
    for step in range(t):
        q_t = q_scaled[:, :, step, :]  # [B, H, d_k]
        k_t = k_norm[:, :, step, :]    # [B, H, d_k]
        v_t = v[:, :, step, :]         # [B, H, d_v]
        g_t = torch.exp(g[:, :, step]).unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
        beta_t = beta[:, :, step].unsqueeze(-1)                     # [B, H, 1]

        state = state * g_t
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)  # [B, H, d_v]
        delta = (v_t - kv_mem) * beta_t                   # [B, H, d_v]
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        o_t = (state * q_t.unsqueeze(-1)).sum(dim=-2)     # [B, H, d_v]
        outputs.append(o_t)

    out = torch.stack(outputs, dim=2)  # [B, H, T, d_v]
    final_state = initial_state if read_only else state
    return out, final_state


class Qwen3_5Attention(nn.Module):
    """Full Softmax GQA with per-head interleaved output-gated q_proj and t>=1 KV reuse."""

    def __init__(self, config: Qwen35TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = config.head_dim
        self.attn_output_gate = config.attn_output_gate

        q_out_dim = self.num_heads * self.head_dim * (2 if self.attn_output_gate else 1)
        self.q_proj = nn.Linear(self.hidden_size, q_out_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)

        self.q_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: HybridKVCache,
        pass_idx: int = 0,
        lora_hooks: Optional[Dict[str, Callable[[torch.Tensor, int], torch.Tensor]]] = None,
        lora_pass_idx: Optional[int] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        l_pass = pass_idx if lora_pass_idx is None else lora_pass_idx

        q_raw = self.q_proj(hidden_states)
        if l_pass >= 1 and lora_hooks and "q_proj" in lora_hooks:
            q_raw = q_raw + lora_hooks["q_proj"](hidden_states, l_pass)

        if self.attn_output_gate:
            # Mandatory Contract #2: interleaved per-head split [B, T, n_q, 2*d_h] -> chunk(2, dim=-1)
            q_interleaved = q_raw.view(bsz, seq_len, self.num_heads, self.head_dim * 2)
            q_states, gate = torch.chunk(q_interleaved, 2, dim=-1)
            gate = gate.reshape(bsz, seq_len, self.num_heads * self.head_dim)
        else:
            q_states = q_raw.view(bsz, seq_len, self.num_heads, self.head_dim)
            gate = None

        q_states = self.q_norm(q_states).transpose(1, 2)  # [B, n_q, T, d_h]

        if pass_idx == 0:
            # K, V projections are strictly frozen and run ONLY on pass t=0
            k_states = self.k_norm(
                self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            ).transpose(1, 2)
            v_states = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q_states, k_states = apply_partial_rotary_pos_emb(q_states, k_states, cos, sin)
            k_all, v_all = cache.update_full_kv(self.layer_idx, k_states, v_states)
        else:
            # Pass t>=1: skip k_proj and v_proj (-2.16 MB/tok); reuse t=0 KV cache read-only (+0 B)
            q_states, _ = apply_partial_rotary_pos_emb(q_states, None, cos, sin)
            k_all, v_all = cache.get_full_kv(self.layer_idx)
            k_all = k_all.detach()
            v_all = v_all.detach()

        # Backend split contract (v2.0.4):
        # - sm_80+ CUDA (L4/A100/H100): FlashAttention-2 (RoPE already applied -> position_ids=None, bottom-right causal)
        # - sm_75 CUDA (Tesla T4): Split-KV Triton for M=1 decode, SDPA otherwise
        # - CPU / fallback: exact PyTorch SDPA
        kv_len = k_all.shape[2]
        use_fa2 = (
            _HAS_FLASH_ATTN
            and q_states.is_cuda
            and torch.cuda.get_device_capability(q_states.device)[0] >= 8
            and q_states.dtype in (torch.float16, torch.bfloat16)
        )
        if use_fa2:
            # flash_attn_func expects [B, T, H, D]; supports GQA natively and bottom-right causal alignment
            q_fa = q_states.transpose(1, 2).contiguous()
            k_fa = k_all.transpose(1, 2).contiguous()
            v_fa = v_all.transpose(1, 2).contiguous()
            attn_out = _flash_attn_func(q_fa, k_fa, v_fa, causal=(seq_len > 1))
            attn_out = attn_out.reshape(bsz, seq_len, self.num_heads * self.head_dim)
        elif (
            q_states.is_cuda
            and torch.cuda.get_device_capability(q_states.device)[0] == 7
            and seq_len == 1
        ):
            from hl2c_adapter.runtime.triton_splitkv_sm75 import attention_sm75_splitkv_or_sdpa

            attn_out = attention_sm75_splitkv_or_sdpa(q_states, k_all, v_all, prefer_triton=True)
            attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.num_heads * self.head_dim)
        else:
            k_exp = _repeat_kv(k_all, self.num_kv_groups)
            v_exp = _repeat_kv(v_all, self.num_kv_groups)
            if seq_len == 1:
                if q_states.is_cuda and hasattr(torch.nn, "attention"):
                    # Avoid PyTorch cuDNN SDPA per-kv_len heuristic rebuild stall (~350ms/tok on Hopper)
                    from torch.nn.attention import SDPBackend, sdpa_kernel
                    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                        attn_out = F.scaled_dot_product_attention(q_states, k_exp, v_exp, is_causal=False)
                else:
                    attn_out = F.scaled_dot_product_attention(q_states, k_exp, v_exp, is_causal=False)
            else:
                prefix_len = kv_len - seq_len
                mask = torch.zeros((seq_len, kv_len), device=q_states.device, dtype=torch.bool)
                causal_tri = torch.triu(
                    torch.ones((seq_len, seq_len), device=q_states.device, dtype=torch.bool), diagonal=1
                )
                mask[:, prefix_len:] = causal_tri
                attn_bias = torch.zeros((1, 1, seq_len, kv_len), device=q_states.device, dtype=q_states.dtype)
                attn_bias.masked_fill_(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
                attn_out = F.scaled_dot_product_attention(q_states, k_exp, v_exp, attn_mask=attn_bias)
            attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.num_heads * self.head_dim)
        if gate is not None:
            attn_out = attn_out * torch.sigmoid(gate)

        out = self.o_proj(attn_out)
        if l_pass >= 1 and lora_hooks and "o_proj" in lora_hooks:
            out = out + lora_hooks["o_proj"](attn_out, l_pass)
        return out


class Qwen3_5GatedDeltaNet(nn.Module):
    """Exact Qwen3_5GatedDeltaNet with offline-split Q/KV, width-4 FP32 conv_state, and exact t>=1 reuse."""

    def __init__(self, config: Qwen35TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.num_v_heads = config.linear_num_value_heads
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = config.linear_key_dim
        self.val_dim = config.linear_value_dim
        self.conv_dim = config.linear_conv_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.head_repeat = self.num_v_heads // self.num_k_heads

        # BUG-04 & Mandatory Contract #3: offline-split in_proj_q / in_proj_kv before W4 packing
        self.in_proj_q = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.in_proj_kv = nn.Linear(self.hidden_size, self.key_dim + self.val_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.val_dim, bias=False)
        # BUG-04: in_proj_a and in_proj_b (N=16) are tagged FP16-locked (never W4 group-128)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a._hl2c_keep_fp16 = True  # type: ignore[attr-defined]
        self.in_proj_b._hl2c_keep_fp16 = True  # type: ignore[attr-defined]

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.norm = Qwen3_5RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.val_dim, self.hidden_size, bias=False)

    @torch.no_grad()
    def load_from_fused_qkv_weight(self, fused_weight: torch.Tensor) -> None:
        """Offline-split model.layers.i.linear_attn.in_proj_qkv.weight [conv_dim, D]."""
        if fused_weight.shape != (self.conv_dim, self.hidden_size):
            raise ValueError(f"Expected fused qkv shape {(self.conv_dim, self.hidden_size)}, got {tuple(fused_weight.shape)}")
        self.in_proj_q.weight.copy_(fused_weight[: self.key_dim, :])
        self.in_proj_kv.weight.copy_(fused_weight[self.key_dim :, :])

    def _init_states_if_missing(self, cache: HybridKVCache, bsz: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.layer_idx not in cache.recurrent_state:
            cache.recurrent_state[self.layer_idx] = torch.zeros(
                (bsz, self.num_v_heads, self.head_k_dim, self.head_v_dim),
                device=device,
                dtype=torch.float32,
            )
        if self.layer_idx not in cache.conv_state:
            cache.conv_state[self.layer_idx] = torch.zeros(
                (bsz, self.conv_dim, self.conv_kernel_size),
                device=device,
                dtype=torch.float32,
            )
        return cache.recurrent_state[self.layer_idx], cache.conv_state[self.layer_idx]

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: HybridKVCache,
        pass_idx: int = 0,
        lora_hooks: Optional[Dict[str, Callable[[torch.Tensor, int], torch.Tensor]]] = None,
        record_pass0_snapshot: bool = False,
        lora_pass_idx: Optional[int] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        dtype = hidden_states.dtype
        scale = self.head_k_dim ** -0.5
        l_pass = pass_idx if lora_pass_idx is None else lora_pass_idx

        s_prev, conv_state = self._init_states_if_missing(cache, bsz, device)
        conv_w = self.conv1d.weight.float()  # [conv_dim, 1, 4], k=0 oldest (j-3), k=3 current (j)
        z = self.in_proj_z(hidden_states).view(bsz, seq_len, self.num_v_heads, self.head_v_dim)

        if pass_idx == 0:
            q_raw = self.in_proj_q(hidden_states).transpose(1, 2).float()      # [B, key_dim, T]
            kv_raw = self.in_proj_kv(hidden_states).transpose(1, 2).float()    # [B, key_dim+val_dim, T]
            mixed_qkv = torch.cat([q_raw, kv_raw], dim=1)                      # [B, conv_dim, T]

            # Exact 4-tap causal conv1d using trailing 3 taps of conv_state (width-4 FP32)
            prev3 = conv_state[:, :, 1:].float()                               # [B, conv_dim, 3] = [j-3, j-2, j-1]
            q_raw_prev3 = prev3[:, : self.key_dim, :].detach()
            conv_in = torch.cat([prev3, mixed_qkv], dim=-1)                    # [B, conv_dim, T + 3]
            conv_out = F.conv1d(conv_in, conv_w, bias=None, padding=0, groups=self.conv_dim)
            conv_out = F.silu(conv_out)

            # Update width-4 FP32 conv_state in cache: always retains last 4 raw inputs [j-3, j-2, j-1, j]
            new_conv_state = conv_in[:, :, -self.conv_kernel_size :].detach().contiguous()
            cache.conv_state[self.layer_idx] = new_conv_state

            q_c, k_c, v_c = torch.split(conv_out, [self.key_dim, self.key_dim, self.val_dim], dim=1)
            q = q_c.transpose(1, 2).reshape(bsz, seq_len, self.num_k_heads, self.head_k_dim).transpose(1, 2)
            k = k_c.transpose(1, 2).reshape(bsz, seq_len, self.num_k_heads, self.head_k_dim).transpose(1, 2)
            v = v_c.transpose(1, 2).reshape(bsz, seq_len, self.num_v_heads, self.head_v_dim).transpose(1, 2)

            if self.head_repeat > 1:
                q = q.repeat_interleave(self.head_repeat, dim=1)
                k = k.repeat_interleave(self.head_repeat, dim=1)

            # Single L2Norm + single 1/sqrt(d_k) scaling delegated via _run_deltanet_chunk_or_ref
            k_norm = l2norm(k, dim=-1)

            a = self.in_proj_a(hidden_states).float()  # [B, T, H_v]
            b = self.in_proj_b(hidden_states).float()  # [B, T, H_v]
            g = (-torch.exp(self.A_log.float()) * F.softplus(a + self.dt_bias.float())).transpose(1, 2)  # [B, H_v, T]
            beta = torch.sigmoid(b).transpose(1, 2)  # [B, H_v, T]

            if record_pass0_snapshot:
                cache.pass0_dn_snapshot[self.layer_idx] = Pass0DeltaNetSnapshot(
                    q_raw_prev3=q_raw_prev3,
                    q_raw_chunk=q_raw.detach(),
                    k_silu=k.detach(),
                    k_norm=k_norm.detach(),
                    v_fp32=v.detach(),
                    g_fp32=g.detach(),
                    beta_fp32=beta.detach(),
                    s_prev_fp32=s_prev.detach(),
                )

            core_out, s_new = _run_deltanet_chunk_or_ref(
                q, k, v, g, beta, s_prev, read_only=False
            )
            cache.recurrent_state[self.layer_idx] = s_new.detach()
        else:
            # Pass t>=1: Read-Only State Reuse (+0 B). Skips in_proj_kv, in_proj_a, in_proj_b completely.
            q1_raw = self.in_proj_q(hidden_states).transpose(1, 2).float()  # [B, key_dim, T]
            w_q = conv_w[: self.key_dim, 0, :]                              # [key_dim, 4]

            if seq_len == 1 and self.layer_idx not in cache.pass0_dn_snapshot:
                # Decode (M=1, t>=1): read 3 pre-j taps conv_state[:, :key_dim, 0:3] after t=0's shift
                pre_taps = conv_state[:, : self.key_dim, 0:3].float().detach()  # [B, key_dim, 3]
                q1_conv = (
                    w_q[:, 0].view(1, -1, 1) * pre_taps[:, :, 0:1]
                    + w_q[:, 1].view(1, -1, 1) * pre_taps[:, :, 1:2]
                    + w_q[:, 2].view(1, -1, 1) * pre_taps[:, :, 2:3]
                    + w_q[:, 3].view(1, -1, 1) * q1_raw
                )
                q1_silu = F.silu(q1_conv).transpose(1, 2).reshape(bsz, 1, self.num_k_heads, self.head_k_dim).transpose(1, 2)
                if self.head_repeat > 1:
                    q1_silu = q1_silu.repeat_interleave(self.head_repeat, dim=1)
                q1_scaled = l2norm(q1_silu, dim=-1) * scale  # [B, H_v, 1, d_k]
                # Read-only lookup into S^(0) (+0 B, zero state write-back)
                s_cur = s_prev.detach()
                core_out = (s_cur * q1_scaled[:, :, 0, :].unsqueeze(-1)).sum(dim=-2).unsqueeze(2)
            else:
                # Parallel Chunk Training / Prefill (t>=1): exact 3-tap cross-chunk carry-over + stop_gradient
                snap = cache.pass0_dn_snapshot[self.layer_idx]
                q0_padded = torch.cat([snap.q_raw_prev3, snap.q_raw_chunk], dim=-1)  # [B, key_dim, T + 3]
                q1_conv = (
                    w_q[:, 0].view(1, -1, 1) * q0_padded[:, :, 0:seq_len]
                    + w_q[:, 1].view(1, -1, 1) * q0_padded[:, :, 1 : seq_len + 1]
                    + w_q[:, 2].view(1, -1, 1) * q0_padded[:, :, 2 : seq_len + 2]
                    + w_q[:, 3].view(1, -1, 1) * q1_raw
                )
                q1_silu = F.silu(q1_conv).transpose(1, 2).reshape(bsz, seq_len, self.num_k_heads, self.head_k_dim).transpose(1, 2)
                if self.head_repeat > 1:
                    q1_silu = q1_silu.repeat_interleave(self.head_repeat, dim=1)
                core_out, _ = _run_deltanet_chunk_or_ref(
                    q1_silu,
                    snap.k_silu,
                    snap.v_fp32,
                    snap.g_fp32,
                    snap.beta_fp32,
                    snap.s_prev_fp32,
                    read_only=True,
                )

        # core_out: [B, H_v, T, d_v] -> [B, T, H_v, d_v]; BUG-06: single RMSNormGated call (internal SiLU)
        core_out = core_out.transpose(1, 2).contiguous()
        gated = self.norm(core_out, z).reshape(bsz, seq_len, self.val_dim).to(dtype)

        out = self.out_proj(gated)
        if l_pass >= 1 and lora_hooks and "out_proj" in lora_hooks:
            out = out + lora_hooks["out_proj"](gated, l_pass)
        return out


class Qwen3_5MLP(nn.Module):
    """SwiGLU FFN with optional Pass-Gated LoRA hooks on gate_proj, up_proj, down_proj."""

    def __init__(self, config: Qwen35TextConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        pass_idx: int = 0,
        lora_hooks: Optional[Dict[str, Callable[[torch.Tensor, int], torch.Tensor]]] = None,
    ) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if pass_idx >= 1 and lora_hooks:
            if "gate_proj" in lora_hooks:
                gate = gate + lora_hooks["gate_proj"](x, pass_idx)
            if "up_proj" in lora_hooks:
                up = up + lora_hooks["up_proj"](x, pass_idx)
        act = F.silu(gate) * up
        out = self.down_proj(act)
        if pass_idx >= 1 and lora_hooks and "down_proj" in lora_hooks:
            out = out + lora_hooks["down_proj"](act, pass_idx)
        return out


class Qwen3_5DecoderLayer(nn.Module):
    """Single decoder layer (either Qwen3_5GatedDeltaNet or Qwen3_5Attention) + optional Layer #19 hook."""

    def __init__(self, config: Qwen35TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if self.layer_type == "full_attention":
            self.self_attn = Qwen3_5Attention(config, layer_idx)
            self.linear_attn = None
        else:
            self.self_attn = None
            self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_idx)
        self.mlp = Qwen3_5MLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: HybridKVCache,
        pass_idx: int = 0,
        lora_hooks: Optional[Dict[str, Callable[[torch.Tensor, int], torch.Tensor]]] = None,
        post_mixer_hook: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        record_pass0_snapshot: bool = False,
        lora_pass_idx: Optional[int] = None,
    ) -> torch.Tensor:
        l_pass = pass_idx if lora_pass_idx is None else lora_pass_idx
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        if self.self_attn is not None:
            mixer_out = self.self_attn(
                normed, cos, sin, cache, pass_idx=pass_idx, lora_hooks=lora_hooks, lora_pass_idx=l_pass
            )
        else:
            assert self.linear_attn is not None
            mixer_out = self.linear_attn(
                normed,
                cache,
                pass_idx=pass_idx,
                lora_hooks=lora_hooks,
                record_pass0_snapshot=record_pass0_snapshot,
                lora_pass_idx=l_pass,
            )
        hidden_states = residual + mixer_out

        # Eq. (3): CrossAttn_DAG attaches solely after Layer #19 token mixer, before FFN
        if post_mixer_hook is not None:
            hidden_states = post_mixer_hook(hidden_states)

        residual = hidden_states
        hidden_states = residual + self.mlp(
            self.post_attention_layernorm(hidden_states), pass_idx=l_pass, lora_hooks=lora_hooks
        )
        return hidden_states


class Qwen3_5TextBackbone(nn.Module):
    """100% Frozen Qwen/Qwen3.5-2B text-only LM (1,881,825,088 params; visual.* & mtp.* stripped)."""

    def __init__(self, config: Qwen35TextConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3_5RotaryEmbedding(
            head_dim=config.head_dim,
            partial_rotary_factor=config.partial_rotary_factor,
            base=config.rope_theta,
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def freeze_backbone(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)

    def count_unique_parameters(self) -> int:
        seen = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total

    @torch.no_grad()
    def load_from_hf_state_dict(self, state_dict: Dict[str, torch.Tensor], strict: bool = True) -> Dict[str, int]:
        """Load Qwen/Qwen3.5-2B safetensors state dict, stripping visual.* and mtp.* and splitting in_proj_qkv."""
        stripped_visual = 0
        stripped_mtp = 0
        remapped: Dict[str, torch.Tensor] = {}

        for k, v in state_dict.items():
            if k.startswith("model.visual.") or k.startswith("visual."):
                stripped_visual += v.numel()
                continue
            if k.startswith("mtp.") or k.startswith("model.mtp."):
                stripped_mtp += v.numel()
                continue
            # Strip model.language_model. or model. prefix from ConditionalGeneration / CausalLM checkpoints
            clean_k = k
            for prefix in ("model.language_model.", "language_model.", "model."):
                if clean_k.startswith(prefix):
                    clean_k = clean_k[len(prefix) :]
                    break
            if clean_k == "lm_head.weight" and self.config.tie_word_embeddings:
                continue
            if clean_k.endswith(".linear_attn.in_proj_qkv.weight"):
                base = clean_k[: -len("in_proj_qkv.weight")]
                remapped[base + "in_proj_q.weight"] = v[: self.config.linear_key_dim, :]
                remapped[base + "in_proj_kv.weight"] = v[self.config.linear_key_dim :, :]
            else:
                remapped[clean_k] = v

        missing, unexpected = self.load_state_dict(remapped, strict=False)
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
            missing = [m for m in missing if m != "lm_head.weight"]
        if strict and (missing or unexpected):
            raise RuntimeError(f"State dict mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}")
        return {
            "stripped_visual_params": stripped_visual,
            "stripped_mtp_params": stripped_mtp,
            "loaded_unique_params": self.count_unique_parameters(),
        }
