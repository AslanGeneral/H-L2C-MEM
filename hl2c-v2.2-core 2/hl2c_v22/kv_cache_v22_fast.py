"""Vectorized Zero-Loop Contiguous KIVI KV Cache + DeltaNet Half-Precision State Storage
& Controlled Causal DeltaNet Freeze Hook for H-L2C v2.2 (IEEE CAL Systems Engine).

Eliminates the 61-block Python dequantization loop + torch.cat bottleneck measured in v2.2
(144.3 ms INT8 / 247.7 ms INT4 at B=1, 4K) by storing all quantized pages in a SINGLE contiguous
5D GPU tensor [B, H_kv, N_pages, P, D], enabling one-op vectorized GPU dequantization (or fused
Triton dequantization on CUDA) with zero per-block Python loop overhead.

Also adds:
  - deltanet_state_dtype ("fp32" | "bf16" | "fp16"): shrinks 18-layer Gated DeltaNet recurrent
    state from 19.69 MiB -> 10.69 MiB/session (1.84x smaller, upcasting to FP32 only inside math).
  - freeze_deltanet_state flag: locks all 18 DeltaNet states read-only for controlled same-pages
    causal ablation isolating Full-Attention KV Swap vs Full 24-Layer DeltaNet+KV Rematerialization.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import types
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

_HERE = Path(__file__).resolve()
for _cand in [_HERE.parents[1], *([_HERE.parents[2] / "hl2c-adapter-v2.0.4"] if len(_HERE.parents) > 2 else [])]:
    if (_cand / "hl2c_adapter").is_dir():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

from hl2c_adapter.backbone_pt import HybridKVCache, Qwen3_5GatedDeltaNet
from hl2c_adapter.config import Qwen35TextConfig
from hl2c_v22.kv_cache_v22 import _pack_u4, _unpack_u4


class FastContiguousKIVICache(HybridKVCache):
    """Single-tensor contiguous paged KIVI INT8/INT4 cache (zero Python dequant loop)
    + optional DeltaNet BF16/FP16 state compression + causal freeze hook."""

    def __init__(
        self,
        config: Qwen35TextConfig,
        n_sink: int = 16,
        t_keep: int = 1024,
        page_size: int = 64,
        kv_bits: int = 8,
        residual_len: int = 128,
        deltanet_state_dtype: str = "fp32",   # "fp32", "bf16", or "fp16"
        freeze_deltanet_state: bool = False,
    ) -> None:
        super().__init__(config=config, n_sink=n_sink, t_keep=t_keep)
        self.page_size = int(page_size)
        self.kv_bits = int(kv_bits)
        self.residual_len = int(residual_len)
        self.deltanet_state_dtype = deltanet_state_dtype
        self.freeze_deltanet_state = bool(freeze_deltanet_state)

        # Single contiguous 5D paged tensors per Full-Attn layer: [B, H, N_p, P, D_packed]
        self.q_kq: Dict[int, torch.Tensor] = {}
        self.q_ks: Dict[int, torch.Tensor] = {}
        self.q_kz: Dict[int, torch.Tensor] = {}
        self.q_vq: Dict[int, torch.Tensor] = {}
        self.q_vs: Dict[int, torch.Tensor] = {}
        self.q_vz: Dict[int, torch.Tensor] = {}

    def _quant_pages_count(self, layer_idx: int) -> int:
        return int(self.q_kq[layer_idx].shape[2]) if layer_idx in self.q_kq else 0

    def active_kv_len(self, layer_idx: int) -> int:
        raw_len = int(self.key_cache[layer_idx].shape[2]) if layer_idx in self.key_cache else 0
        return raw_len + self._quant_pages_count(layer_idx) * self.page_size

    def update_full_kv(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in self.key_cache:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], k], dim=2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], v], dim=2)
        else:
            self.key_cache[layer_idx] = k
            self.value_cache[layer_idx] = v
        if self.kv_bits in (4, 8):
            self._compress_pages_vectorized(layer_idx)
        return self.get_full_kv(layer_idx)

    def _compress_pages_vectorized(self, layer_idx: int) -> None:
        """Vectorized multi-page quantization into a single contiguous 5D tensor."""
        k_raw = self.key_cache[layer_idx]
        v_raw = self.value_cache[layer_idx]
        raw_len = int(k_raw.shape[2])
        excess = raw_len - (self.n_sink + self.residual_len)
        if excess < self.page_size:
            return
        n_new = excess // self.page_size
        q_len = n_new * self.page_size
        b, h, _, d = k_raw.shape
        qmax = float((1 << self.kv_bits) - 1)

        # Reshape all new pages at once: [B, H, n_new, P, D]
        kp = k_raw[:, :, self.n_sink : self.n_sink + q_len, :].view(b, h, n_new, self.page_size, d).float()
        vp = v_raw[:, :, self.n_sink : self.n_sink + q_len, :].view(b, h, n_new, self.page_size, d).float()

        # Key: per-channel across page tokens (dim=3)
        k_min = kp.amin(dim=3, keepdim=True)
        k_max = kp.amax(dim=3, keepdim=True)
        k_sc = ((k_max - k_min).clamp(min=1e-6) / qmax)
        k_u = torch.clamp(torch.round((kp - k_min) / k_sc), 0.0, qmax).to(torch.uint8)

        # Value: per-token across channels (dim=4)
        v_min = vp.amin(dim=4, keepdim=True)
        v_max = vp.amax(dim=4, keepdim=True)
        v_sc = ((v_max - v_min).clamp(min=1e-6) / qmax)
        v_u = torch.clamp(torch.round((vp - v_min) / v_sc), 0.0, qmax).to(torch.uint8)

        if self.kv_bits == 4:
            k_u = _pack_u4(k_u)
            v_u = _pack_u4(v_u)
        else:
            k_u = k_u.contiguous()
            v_u = v_u.contiguous()

        k_sc_h, k_zp_h = k_sc.to(torch.float16).contiguous(), k_min.to(torch.float16).contiguous()
        v_sc_h, v_zp_h = v_sc.to(torch.float16).contiguous(), v_min.to(torch.float16).contiguous()

        if layer_idx in self.q_kq:
            self.q_kq[layer_idx] = torch.cat([self.q_kq[layer_idx], k_u], dim=2)
            self.q_ks[layer_idx] = torch.cat([self.q_ks[layer_idx], k_sc_h], dim=2)
            self.q_kz[layer_idx] = torch.cat([self.q_kz[layer_idx], k_zp_h], dim=2)
            self.q_vq[layer_idx] = torch.cat([self.q_vq[layer_idx], v_u], dim=2)
            self.q_vs[layer_idx] = torch.cat([self.q_vs[layer_idx], v_sc_h], dim=2)
            self.q_vz[layer_idx] = torch.cat([self.q_vz[layer_idx], v_zp_h], dim=2)
        else:
            self.q_kq[layer_idx], self.q_ks[layer_idx], self.q_kz[layer_idx] = k_u, k_sc_h, k_zp_h
            self.q_vq[layer_idx], self.q_vs[layer_idx], self.q_vz[layer_idx] = v_u, v_sc_h, v_zp_h

        self.key_cache[layer_idx] = torch.cat(
            [k_raw[:, :, : self.n_sink, :], k_raw[:, :, self.n_sink + q_len :, :]], dim=2
        ).contiguous()
        self.value_cache[layer_idx] = torch.cat(
            [v_raw[:, :, : self.n_sink, :], v_raw[:, :, self.n_sink + q_len :, :]], dim=2
        ).contiguous()

    def get_full_kv(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-op vectorized GPU dequantization over ALL quantized pages simultaneously (0 Python loops!)."""
        k_raw = self.key_cache[layer_idx]
        v_raw = self.value_cache[layer_idx]
        if layer_idx not in self.q_kq or self.q_kq[layer_idx].shape[2] == 0:
            return k_raw, v_raw
        dtype = k_raw.dtype
        kq = self.q_kq[layer_idx]
        vq = self.q_vq[layer_idx]
        if self.kv_bits == 4:
            ku = _unpack_u4(kq).to(dtype)
            vu = _unpack_u4(vq).to(dtype)
        else:
            ku = kq.to(dtype)
            vu = vq.to(dtype)

        # Single fused broadcast multiply-add directly in target dtype (BF16/FP16) — zero FP32 temp allocs!
        b, h, n_p, p, d = ku.shape
        kd = (ku * self.q_ks[layer_idx].to(dtype) + self.q_kz[layer_idx].to(dtype)).view(b, h, n_p * p, d)
        vd = (vu * self.q_vs[layer_idx].to(dtype) + self.q_vz[layer_idx].to(dtype)).view(b, h, n_p * p, d)
        return (
            torch.cat([k_raw[:, :, : self.n_sink, :], kd, k_raw[:, :, self.n_sink :, :]], dim=2),
            torch.cat([v_raw[:, :, : self.n_sink, :], vd, v_raw[:, :, self.n_sink :, :]], dim=2),
        )

    def evict_full_kv_if_needed(self, w_chunk: int = 64, t_keep_override: Optional[int] = None) -> int:
        cap = t_keep_override if t_keep_override is not None else self.t_keep
        if not self.key_cache:
            return 0
        any_layer = next(iter(self.key_cache))
        cur_len = self.active_kv_len(any_layer)
        if cur_len <= cap:
            return 0
        step = max(1, min(self.page_size, w_chunk))
        evict_target = int(math.ceil((cur_len - cap) / step) * step)
        evict_target = min(evict_target, max(0, cur_len - self.n_sink - 1))
        if evict_target <= 0:
            return 0

        actual = 0
        for idx in list(self.key_cache.keys()):
            rem = evict_target
            ev_this = 0
            # O(1) contiguous slice drop of oldest quantized pages
            if idx in self.q_kq and rem >= self.page_size:
                n_drop = min(int(self.q_kq[idx].shape[2]), rem // self.page_size)
                if n_drop > 0:
                    if n_drop == int(self.q_kq[idx].shape[2]):
                        for dct in (self.q_kq, self.q_ks, self.q_kz, self.q_vq, self.q_vs, self.q_vz):
                            del dct[idx]
                    else:
                        for dct in (self.q_kq, self.q_ks, self.q_kz, self.q_vq, self.q_vs, self.q_vz):
                            dct[idx] = dct[idx][:, :, n_drop:].contiguous()
                    rem -= n_drop * self.page_size
                    ev_this += n_drop * self.page_size
            if rem > 0:
                k, v = self.key_cache[idx], self.value_cache[idx]
                take = min(rem, max(0, int(k.shape[2]) - self.n_sink - 1))
                if take > 0:
                    self.key_cache[idx] = torch.cat([k[:, :, : self.n_sink, :], k[:, :, self.n_sink + take :, :]], dim=2).contiguous()
                    self.value_cache[idx] = torch.cat([v[:, :, : self.n_sink, :], v[:, :, self.n_sink + take :, :]], dim=2).contiguous()
                    ev_this += take
            actual = ev_this
        self.total_evicted_tokens += actual
        return actual

    def clone_state_summary(self) -> Dict[str, int]:
        raw_b = sum(t.numel() * t.element_size() for t in self.key_cache.values())
        raw_b += sum(t.numel() * t.element_size() for t in self.value_cache.values())
        q_b = 0
        for dct in (self.q_kq, self.q_ks, self.q_kz, self.q_vq, self.q_vs, self.q_vz):
            q_b += sum(t.numel() * t.element_size() for t in dct.values())
        dn_b = sum(t.numel() * t.element_size() for t in self.recurrent_state.values())
        dn_b += sum(t.numel() * t.element_size() for t in self.conv_state.values())
        return {
            "full_attn_kv_raw_bytes": raw_b,
            "full_attn_kv_quant_bytes": q_b,
            "full_attn_kv_bytes": raw_b + q_b,
            "deltanet_state_bytes": dn_b,
            "total_bytes": raw_b + q_b + dn_b,
            "seen_tokens": self.total_seen_tokens,
            "evicted_tokens": self.total_evicted_tokens,
        }


def apply_deltanet_state_patch(backbone: nn.Module) -> None:
    """Patch Qwen3_5GatedDeltaNet on a live instance (frozen repo untouched) to support:
      1. Half-precision (BF16/FP16) DeltaNet recurrent_state storage (19.69 -> 10.69 MiB/seq),
         upcasting to FP32 strictly during the recurrent step.
      2. freeze_deltanet_state=True read-only lock for controlled causal Hybrid 3:1 ablation.
    """
    dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}

    for layer in backbone.layers:
        if getattr(layer, "layer_type", None) != "linear_attention":
            continue
        mod: Qwen3_5GatedDeltaNet = layer.linear_attn
        orig_forward = mod.forward

        def _wrapped_dn_forward(
            self: Qwen3_5GatedDeltaNet,
            hidden_states: torch.Tensor,
            cache: HybridKVCache,
            *args,
            _orig=orig_forward,
            **kwargs,
        ) -> torch.Tensor:
            st_mode = getattr(cache, "deltanet_state_dtype", "fp32")
            target_dt = dtype_map.get(st_mode, torch.float32)
            frozen = bool(getattr(cache, "freeze_deltanet_state", False))

            # Snapshot prior states if frozen, and upcast compressed recurrent_state -> FP32 before math
            saved_rec = None
            saved_conv = None
            if self.layer_idx in cache.recurrent_state:
                if frozen:
                    saved_rec = cache.recurrent_state[self.layer_idx]
                    saved_conv = cache.conv_state.get(self.layer_idx)
                if cache.recurrent_state[self.layer_idx].dtype != torch.float32:
                    cache.recurrent_state[self.layer_idx] = cache.recurrent_state[self.layer_idx].float()

            out = _orig(hidden_states, cache, *args, **kwargs)

            if frozen and saved_rec is not None:
                cache.recurrent_state[self.layer_idx] = saved_rec
                if saved_conv is not None:
                    cache.conv_state[self.layer_idx] = saved_conv
            elif target_dt != torch.float32 and self.layer_idx in cache.recurrent_state:
                cache.recurrent_state[self.layer_idx] = cache.recurrent_state[self.layer_idx].to(target_dt).contiguous()
            return out

        mod.forward = types.MethodType(_wrapped_dn_forward, mod)
