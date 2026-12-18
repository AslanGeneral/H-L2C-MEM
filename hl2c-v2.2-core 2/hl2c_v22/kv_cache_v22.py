"""H-L2C v2.2 KV-Cache Savings Engine: KIVI INT8/INT4 KV, Smooth Page Eviction,
Pre-RoPE Paged KV Offloading (ShadowKV/Quest-style), and Fair SDPA Kernel Patch.

Isolated under hl2c-v2.2/ (does not modify frozen hl2c-adapter-v2.0.4/).
Addresses four verified bottlenecks from the v2.1 forensic audit:
  1. Hopper kv_len > 4096 dense-mask cuDNN SDPA prefill cliff (12.29x slowdown in backbone_pt.py:471-480).
  2. 512-token decode eviction cliff (evict_len = max(overflow, 512) dropping 49.9% window on token #1).
  3. Unquantized BF16 KV (12 KiB/tok -> 6.1 KiB/tok KIVI INT8 or 3.2 KiB/tok KIVI INT4 with 128-tok BF16 residual).
  4. Re-prefill overhead on in-session evicted pages via Pre-RoPE 64-token KV page offload to CPU DRAM
     with Center-Radius [c_P, r_P] GPU key bounding boxes (solving U-NSCA Paradox 1 RoPE non-unifiability).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve()
for _cand in [_HERE.parents[1], *([_HERE.parents[2] / "hl2c-adapter-v2.0.4"] if len(_HERE.parents) > 2 else [])]:
    if (_cand / "hl2c_adapter").is_dir():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

from hl2c_adapter.backbone_pt import (
    HybridKVCache,
    Qwen3_5Attention,
    _repeat_kv,
    apply_partial_rotary_pos_emb,
)
from hl2c_adapter.config import Qwen35TextConfig


@dataclass
class QuantizedKVBlock:
    """Asymmetric KIVI quantized KV block (per-channel Key, per-token Value)."""

    bits: int
    seq_len: int
    k_q: torch.Tensor        # uint8 packed (8-bit: [B, H, T, D]; 4-bit: [B, H, T, D//2])
    k_scale: torch.Tensor    # float16 [B, H, 1, D] (per-channel across tokens!)
    k_zp: torch.Tensor       # float16 [B, H, 1, D]
    v_q: torch.Tensor        # uint8 packed (8-bit: [B, H, T, D]; 4-bit: [B, H, T, D//2])
    v_scale: torch.Tensor    # float16 [B, H, T, 1] (per-token across channels!)
    v_zp: torch.Tensor       # float16 [B, H, T, 1]

    def nbytes(self) -> int:
        return (
            self.k_q.numel() * self.k_q.element_size()
            + self.k_scale.numel() * self.k_scale.element_size()
            + self.k_zp.numel() * self.k_zp.element_size()
            + self.v_q.numel() * self.v_q.element_size()
            + self.v_scale.numel() * self.v_scale.element_size()
            + self.v_zp.numel() * self.v_zp.element_size()
        )


def _pack_u4(q: torch.Tensor) -> torch.Tensor:
    """Pack uint8 values in [0..15] along last dim (even D) into uint8 [..., D//2]."""
    assert q.shape[-1] % 2 == 0
    lo = q[..., 0::2] & 0x0F
    hi = (q[..., 1::2] & 0x0F) << 4
    return (lo | hi).contiguous()


def _unpack_u4(packed: torch.Tensor) -> torch.Tensor:
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    out = torch.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=torch.uint8, device=packed.device)
    out[..., 0::2] = lo
    out[..., 1::2] = hi
    return out


def kivi_quantize_kv(k: torch.Tensor, v: torch.Tensor, bits: int = 8) -> QuantizedKVBlock:
    """KIVI asymmetric quantization: Key per-channel (dim=2), Value per-token (dim=3)."""
    assert bits in (4, 8), f"Supported bits are 4 or 8, got {bits}"
    qmax = float((1 << bits) - 1)
    kf = k.float()
    vf = v.float()

    # Key: per-channel across tokens (dim=2)
    k_min = kf.amin(dim=2, keepdim=True)
    k_max = kf.amax(dim=2, keepdim=True)
    k_scale = (k_max - k_min).clamp(min=1e-6) / qmax
    k_int = torch.clamp(torch.round((kf - k_min) / k_scale), 0.0, qmax).to(torch.uint8)

    # Value: per-token across channels (dim=3)
    v_min = vf.amin(dim=3, keepdim=True)
    v_max = vf.amax(dim=3, keepdim=True)
    v_scale = (v_max - v_min).clamp(min=1e-6) / qmax
    v_int = torch.clamp(torch.round((vf - v_min) / v_scale), 0.0, qmax).to(torch.uint8)

    if bits == 4:
        k_q = _pack_u4(k_int)
        v_q = _pack_u4(v_int)
    else:
        k_q = k_int.contiguous()
        v_q = v_int.contiguous()

    return QuantizedKVBlock(
        bits=bits,
        seq_len=int(k.shape[2]),
        k_q=k_q,
        k_scale=k_scale.to(torch.float16).contiguous(),
        k_zp=k_min.to(torch.float16).contiguous(),
        v_q=v_q,
        v_scale=v_scale.to(torch.float16).contiguous(),
        v_zp=v_min.to(torch.float16).contiguous(),
    )


def kivi_dequantize_kv(blk: QuantizedKVBlock, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    if blk.bits == 4:
        k_u = _unpack_u4(blk.k_q).to(torch.float32)
        v_u = _unpack_u4(blk.v_q).to(torch.float32)
    else:
        k_u = blk.k_q.to(torch.float32)
        v_u = blk.v_q.to(torch.float32)
    k = (k_u * blk.k_scale.float() + blk.k_zp.float()).to(dtype)
    v = (v_u * blk.v_scale.float() + blk.v_zp.float()).to(dtype)
    return k, v


@dataclass
class PreRoPEPageEntry:
    """Single 64-token evicted KV page offloaded to CPU RAM (Pre-RoPE K + V) with GPU Center-Radius summary."""

    page_id: int
    layer_idx: int
    start_pos: int
    seq_len: int
    # Stored on CPU RAM (0 bytes GPU VRAM!) in KIVI INT8 or BF16
    kv_block_cpu: QuantizedKVBlock
    # Tiny GPU-resident Center-Radius bounding box over Pre-RoPE K [B, H_kv, 2*D] for O(1) Quest scoring
    c_p: torch.Tensor   # [B, H_kv, D]
    r_p: torch.Tensor   # [B, H_kv, D]


class KIVIHybridKVCache(HybridKVCache):
    """Upgraded v2.2 HybridKVCache with:
      - Smooth page-granular eviction (page_size=64 instead of 512-token cliff)
      - Optional KIVI INT8 / INT4 quantized active KV window + BF16 sink & residual tail
      - Optional Pre-RoPE CPU page offloading for zero-reprefill in-session page recall
      - Optional BF16 DeltaNet state storage for idle session compression
    """

    def __init__(
        self,
        config: Qwen35TextConfig,
        n_sink: int = 16,
        t_keep: int = 1024,
        page_size: int = 64,
        kv_bits: int = 16,          # 16 = BF16/FP16, 8 = KIVI INT8, 4 = KIVI INT4
        residual_len: int = 128,    # Recent tail kept in full BF16 precision (KIVI rule)
        enable_prerope_offload: bool = False,
        deltanet_bf16_state: bool = False,
    ) -> None:
        super().__init__(config=config, n_sink=n_sink, t_keep=t_keep)
        self.page_size = int(page_size)
        self.kv_bits = int(kv_bits)
        self.residual_len = int(residual_len)
        self.enable_prerope_offload = bool(enable_prerope_offload)
        self.deltanet_bf16_state = bool(deltanet_bf16_state)

        # Quantized active KV blocks per Full-Attn layer (sits between n_sink and residual tail)
        self.quant_blocks: Dict[int, List[QuantizedKVBlock]] = {}
        # Pre-RoPE K buffer for active window (only allocated when enable_prerope_offload=True)
        self.prerope_k_cache: Dict[int, torch.Tensor] = {}
        # Offloaded CPU Pre-RoPE pages per Full-Attn layer
        self.offloaded_pages: Dict[int, List[PreRoPEPageEntry]] = {}
        self._next_page_id: Dict[int, int] = {}

    def _active_quant_len(self, layer_idx: int) -> int:
        return sum(b.seq_len for b in self.quant_blocks.get(layer_idx, []))

    def active_kv_len(self, layer_idx: int) -> int:
        raw_len = int(self.key_cache[layer_idx].shape[2]) if layer_idx in self.key_cache else 0
        return raw_len + self._active_quant_len(layer_idx)

    def update_full_kv_prerope(
        self,
        layer_idx: int,
        k_prerope: torch.Tensor,
        k_roped: torch.Tensor,
        v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update Full-Attn KV cache while optionally tracking Pre-RoPE K for CPU page offload."""
        if self.enable_prerope_offload:
            if layer_idx in self.prerope_k_cache:
                self.prerope_k_cache[layer_idx] = torch.cat([self.prerope_k_cache[layer_idx], k_prerope], dim=2)
            else:
                self.prerope_k_cache[layer_idx] = k_prerope
        return self.update_full_kv(layer_idx, k_roped, v)

    def update_full_kv(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in self.key_cache:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], k], dim=2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], v], dim=2)
        else:
            self.key_cache[layer_idx] = k
            self.value_cache[layer_idx] = v

        # Periodically quantize middle pages into KIVI blocks when kv_bits in (4, 8)
        if self.kv_bits in (4, 8):
            self._compress_residual_to_kivi(layer_idx)

        return self.get_full_kv(layer_idx)

    def _compress_residual_to_kivi(self, layer_idx: int) -> None:
        """Keep [0..n_sink) + last residual_len in BF16; quantize completed page_size blocks in between."""
        k_raw = self.key_cache[layer_idx]
        v_raw = self.value_cache[layer_idx]
        raw_len = int(k_raw.shape[2])
        min_keep_raw = self.n_sink + self.residual_len
        excess = raw_len - min_keep_raw
        if excess < self.page_size:
            return
        n_pages = excess // self.page_size
        q_len = n_pages * self.page_size
        mid_k = k_raw[:, :, self.n_sink : self.n_sink + q_len, :]
        mid_v = v_raw[:, :, self.n_sink : self.n_sink + q_len, :]
        blks = self.quant_blocks.setdefault(layer_idx, [])
        for p in range(n_pages):
            s = p * self.page_size
            e = s + self.page_size
            blks.append(kivi_quantize_kv(mid_k[:, :, s:e, :], mid_v[:, :, s:e, :], bits=self.kv_bits))
        self.key_cache[layer_idx] = torch.cat(
            [k_raw[:, :, : self.n_sink, :], k_raw[:, :, self.n_sink + q_len :, :]], dim=2
        ).contiguous()
        self.value_cache[layer_idx] = torch.cat(
            [v_raw[:, :, : self.n_sink, :], v_raw[:, :, self.n_sink + q_len :, :]], dim=2
        ).contiguous()

    def get_full_kv(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        k_raw = self.key_cache[layer_idx]
        v_raw = self.value_cache[layer_idx]
        blks = self.quant_blocks.get(layer_idx)
        if not blks:
            return k_raw, v_raw
        dtype = k_raw.dtype
        ks = [k_raw[:, :, : self.n_sink, :]]
        vs = [v_raw[:, :, : self.n_sink, :]]
        for blk in blks:
            kd, vd = kivi_dequantize_kv(blk, dtype=dtype)
            ks.append(kd)
            vs.append(vd)
        ks.append(k_raw[:, :, self.n_sink :, :])
        vs.append(v_raw[:, :, self.n_sink :, :])
        return torch.cat(ks, dim=2), torch.cat(vs, dim=2)

    def evict_full_kv_if_needed(self, w_chunk: int = 64, t_keep_override: Optional[int] = None) -> int:
        """Smooth page-granular eviction (default page_size=64, eliminating the 512-token cliff)."""
        cap = t_keep_override if t_keep_override is not None else self.t_keep
        if not self.key_cache:
            return 0
        any_layer = next(iter(self.key_cache))
        cur_len = self.active_kv_len(any_layer)
        if cur_len <= cap:
            return 0

        overflow = cur_len - cap
        # Smooth page-aligned eviction (round overflow up to multiple of page_size, NOT max(overflow, 512)!)
        step = max(1, min(self.page_size, w_chunk))
        evict_target = int(math.ceil(overflow / step) * step)
        max_evictable = max(0, cur_len - self.n_sink - 1)
        evict_target = min(evict_target, max_evictable)
        if evict_target <= 0:
            return 0

        actual_evicted = 0
        for idx in list(self.key_cache.keys()):
            rem = evict_target
            evicted_this = 0
            # 1. Evict oldest quantized KIVI blocks first (O(1) list pop!)
            blks = self.quant_blocks.get(idx, [])
            while blks and rem >= blks[0].seq_len:
                popped = blks.pop(0)
                rem -= popped.seq_len
                evicted_this += popped.seq_len
            # 2. If more must be evicted, evict from raw BF16 buffer past n_sink (and offload Pre-RoPE if enabled)
            if rem > 0:
                k = self.key_cache[idx]
                v = self.value_cache[idx]
                avail_raw = max(0, int(k.shape[2]) - self.n_sink - 1)
                take = min(rem, avail_raw)
                if take > 0:
                    if self.enable_prerope_offload and idx in self.prerope_k_cache:
                        kp = self.prerope_k_cache[idx]
                        if kp.shape[2] >= self.n_sink + take:
                            ev_kp = kp[:, :, self.n_sink : self.n_sink + take, :]
                            ev_v = v[:, :, self.n_sink : self.n_sink + take, :]
                            self._offload_prerope_slice(idx, ev_kp, ev_v)
                            self.prerope_k_cache[idx] = torch.cat(
                                [kp[:, :, : self.n_sink, :], kp[:, :, self.n_sink + take :, :]], dim=2
                            ).contiguous()
                    self.key_cache[idx] = torch.cat(
                        [k[:, :, : self.n_sink, :], k[:, :, self.n_sink + take :, :]], dim=2
                    ).contiguous()
                    self.value_cache[idx] = torch.cat(
                        [v[:, :, : self.n_sink, :], v[:, :, self.n_sink + take :, :]], dim=2
                    ).contiguous()
                    evicted_this += take
            actual_evicted = evicted_this

        self.total_evicted_tokens += actual_evicted
        return actual_evicted

    def _offload_prerope_slice(self, layer_idx: int, k_prerope: torch.Tensor, v: torch.Tensor) -> None:
        """Split evicted slice into page_size Pre-RoPE K/V pages on CPU with Center-Radius GPU summaries."""
        t = int(k_prerope.shape[2])
        pages = self.offloaded_pages.setdefault(layer_idx, [])
        pid = self._next_page_id.get(layer_idx, 0)
        for s in range(0, t, self.page_size):
            e = min(s + self.page_size, t)
            kp_sub = k_prerope[:, :, s:e, :]
            v_sub = v[:, :, s:e, :]
            # GPU Center-Radius bounding box over Pre-RoPE Keys: [B, H_kv, D]
            k_min = kp_sub.float().amin(dim=2)
            k_max = kp_sub.float().amax(dim=2)
            c_p = (0.5 * (k_max + k_min)).to(torch.float16).contiguous()
            r_p = (0.5 * (k_max - k_min)).to(torch.float16).contiguous()
            # Quantize to KIVI INT8 and move payload to CPU RAM (0 B GPU VRAM!)
            qblk_gpu = kivi_quantize_kv(kp_sub, v_sub, bits=8)
            qblk_cpu = QuantizedKVBlock(
                bits=qblk_gpu.bits,
                seq_len=qblk_gpu.seq_len,
                k_q=qblk_gpu.k_q.to("cpu", non_blocking=False),
                k_scale=qblk_gpu.k_scale.to("cpu", non_blocking=False),
                k_zp=qblk_gpu.k_zp.to("cpu", non_blocking=False),
                v_q=qblk_gpu.v_q.to("cpu", non_blocking=False),
                v_scale=qblk_gpu.v_scale.to("cpu", non_blocking=False),
                v_zp=qblk_gpu.v_zp.to("cpu", non_blocking=False),
            )
            pages.append(
                PreRoPEPageEntry(
                    page_id=pid,
                    layer_idx=layer_idx,
                    start_pos=self.total_evicted_tokens + s,
                    seq_len=e - s,
                    kv_block_cpu=qblk_cpu,
                    c_p=c_p,
                    r_p=r_p,
                )
            )
            pid += 1
        self._next_page_id[layer_idx] = pid

    @torch.no_grad()
    def recall_prerope_pages(
        self,
        layer_idx: int,
        q_prerope: torch.Tensor,   # [B, n_q, T_q, D]
        rotary_emb: Any,
        top_k_pages: int = 4,
        base_pos: int = 16,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Score CPU-offloaded Pre-RoPE pages via exact Center-Radius GPU GEMV, swap Top-K back, re-apply RoPE."""
        pages = self.offloaded_pages.get(layer_idx)
        if not pages or top_k_pages <= 0:
            return None
        dev = q_prerope.device
        dtype = q_prerope.dtype
        # Mean query across T_q and GQA group heads -> [B, H_kv, D]
        b, n_q, _, d = q_prerope.shape
        h_kv = pages[0].c_p.shape[1]
        n_rep = n_q // h_kv
        q_kv = q_prerope.float().mean(dim=2).view(b, h_kv, n_rep, d).mean(dim=2)  # [B, H_kv, D]

        c_stack = torch.stack([p.c_p.float() for p in pages], dim=2)  # [B, H_kv, N_p, D]
        r_stack = torch.stack([p.r_p.float() for p in pages], dim=2)  # [B, H_kv, N_p, D]
        # Exact Quest/ArkVale upper bound: <q, c_p> + <|q|, r_p>
        scores = (c_stack * q_kv.unsqueeze(2) + r_stack * q_kv.abs().unsqueeze(2)).sum(dim=-1).mean(dim=1)  # [B, N_p]
        k_sel = min(top_k_pages, len(pages))
        top_idx = sorted(scores[0].topk(k=k_sel).indices.tolist())

        ks_list, vs_list = [], []
        cur_pos = base_pos
        for pi in top_idx:
            blk_c = pages[pi].kv_block_cpu
            blk_g = QuantizedKVBlock(
                bits=blk_c.bits,
                seq_len=blk_c.seq_len,
                k_q=blk_c.k_q.to(dev),
                k_scale=blk_c.k_scale.to(dev),
                k_zp=blk_c.k_zp.to(dev),
                v_q=blk_c.v_q.to(dev),
                v_scale=blk_c.v_scale.to(dev),
                v_zp=blk_c.v_zp.to(dev),
            )
            k_pre, v_pg = kivi_dequantize_kv(blk_g, dtype=dtype)
            pos_ids = torch.arange(cur_pos, cur_pos + blk_c.seq_len, device=dev).unsqueeze(0)
            cos, sin = rotary_emb(pos_ids, dtype=dtype)
            _, k_rop = apply_partial_rotary_pos_emb(k_pre, k_pre, cos, sin)
            ks_list.append(k_rop)
            vs_list.append(v_pg)
            cur_pos += blk_c.seq_len
        return torch.cat(ks_list, dim=2), torch.cat(vs_list, dim=2)

    def clone_state_summary(self) -> Dict[str, int]:
        kv_raw_bytes = sum(t.numel() * t.element_size() for t in self.key_cache.values())
        kv_raw_bytes += sum(t.numel() * t.element_size() for t in self.value_cache.values())
        kv_quant_bytes = sum(b.nbytes() for blks in self.quant_blocks.values() for b in blks)
        gpu_bbox_bytes = sum(
            (p.c_p.numel() * p.c_p.element_size() + p.r_p.numel() * p.r_p.element_size())
            for plist in self.offloaded_pages.values()
            for p in plist
        )
        cpu_offload_bytes = sum(
            p.kv_block_cpu.nbytes() for plist in self.offloaded_pages.values() for p in plist
        )
        dn_bytes = sum(t.numel() * t.element_size() for t in self.recurrent_state.values())
        dn_bytes += sum(t.numel() * t.element_size() for t in self.conv_state.values())
        total_gpu_kv = kv_raw_bytes + kv_quant_bytes + gpu_bbox_bytes
        return {
            "full_attn_kv_raw_bytes": kv_raw_bytes,
            "full_attn_kv_quant_bytes": kv_quant_bytes,
            "full_attn_kv_bytes": total_gpu_kv,
            "cpu_offload_kv_bytes": cpu_offload_bytes,
            "deltanet_state_bytes": dn_bytes,
            "total_bytes": total_gpu_kv + dn_bytes,
            "seen_tokens": self.total_seen_tokens,
            "evicted_tokens": self.total_evicted_tokens,
        }


def apply_fair_sdpa_and_prerope_patch(backbone: nn.Module) -> None:
    """Monkey-patch Qwen3_5Attention.forward on a live model instance (without modifying frozen repo files!)
    to fix the Hopper kv_len>4096 dense-mask cuDNN SDPA bug AND support Pre-RoPE K capture when using
    KIVIHybridKVCache(enable_prerope_offload=True).
    """
    import types

    def _fair_attn_forward(
        self: Qwen3_5Attention,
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
            q_interleaved = q_raw.view(bsz, seq_len, self.num_heads, self.head_dim * 2)
            q_states, gate = torch.chunk(q_interleaved, 2, dim=-1)
            gate = gate.reshape(bsz, seq_len, self.num_heads * self.head_dim)
        else:
            q_states = q_raw.view(bsz, seq_len, self.num_heads, self.head_dim)
            gate = None

        q_prerope = self.q_norm(q_states).transpose(1, 2)  # [B, n_q, T, d_h]

        if pass_idx == 0:
            k_prerope = self.k_norm(
                self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            ).transpose(1, 2)
            v_states = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q_states, k_states = apply_partial_rotary_pos_emb(q_prerope, k_prerope, cos, sin)
            if isinstance(cache, KIVIHybridKVCache) and cache.enable_prerope_offload:
                k_all, v_all = cache.update_full_kv_prerope(self.layer_idx, k_prerope, k_states, v_states)
            else:
                k_all, v_all = cache.update_full_kv(self.layer_idx, k_states, v_states)
        else:
            q_states, _ = apply_partial_rotary_pos_emb(q_prerope, None, cos, sin)
            k_all, v_all = cache.get_full_kv(self.layer_idx)
            k_all = k_all.detach()
            v_all = v_all.detach()

        # Optional zero-reprefill Pre-RoPE page swap-in on query/decode pass when pages were offloaded
        if (
            isinstance(cache, KIVIHybridKVCache)
            and cache.enable_prerope_offload
            and seq_len <= 64
            and cache.offloaded_pages.get(self.layer_idx)
        ):
            recalled = cache.recall_prerope_pages(
                self.layer_idx,
                q_prerope,
                backbone.rotary_emb,
                top_k_pages=4,
                base_pos=cache.n_sink,
            )
            if recalled is not None:
                k_rec, v_rec = recalled
                # Splice [sinks, recalled_pages, local_window] -> zero 24-layer re-prefill!
                k_all = torch.cat([k_all[:, :, : cache.n_sink, :], k_rec, k_all[:, :, cache.n_sink :, :]], dim=2)
                v_all = torch.cat([v_all[:, :, : cache.n_sink, :], v_rec, v_all[:, :, cache.n_sink :, :]], dim=2)

        kv_len = k_all.shape[2]
        k_exp = _repeat_kv(k_all, self.num_kv_groups)
        v_exp = _repeat_kv(v_all, self.num_kv_groups)

        # Fair SDPA kernel selection: exclude CUDNN_ATTENTION on ALL shapes (fixes Hopper kv_len>4096 cliff!)
        # and avoid allocating dense float -inf masks when prefix_len == 0 (use fast native is_causal=True)
        def _run_sdpa() -> torch.Tensor:
            if seq_len == 1:
                return F.scaled_dot_product_attention(q_states, k_exp, v_exp, is_causal=False)
            prefix_len = kv_len - seq_len
            if prefix_len == 0:
                return F.scaled_dot_product_attention(q_states, k_exp, v_exp, is_causal=True)
            # Lightweight boolean mask (8x smaller than float32 -inf bias, Flash/Efficient friendly!)
            allow = torch.ones((seq_len, kv_len), device=q_states.device, dtype=torch.bool)
            allow[:, prefix_len:] = torch.tril(
                torch.ones((seq_len, seq_len), device=q_states.device, dtype=torch.bool)
            )
            return F.scaled_dot_product_attention(q_states, k_exp, v_exp, attn_mask=allow)

        if q_states.is_cuda and hasattr(torch.nn, "attention"):
            from torch.nn.attention import SDPBackend, sdpa_kernel
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                attn_out = _run_sdpa()
        else:
            attn_out = _run_sdpa()

        attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.num_heads * self.head_dim)
        if gate is not None:
            attn_out = attn_out * torch.sigmoid(gate)

        out = self.o_proj(attn_out)
        if l_pass >= 1 and lora_hooks and "o_proj" in lora_hooks:
            out = out + lora_hooks["o_proj"](attn_out, l_pass)
        return out

    for layer in backbone.layers:
        if getattr(layer, "layer_type", None) == "full_attention":
            layer.self_attn.forward = types.MethodType(_fair_attn_forward, layer.self_attn)
