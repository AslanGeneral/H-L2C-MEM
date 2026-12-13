"""Drop-in KV-Cache SOTA Baselines (SnapKV, H2O, Quest, ArkVale) for Qwen3.5 Hybrid 3:1.

Why a dedicated Hybrid 3:1 implementation is required:
  Official SnapKV, H2O, Quest, and ArkVale repositories patch standard all-attention
  Llama/Qwen2 DynamicCache layers and fail on Qwen/Qwen3.5-2B because 18 of 24 layers
  are Gated DeltaNet recurrent blocks (no token-level KV cache). Only 6 layers
  ({3, 7, 11, 15, 19, 23}) are GQA Full-Attention layers (8 Q-heads, 2 KV-heads,
  head_dim=256, output-gated Q projection, partial RoPE).

This module hooks cleanly into ONLY those 6 Qwen3_5FullAttention layers while leaving
all 18 Gated DeltaNet layers and all existing H-L2C v2.2 caches (HybridKVCache,
FastContiguousKIVICache, BatchedExactCache) bit-for-bit untouched.

Included caches (all inherit HybridKVCache):
  - SnapKVHybridKVCache       : Prompt observation-window (w_obs=32) + 1D avg-pooling (k=7)
                                single-shot post-prefill compression to T_keep.
  - H2OHybridKVCache          : Streaming Heavy-Hitter Oracle accumulating exact causal
                                attention probabilities across prefill chunks and decode steps.
  - QuestArkValeHybridKVCache : Channel-wise bounding-box (k_min, k_max) page-level sparse
                                KV retrieval over the 6 Full-Attention layers:
                                  * offload_to_cpu=False -> Quest (O(N) GPU HBM pages, sparse read)
                                  * offload_to_cpu=True  -> ArkVale (O(1) GPU HBM, pinned CPU RAM
                                                            offload + PCIe H2D page recall)

Hardware compatibility:
  - CPU (tiny_24l unit tests & debugging)
  - NVIDIA Turing sm_75 (Tesla T4 15 GiB, native torch.float16 via _run_sdpa_turing_safe)
  - NVIDIA Ampere / Ada / Hopper sm_80+ (L4, RTX 3090/4090, A100, H100, native torch.bfloat16)
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import types
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2] / "hl2c-adapter-v2.0.4"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hl2c_adapter.backbone_pt import (
    HybridKVCache,
    _repeat_kv,
    apply_partial_rotary_pos_emb,
)
from hl2c_v22.turing_sm75_patch import _run_sdpa_turing_safe


class SnapKVHybridKVCache(HybridKVCache):
    """SnapKV post-prefill KV compression over Qwen3.5's 6 Full-Attention layers."""

    def __init__(
        self,
        config: Any,
        n_sink: int = 16,
        t_keep: int = 1024,
        obs_window: int = 32,
        pool_kernel: int = 7,
    ) -> None:
        super().__init__(config=config, n_sink=n_sink, t_keep=t_keep)
        self.obs_window = int(obs_window)
        self.pool_kernel = int(pool_kernel)
        self.last_obs_q: Dict[int, torch.Tensor] = {}  # [B, H_q, <=w_obs, D]
        self.compressed: bool = False

    def record_obs_q(self, layer_idx: int, q_states: torch.Tensor) -> None:
        """Retain the trailing obs_window queries across chunked prompt prefill."""
        if self.compressed:
            return
        w = self.obs_window
        q_tail = q_states[:, :, -w:, :].detach()
        if layer_idx in self.last_obs_q:
            merged = torch.cat([self.last_obs_q[layer_idx], q_tail], dim=2)
            self.last_obs_q[layer_idx] = merged[:, :, -w:, :].contiguous()
        else:
            self.last_obs_q[layer_idx] = q_tail.contiguous()

    @torch.no_grad()
    def compress_after_prefill(self) -> int:
        """Compress full-attention KV caches once at the end of prompt prefill."""
        if self.compressed:
            return 0
        evicted_per_layer = 0
        for l_idx, k_all in list(self.key_cache.items()):
            v_all = self.value_cache[l_idx]
            bsz, h_kv, seq_len, head_dim = k_all.shape
            if seq_len <= self.t_keep or l_idx not in self.last_obs_q:
                continue

            q_obs = self.last_obs_q[l_idx]
            h_q = int(q_obs.shape[1])
            n_groups = h_q // h_kv
            w_obs = min(self.obs_window, max(1, seq_len - self.n_sink))
            prefix_end = seq_len - w_obs
            n_hh = self.t_keep - self.n_sink - w_obs
            if n_hh <= 0 or prefix_end <= self.n_sink:
                continue

            k_cand = k_all[:, :, self.n_sink : prefix_end, :]
            v_cand = v_all[:, :, self.n_sink : prefix_end, :]
            cand_len = int(k_cand.shape[2])
            if cand_len <= n_hh:
                continue

            k_exp = _repeat_kv(k_cand, n_groups).float()  # [B, H_q, cand_len, D]
            scores = torch.matmul(q_obs.float(), k_exp.transpose(-2, -1)) / math.sqrt(head_dim)
            probs = torch.softmax(scores, dim=-1).sum(dim=2)  # [B, H_q, cand_len]
            probs_kv = probs.view(bsz, h_kv, n_groups, cand_len).mean(dim=2)  # [B, H_kv, cand_len]

            k_pool = min(self.pool_kernel, cand_len)
            if k_pool % 2 == 0:
                k_pool = max(1, k_pool - 1)
            if k_pool > 1:
                pooled = F.avg_pool1d(probs_kv, kernel_size=k_pool, stride=1, padding=k_pool // 2)
            else:
                pooled = probs_kv

            topk_idx = torch.topk(pooled, k=n_hh, dim=-1).indices
            topk_idx, _ = torch.sort(topk_idx, dim=-1)
            idx_exp = topk_idx.unsqueeze(-1).expand(-1, -1, -1, head_dim)

            k_mid = torch.gather(k_cand, 2, idx_exp)
            v_mid = torch.gather(v_cand, 2, idx_exp)
            self.key_cache[l_idx] = torch.cat(
                [k_all[:, :, : self.n_sink, :], k_mid, k_all[:, :, prefix_end:, :]], dim=2
            ).contiguous()
            self.value_cache[l_idx] = torch.cat(
                [v_all[:, :, : self.n_sink, :], v_mid, v_all[:, :, prefix_end:, :]], dim=2
            ).contiguous()
            evicted_per_layer = seq_len - int(self.key_cache[l_idx].shape[2])

        self.total_evicted_tokens += evicted_per_layer
        self.last_obs_q.clear()
        self.compressed = True
        return evicted_per_layer

    def evict_full_kv_if_needed(self, w_chunk: int = 64, t_keep_override: Optional[int] = None) -> int:
        """During long decode past T_keep, keep sink + oldest heavy-hitters + newest window."""
        if not self.compressed:
            return 0
        return super().evict_full_kv_if_needed(w_chunk=w_chunk, t_keep_override=t_keep_override)


class H2OHybridKVCache(HybridKVCache):
    """Heavy-Hitter Oracle (H2O) streaming eviction over Qwen3.5's 6 Full-Attention layers."""

    def __init__(
        self,
        config: Any,
        n_sink: int = 16,
        t_keep: int = 1024,
        recent_ratio: float = 0.5,
    ) -> None:
        super().__init__(config=config, n_sink=n_sink, t_keep=t_keep)
        usable = max(2, int(t_keep) - int(n_sink))
        self.recent_budget = max(1, int(usable * float(recent_ratio)))
        self.hh_budget = max(1, usable - self.recent_budget)
        self.cum_scores: Dict[int, torch.Tensor] = {}  # [B, H_kv, kv_len] FP32

    def update_scores(self, layer_idx: int, step_scores_kv: torch.Tensor) -> None:
        """Accumulate causal attention probability mass per KV slot."""
        s = step_scores_kv.detach().float()
        if layer_idx not in self.cum_scores:
            self.cum_scores[layer_idx] = s
            return
        prev = self.cum_scores[layer_idx]
        pad = int(s.shape[-1]) - int(prev.shape[-1])
        if pad > 0:
            prev = F.pad(prev, (0, pad), value=0.0)
        elif pad < 0:
            prev = prev[:, :, : int(s.shape[-1])]
        self.cum_scores[layer_idx] = prev + s

    @torch.no_grad()
    def evict_full_kv_if_needed(self, w_chunk: int = 64, t_keep_override: Optional[int] = None) -> int:
        t_keep = int(self.t_keep if t_keep_override is None else t_keep_override)
        evicted_per_layer = 0
        for l_idx, k_all in list(self.key_cache.items()):
            v_all = self.value_cache[l_idx]
            bsz, h_kv, seq_len, head_dim = k_all.shape
            if seq_len <= t_keep:
                continue

            usable = max(2, t_keep - self.n_sink)
            recent_b = min(self.recent_budget, usable - 1)
            hh_b = max(1, usable - recent_b)
            recent_start = seq_len - recent_b
            if recent_start <= self.n_sink:
                continue

            scores_l = self.cum_scores.get(l_idx)
            if scores_l is None or int(scores_l.shape[-1]) != seq_len:
                scores_l = torch.zeros((bsz, h_kv, seq_len), device=k_all.device, dtype=torch.float32)

            cand_scores = scores_l[:, :, self.n_sink : recent_start]
            k_sel = min(hh_b, int(cand_scores.shape[-1]))
            top_idx = torch.topk(cand_scores, k=k_sel, dim=-1).indices
            top_idx, _ = torch.sort(top_idx, dim=-1)
            idx_exp = top_idx.unsqueeze(-1).expand(-1, -1, -1, head_dim)

            k_hh = torch.gather(k_all[:, :, self.n_sink : recent_start, :], 2, idx_exp)
            v_hh = torch.gather(v_all[:, :, self.n_sink : recent_start, :], 2, idx_exp)
            s_hh = torch.gather(cand_scores, 2, top_idx)

            self.key_cache[l_idx] = torch.cat(
                [k_all[:, :, : self.n_sink, :], k_hh, k_all[:, :, recent_start:, :]], dim=2
            ).contiguous()
            self.value_cache[l_idx] = torch.cat(
                [v_all[:, :, : self.n_sink, :], v_hh, v_all[:, :, recent_start:, :]], dim=2
            ).contiguous()
            self.cum_scores[l_idx] = torch.cat(
                [scores_l[:, :, : self.n_sink], s_hh, scores_l[:, :, recent_start:]], dim=2
            ).contiguous()
            evicted_per_layer = seq_len - int(self.key_cache[l_idx].shape[2])

        self.total_evicted_tokens += evicted_per_layer
        return evicted_per_layer

    def clone_state_summary(self) -> Dict[str, int]:
        out = super().clone_state_summary()
        score_bytes = sum(t.numel() * t.element_size() for t in self.cum_scores.values())
        out["h2o_score_bytes"] = score_bytes
        out["total_bytes"] = out["total_bytes"] + score_bytes
        return out


class QuestArkValeHybridKVCache(HybridKVCache):
    """Unified page-level bounding-box sparse KV retrieval (Quest & ArkVale).

    - offload_to_cpu=False (Quest): keeps all KV pages on GPU HBM and reads only top-K
      pages during decode using channel-wise (k_min, k_max) upper-bound page scores.
    - offload_to_cpu=True  (ArkVale): offloads indexed cold pages to pinned CPU RAM so
      GPU KV footprint stays O(1), transferring recalled top-K pages over PCIe H2D DMA.
    """

    def __init__(
        self,
        config: Any,
        n_sink: int = 16,
        t_keep: int = 1024,
        page_size: int = 64,
        offload_to_cpu: bool = False,
    ) -> None:
        super().__init__(config=config, n_sink=n_sink, t_keep=t_keep)
        self.page_size = int(page_size)
        self.offload_to_cpu = bool(offload_to_cpu)
        self.k_min: Dict[int, torch.Tensor] = {}  # [B, H_kv, N_pages, D] on GPU
        self.k_max: Dict[int, torch.Tensor] = {}  # [B, H_kv, N_pages, D] on GPU
        self.cpu_k: Dict[int, torch.Tensor] = {}  # [B, H_kv, N_pages * P, D] on pinned CPU
        self.cpu_v: Dict[int, torch.Tensor] = {}
        self.n_indexed_tokens: Dict[int, int] = {}
        self.pages_indexed: bool = False
        self.h2d_transfers: int = 0
        self.h2d_bytes: int = 0
        self.last_selected_pages: Dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def build_page_index(self) -> int:
        """Build per-page (k_min, k_max) bounding boxes after prompt prefill.

        When offload_to_cpu=True (ArkVale mode), moves indexed cold pages to pinned host RAM
        and leaves only the unpaged trailing tail on GPU HBM.
        """
        n_pages_built = 0
        for l_idx, k_all in list(self.key_cache.items()):
            v_all = self.value_cache[l_idx]
            bsz, h_kv, seq_len, head_dim = k_all.shape
            n_pages = seq_len // self.page_size
            if n_pages == 0:
                self.n_indexed_tokens[l_idx] = 0
                continue
            indexed_len = n_pages * self.page_size
            k_pg = k_all[:, :, :indexed_len, :].view(bsz, h_kv, n_pages, self.page_size, head_dim)
            self.k_min[l_idx] = k_pg.amin(dim=3).contiguous()
            self.k_max[l_idx] = k_pg.amax(dim=3).contiguous()
            self.n_indexed_tokens[l_idx] = indexed_len
            n_pages_built = n_pages

            if self.offload_to_cpu:
                k_cold = k_all[:, :, :indexed_len, :].detach().to("cpu")
                v_cold = v_all[:, :, :indexed_len, :].detach().to("cpu")
                if k_all.is_cuda:
                    k_cold = k_cold.pin_memory()
                    v_cold = v_cold.pin_memory()
                self.cpu_k[l_idx] = k_cold
                self.cpu_v[l_idx] = v_cold
                self.key_cache[l_idx] = k_all[:, :, indexed_len:, :].contiguous()
                self.value_cache[l_idx] = v_all[:, :, indexed_len:, :].contiguous()
        self.pages_indexed = True
        return n_pages_built

    @torch.no_grad()
    def retrieve_topk_pages_kv(
        self, layer_idx: int, q_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Select top-K pages at decode (seq_len == 1) using Quest's channel bounding box."""
        bsz, h_q, _, head_dim = q_states.shape
        dev = q_states.device
        k_live = self.key_cache[layer_idx]
        v_live = self.value_cache[layer_idx]
        if not self.pages_indexed or layer_idx not in self.k_min:
            return k_live, v_live

        k_min = self.k_min[layer_idx]
        k_max = self.k_max[layer_idx]
        h_kv = int(k_min.shape[1])
        n_pages = int(k_min.shape[2])
        n_groups = h_q // h_kv
        indexed_len = self.n_indexed_tokens[layer_idx]

        tail_len = int(k_live.shape[2]) if self.offload_to_cpu else max(0, int(k_live.shape[2]) - indexed_len)
        budget_for_pages = max(self.page_size, self.t_keep - tail_len)
        top_k = min(n_pages, max(1, budget_for_pages // self.page_size))

        # Quest upper-bound page score: sum_d max(q_d * k_min_d, q_d * k_max_d), GQA-reduced
        q_g = q_states.view(bsz, h_kv, n_groups, 1, head_dim).float()
        s_min = (q_g * k_min.unsqueeze(2).float()).sum(dim=-1)
        s_max = (q_g * k_max.unsqueeze(2).float()).sum(dim=-1)
        page_scores = torch.maximum(s_min, s_max).mean(dim=2)  # [B, H_kv, N_pages]
        # Always pin page 0 (attention sinks)
        page_scores[:, :, 0] = 1e9

        chosen = torch.topk(page_scores, k=top_k, dim=-1).indices
        chosen, _ = torch.sort(chosen, dim=-1)
        self.last_selected_pages[layer_idx] = chosen.detach()

        if self.offload_to_cpu:
            src_k = self.cpu_k[layer_idx]
            src_v = self.cpu_v[layer_idx]
            tail_k, tail_v = k_live, v_live
        else:
            src_k = k_live[:, :, :indexed_len, :]
            src_v = v_live[:, :, :indexed_len, :]
            tail_k = k_live[:, :, indexed_len:, :]
            tail_v = v_live[:, :, indexed_len:, :]

        src_k_p = src_k.view(bsz, h_kv, n_pages, self.page_size, head_dim)
        src_v_p = src_v.view(bsz, h_kv, n_pages, self.page_size, head_dim)
        idx_pg = (
            chosen.to(src_k.device)
            .unsqueeze(-1)
            .unsqueeze(-1)
            .expand(-1, -1, -1, self.page_size, head_dim)
        )
        k_sel = torch.gather(src_k_p, 2, idx_pg).reshape(bsz, h_kv, top_k * self.page_size, head_dim)
        v_sel = torch.gather(src_v_p, 2, idx_pg).reshape(bsz, h_kv, top_k * self.page_size, head_dim)

        if self.offload_to_cpu:
            self.h2d_transfers += 1
            self.h2d_bytes += int(k_sel.numel() * k_sel.element_size() + v_sel.numel() * v_sel.element_size())
            k_sel = k_sel.to(dev, non_blocking=(dev.type == "cuda"))
            v_sel = v_sel.to(dev, non_blocking=(dev.type == "cuda"))

        if int(tail_k.shape[2]) > 0:
            return torch.cat([k_sel, tail_k], dim=2), torch.cat([v_sel, tail_v], dim=2)
        return k_sel, v_sel

    def clone_state_summary(self) -> Dict[str, int]:
        out = super().clone_state_summary()
        bbox_bytes = sum(t.numel() * t.element_size() for t in self.k_min.values())
        bbox_bytes += sum(t.numel() * t.element_size() for t in self.k_max.values())
        cpu_bytes = sum(t.numel() * t.element_size() for t in self.cpu_k.values())
        cpu_bytes += sum(t.numel() * t.element_size() for t in self.cpu_v.values())
        out["bbox_meta_bytes"] = bbox_bytes
        out["cpu_offload_kv_bytes"] = cpu_bytes
        out["full_attn_kv_bytes"] = out["full_attn_kv_bytes"] + bbox_bytes
        out["total_bytes"] = out["full_attn_kv_bytes"] + out["deltanet_state_bytes"]
        out["h2d_transfers"] = self.h2d_transfers
        out["h2d_bytes"] = self.h2d_bytes
        return out


def apply_baseline_kv_hooks(backbone: Any) -> int:
    """Hook ONLY the 6 Qwen3_5FullAttention layers to support SnapKV, H2O, Quest, and ArkVale.

    Safe to call alongside apply_turing_sm75_patches(); idempotent and leaves all non-baseline
    caches (HybridKVCache, FastContiguousKIVICache, BatchedExactCache) completely untouched.
    Returns the number of hooked Full-Attention layers (6 for Qwen3.5-2B).
    """
    hooked = 0
    for layer in backbone.layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        if getattr(attn, "_hl2c_baseline_kv_hooked", False):
            hooked += 1
            continue

        orig_forward = attn.forward

        def _baseline_wrapped_forward(
            self: Any,
            hidden_states: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            cache: Any,
            pass_idx: int = 0,
            lora_hooks: Optional[Dict[str, Any]] = None,
            lora_pass_idx: Optional[int] = None,
            _orig: Any = orig_forward,
        ) -> torch.Tensor:
            is_snap = isinstance(cache, SnapKVHybridKVCache)
            is_h2o = isinstance(cache, H2OHybridKVCache)
            is_qa = isinstance(cache, QuestArkValeHybridKVCache)
            if not (is_snap or is_h2o or is_qa):
                return _orig(
                    hidden_states,
                    cos,
                    sin,
                    cache,
                    pass_idx=pass_idx,
                    lora_hooks=lora_hooks,
                    lora_pass_idx=lora_pass_idx,
                )

            bsz, seq_len, _ = hidden_states.shape
            l_pass = pass_idx if lora_pass_idx is None else lora_pass_idx
            q_raw = self.q_proj(hidden_states)
            if l_pass >= 1 and lora_hooks and "q_proj" in lora_hooks:
                q_raw = q_raw + lora_hooks["q_proj"](hidden_states, l_pass)

            if self.attn_output_gate:
                q_inter = q_raw.view(bsz, seq_len, self.num_heads, self.head_dim * 2)
                q_states, gate = torch.chunk(q_inter, 2, dim=-1)
                gate = gate.reshape(bsz, seq_len, self.num_heads * self.head_dim)
            else:
                q_states = q_raw.view(bsz, seq_len, self.num_heads, self.head_dim)
                gate = None

            q_states = self.q_norm(q_states).transpose(1, 2)  # [B, H_q, T, D]
            if pass_idx == 0:
                k_states = self.k_norm(
                    self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
                ).transpose(1, 2)
                v_states = self.v_proj(hidden_states).view(
                    bsz, seq_len, self.num_kv_heads, self.head_dim
                ).transpose(1, 2)
                q_states, k_states = apply_partial_rotary_pos_emb(q_states, k_states, cos, sin)
                k_all, v_all = cache.update_full_kv(self.layer_idx, k_states, v_states)
            else:
                q_states, _ = apply_partial_rotary_pos_emb(q_states, None, cos, sin)
                k_all, v_all = cache.get_full_kv(self.layer_idx)

            if is_snap and not cache.compressed:
                cache.record_obs_q(self.layer_idx, q_states)

            if is_h2o:
                kv_len = int(k_all.shape[2])
                prefix_len = kv_len - seq_len
                k_exp_f = _repeat_kv(k_all, self.num_kv_groups).float()
                step_acc = torch.zeros(
                    (bsz, self.num_kv_heads, kv_len), device=q_states.device, dtype=torch.float32
                )
                scale = 1.0 / math.sqrt(self.head_dim)
                k_pos = torch.arange(kv_len, device=q_states.device).unsqueeze(0)
                for s in range(0, seq_len, 32):
                    e = min(s + 32, seq_len)
                    q_blk = q_states[:, :, s:e, :].float()
                    logits = torch.matmul(q_blk, k_exp_f.transpose(-2, -1)) * scale
                    if seq_len > 1:
                        q_pos = torch.arange(prefix_len + s, prefix_len + e, device=q_states.device).unsqueeze(1)
                        logits.masked_fill_(k_pos > q_pos, float("-inf"))
                    p_blk = torch.softmax(logits, dim=-1).sum(dim=2)  # [B, H_q, kv_len]
                    step_acc += p_blk.view(bsz, self.num_kv_heads, self.num_kv_groups, kv_len).mean(dim=2)
                cache.update_scores(self.layer_idx, step_acc)

            if is_qa and seq_len == 1 and cache.pages_indexed:
                k_use, v_use = cache.retrieve_topk_pages_kv(self.layer_idx, q_states)
            else:
                k_use, v_use = k_all, v_all

            k_exp = _repeat_kv(k_use, self.num_kv_groups)
            v_exp = _repeat_kv(v_use, self.num_kv_groups)
            attn_out = _run_sdpa_turing_safe(
                q_states, k_exp, v_exp, seq_len=seq_len, kv_len=int(k_use.shape[2])
            )
            attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.num_heads * self.head_dim)
            if gate is not None:
                attn_out = attn_out * torch.sigmoid(gate)
            out = self.o_proj(attn_out)
            if l_pass >= 1 and lora_hooks and "o_proj" in lora_hooks:
                out = out + lora_hooks["o_proj"](attn_out, l_pass)
            return out

        attn.forward = types.MethodType(_baseline_wrapped_forward, attn)
        attn._hl2c_baseline_kv_hooked = True
        hooked += 1
    return hooked


def make_baseline_cache(
    mode: str,
    config: Any,
    t_keep: int = 1024,
    n_sink: int = 16,
    page_size: int = 64,
    obs_window: int = 32,
    pool_kernel: int = 7,
    h2o_recent_ratio: float = 0.5,
) -> HybridKVCache:
    """Factory creating SnapKV, H2O, Quest, or ArkVale cache for Qwen3.5 Hybrid 3:1."""
    m = mode.lower().strip()
    if m == "snapkv":
        return SnapKVHybridKVCache(
            config=config, n_sink=n_sink, t_keep=t_keep, obs_window=obs_window, pool_kernel=pool_kernel
        )
    if m == "h2o":
        return H2OHybridKVCache(config=config, n_sink=n_sink, t_keep=t_keep, recent_ratio=h2o_recent_ratio)
    if m == "quest":
        return QuestArkValeHybridKVCache(
            config=config, n_sink=n_sink, t_keep=t_keep, page_size=page_size, offload_to_cpu=False
        )
    if m == "arkvale":
        return QuestArkValeHybridKVCache(
            config=config, n_sink=n_sink, t_keep=t_keep, page_size=page_size, offload_to_cpu=True
        )
    raise ValueError(f"Unsupported baseline mode {mode!r}; expected one of: snapkv, h2o, quest, arkvale")


@torch.no_grad()
def greedy_generate_baseline(
    model: Any,
    prompt_ids: torch.Tensor,
    mode: str,
    max_new_tokens: int = 32,
    t_keep: int = 1024,
    n_sink: int = 16,
    page_size: int = 64,
    chunk_size: int = 512,
    eos_token_id: Optional[int] = None,
    obs_window: int = 32,
) -> Tuple[List[int], Dict[str, Any]]:
    """Run greedy decoding under SnapKV, H2O, Quest, or ArkVale on Qwen3.5 Hybrid 3:1.

    Requires apply_baseline_kv_hooks(model.backbone) to have been called once beforehand.
    """
    dev = prompt_ids.device
    apply_baseline_kv_hooks(model.backbone)
    cache = make_baseline_cache(
        mode=mode,
        config=model.text_cfg,
        t_keep=t_keep,
        n_sink=n_sink,
        page_size=page_size,
        obs_window=obs_window,
    )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    seq_len = int(prompt_ids.shape[1])
    out = None
    for s in range(0, seq_len, chunk_size):
        c_ids = prompt_ids[:, s : min(s + chunk_size, seq_len)]
        out = model(c_ids, cache=cache, num_loops=1, compute_logits=(s + chunk_size >= seq_len))
        if isinstance(cache, H2OHybridKVCache):
            cache.evict_full_kv_if_needed(w_chunk=chunk_size, t_keep_override=t_keep)

    assert out is not None
    if isinstance(cache, SnapKVHybridKVCache):
        cache.compress_after_prefill()
    elif isinstance(cache, QuestArkValeHybridKVCache):
        cache.build_page_index()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_prefill = time.perf_counter()

    generated: List[int] = []
    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    for step in range(max_new_tokens):
        tok_id = int(next_tok.item())
        generated.append(tok_id)
        if (eos_token_id is not None and tok_id == eos_token_id) or (step + 1 >= max_new_tokens):
            break
        out = model(next_tok, cache=cache, num_loops=1, compute_logits=True)
        if isinstance(cache, (H2OHybridKVCache, SnapKVHybridKVCache)):
            cache.evict_full_kv_if_needed(w_chunk=1, t_keep_override=t_keep)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_end = time.perf_counter()

    stats = cache.clone_state_summary()
    n_gen = max(1, len(generated))
    return generated, {
        "mode": mode.lower(),
        "prompt_tokens": seq_len,
        "generated_tokens": len(generated),
        "prefill_ms": round((t_prefill - t0) * 1000.0, 2),
        "decode_ms_per_tok": round(((t_end - t_prefill) * 1000.0) / n_gen, 3),
        "gpu_kv_mib": round(stats["full_attn_kv_bytes"] / (1024 ** 2), 4),
        "deltanet_mib": round(stats["deltanet_state_bytes"] / (1024 ** 2), 4),
        "cpu_offload_kv_mib": round(stats.get("cpu_offload_kv_bytes", 0) / (1024 ** 2), 4),
        "evicted_tokens": int(stats["evicted_tokens"]),
        "h2d_transfers": int(stats.get("h2d_transfers", 0)),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 2) if dev.type == "cuda" else 0.0,
    }
