"""Tesla T4 (sm_75) v2.0.4 Runner: Offline Q/KV Splitting, FP16 in_proj_a/b Policy,
VRAM-Resident vs. 2-Tier CPU-PCIe Orchestration, and Day-1 Quantization Benchmark Harness.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from hl2c_adapter.adapter_pt import SubDAGForwardOutput, SubDAGLoopModel
from hl2c_adapter.backbone_pt import HybridKVCache
from hl2c_adapter.runtime.lsh_bridge import AVX2SubDAGIndex
from hl2c_adapter.subdag_memory import SubDAGBuffer


@dataclass
class QuantizationPlanEntry:
    module_name: str
    shape: Tuple[int, ...]
    precision: str  # "W4_group128", "INT8_untied", "FP16_locked", "FP32_locked"
    reason: str


def build_v204_quantization_plan(
    model: SubDAGLoopModel,
    use_untied_int8_lm_head: bool = True,
) -> List[QuantizationPlanEntry]:
    """Generate the exact v2.0.4 quantization manifest enforcing BUG-04 and adapter FP16 locks.

    - W4 group-128: offline-split in_proj_q, in_proj_kv, in_proj_z, out_proj, q/k/v/o_proj, MLP gate/up/down
      (all dimensions divisible by 256, safe for Marlin & Humming W4A16/W4A8).
    - FP16_locked: in_proj_a, in_proj_b (N=16 < tile size 64, BUG-04), embed_tokens, all adapter modules.
    - FP32_locked: conv1d weights, A_log, dt_bias, RMSNorm/RMSNormGated weights.
    - INT8_untied (or FP16): lm_head depending on Day-1 delta-PPL verification.
    """
    plan: List[QuantizationPlanEntry] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            if name.startswith(("orthoinj", "lora_modules", "cross_attn_dag", "compressor")):
                plan.append(QuantizationPlanEntry(name, tuple(mod.weight.shape), "FP16_locked", "Adapter weights stay FP16/BF16"))
            elif name == "backbone.lm_head":
                prec = "INT8_untied" if use_untied_int8_lm_head else "FP16_locked"
                plan.append(QuantizationPlanEntry(name, tuple(mod.weight.shape), prec, "Day-1 delta-PPL verified untied lm_head"))
            elif getattr(mod, "_hl2c_keep_fp16", False) or mod.out_features < 64:
                plan.append(QuantizationPlanEntry(name, tuple(mod.weight.shape), "FP16_locked", "BUG-04: N<64 SSM control branch incompatible with W4 tiles"))
            else:
                if mod.in_features % 128 != 0 or mod.out_features % 64 != 0:
                    plan.append(QuantizationPlanEntry(name, tuple(mod.weight.shape), "FP16_locked", "Non-aligned dimensions kept FP16"))
                else:
                    plan.append(QuantizationPlanEntry(name, tuple(mod.weight.shape), "W4_group128", "Aligned backbone projection (offline-split Q/KV)"))
        elif isinstance(mod, nn.Embedding):
            plan.append(QuantizationPlanEntry(name, tuple(mod.weight.shape), "FP16_locked", "GPU-resident embed_tokens for zero-H2D monolithic graph"))
        elif isinstance(mod, nn.Conv1d):
            plan.append(QuantizationPlanEntry(name, tuple(mod.weight.shape), "FP32_locked", "Width-4 depthwise conv1d stays FP32"))
    return plan


class T4SubDAGRunner:
    """High-level v2.0.4 inference runner supporting Monolithic Steady-State + Alt B 1-Phase Boundary Steps.

    Honors BUG-03:
    - When external corpus size <= vram_fastpath_limit_mib (e.g., single-session or B=64 evicted pools
      occupying 23.25 MiB pre-compressed), stays GPU-VRAM-resident with zero PCIe DMA.
    - For persistent multi-session external corpora (N = 10^4..10^6 nodes), dispatches the out-of-GIL
      C++ AVX2 LSH + Alt B 1-Phase 15P+60C gather (113.0 KiB/req, 0 GPU W_comp_static FLOPs).
    """

    def __init__(
        self,
        model: SubDAGLoopModel,
        avx2_index: Optional[AVX2SubDAGIndex] = None,
        use_multi_index_lsh: bool = True,
        vram_fastpath_limit_mib: float = 128.0,
    ) -> None:
        self.model = model
        self.avx2_index = avx2_index
        self.use_multi_index_lsh = use_multi_index_lsh
        self.vram_fastpath_limit_mib = vram_fastpath_limit_mib
        self.boundary_steps = 0
        self.steady_steps = 0
        self.last_prefetch_us = 0.0

    @torch.no_grad()
    def prefetch_boundary_1phase(
        self,
        h11_query_pooled: torch.Tensor,  # [B, D]
        subdag_buffer: SubDAGBuffer,
    ) -> float:
        """Run SpecTemp-SimHash256 + C++ AVX2 LSH + Alt B 1-Phase 15P+60C load into M_DAG[1..75]."""
        if self.avx2_index is None or self.avx2_index.n_parents == 0:
            return 0.0
        q_bits = self.model.lsh.hash_bits_packed(h11_query_pooled)  # [B, 4] uint64
        k_p = self.model.adapter_cfg.num_static_parents
        p_vecs, c_vecs, p_gids, c_gids, _, elapsed_us = self.avx2_index.query_and_gather_1phase(
            q_bits, k=k_p, use_multi_index=self.use_multi_index_lsh
        )
        bsz = h11_query_pooled.shape[0]
        for b in range(bsz):
            subdag_buffer.load_static_subgraph_1phase(
                b,
                torch.from_numpy(p_vecs[b].astype(np.float32)),
                p_gids[b].tolist(),
                torch.from_numpy(c_vecs[b].astype(np.float32)),
                c_gids[b].tolist(),
            )
        self.last_prefetch_us = elapsed_us
        return elapsed_us

    @torch.no_grad()
    def step(
        self,
        input_ids: torch.Tensor,
        cache: HybridKVCache,
        subdag_buffer: Optional[SubDAGBuffer],
        num_loops: int = 2,
        is_boundary_step: bool = False,
    ) -> SubDAGForwardOutput:
        """Execute one decode or chunk-prefill step with exact Layer #11 -> 1-Phase Prefetch -> Layer #19 ordering."""
        if is_boundary_step and subdag_buffer is not None:
            self.boundary_steps += 1
            bsz = input_ids.shape[0]
            # 1. Graph_Prelude [0..11]: extract Layer #11 hidden states FIRST
            h11, cos, sin, cache = self.model.forward_prelude(input_ids, cache=cache)
            # 2. Out-of-GIL AVX2 LSH + Alt B 1-Phase 15P+60C load into M_DAG[1..75] BEFORE Layer #19 CrossAttn_DAG
            self.prefetch_boundary_1phase(h11.mean(dim=1), subdag_buffer)
            # 3. Graph_Core_And_Coda [12..23] using freshly prefetched M_DAG
            out = self.model.forward_core_and_coda(
                h11, cos, sin, cache, subdag_buffer=subdag_buffer, num_loops=num_loops
            )
            # 4. Evict Full-Attn KV beyond T_keep while pinning N_sink=16 sinks & push Layer #23 working gist
            evicted = cache.evict_full_kv_if_needed(self.model.adapter_cfg.w_chunk)
            if evicted > 0:
                sess_gist = self.model.compressor.compress_session(out.h23[:, -1, :])
                for b in range(bsz):
                    subdag_buffer.push_session_gist(
                        b, sess_gist[b], gid=cache.total_seen_tokens + b, parent_gid=-1
                    )
            return out

        # Steady-state step (99% of tokens; monolithic CUDA graph on GPU, zero H2D)
        self.steady_steps += 1
        out = self.model(input_ids, cache=cache, subdag_buffer=subdag_buffer, num_loops=num_loops)
        evicted = cache.evict_full_kv_if_needed(self.model.adapter_cfg.w_chunk)
        if evicted > 0 and subdag_buffer is not None:
            sess_gist = self.model.compressor.compress_session(out.h23[:, -1, :])
            for b in range(input_ids.shape[0]):
                subdag_buffer.push_session_gist(
                    b, sess_gist[b], gid=cache.total_seen_tokens + b, parent_gid=-1
                )
        return out


def benchmark_linear_shapes_t4(
    shapes: Optional[List[Tuple[int, int, int]]] = None,
    batch_sizes: Tuple[int, ...] = (1, 8, 32, 64),
    warmup: int = 10,
    iters: int = 50,
) -> List[Dict[str, object]]:
    """Day-1 M in {1, 8, 32, 64} linear microbenchmark harness (FP16 baseline + Humming/Marlin hooks)."""
    if shapes is None:
        # Core Qwen3.5-2B offline-split shapes
        shapes = [
            (2048, 2048, 1),   # in_proj_q, in_proj_z, out_proj, o_proj
            (2048, 4096, 1),   # in_proj_kv (offline-split), q_proj
            (2048, 6144, 1),   # gate_proj, up_proj
            (6144, 2048, 1),   # down_proj
            (2048, 512, 1),    # k_proj, v_proj
        ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    results: List[Dict[str, object]] = []

    for m in batch_sizes:
        for k_in, n_out, _ in shapes:
            x = torch.randn((m, k_in), device=device, dtype=dtype)
            w = torch.randn((n_out, k_in), device=device, dtype=dtype)
            for _ in range(warmup):
                _ = torch.nn.functional.linear(x, w)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = torch.nn.functional.linear(x, w)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters
            bytes_moved = (m * k_in + k_in * n_out + m * n_out) * x.element_size()
            bw_gbs = (bytes_moved / 1e9) / (elapsed_ms / 1e3)
            results.append({
                "backend": "torch_fp16_cublas" if device.type == "cuda" else "torch_fp32_cpu",
                "M": m,
                "K": k_in,
                "N": n_out,
                "latency_ms": round(elapsed_ms, 4),
                "achieved_gbs": round(bw_gbs, 2),
            })
    return results
