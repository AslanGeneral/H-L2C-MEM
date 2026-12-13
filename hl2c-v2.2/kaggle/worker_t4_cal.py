"""Dual-GPU Turing (Tesla T4 x2) IEEE CAL Verification & Benchmark Worker for H-L2C v2.2.

Evaluates ONLY H-L2C v2.2 against Stock Qwen/Qwen3.5-2B Full-KV and direct competitors
(v2.0.4 and v2.1 benchmark configurations are intentionally excluded).

Roles:
  - gpu0       : Block 1 (FastContiguousKIVI B=1 4K + Roofline + PCIe DMA + 2K-32K Scaling + Multi-Batch 16K),
                 Block 2 (WikiText-2 Full ~290K tok + 12K parity checkpoint),
                 Block 3 (GSM8K n=100 + MATH-500 n=100 batched regression gate)
  - gpu1       : Block 4 (Controlled Same-Pages Causal Hybrid 3:1 + Competitors on MuSiQue Dev n=200 + McNemar/CI),
                 Block 5 (RULER-Core 4K/8K/16K/32K across NIAH_MK, VT, CWE, QA_MultiDoc + Sub-DAG 1K QA)
  - aime_shard : Block 6 (AIME 2026 Thinking Mode max 16K batched, Stock vs v2.2 standard vs v2.2 Prompt-Pinned)
  - all        : Runs gpu0 then gpu1 sequentially on a single GPU
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def _setup_paths(work_dir: Path) -> None:
    for p in (work_dir / "hl2c-v2.2", work_dir / "hl2c-adapter-v2.0.4", work_dir / "hl2c-v2.2" / "kaggle"):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def _resolve_model_dir(work_dir: Path, model_id: str, explicit_dir: Optional[Path] = None) -> Path:
    candidates = []
    if explicit_dir is not None:
        candidates.append(explicit_dir)
    candidates.extend([
        work_dir / "hf_cache" / "Qwen3.5-2B",
        work_dir / "hl2c-adapter-v2.0.4" / "models" / "Qwen3.5-2B",
    ])
    for cand in candidates:
        if (cand / "config.json").exists() and list(cand.glob("*.safetensors")):
            return cand
    from huggingface_hub import snapshot_download

    target = explicit_dir or (work_dir / "hf_cache" / "Qwen3.5-2B")
    target.mkdir(parents=True, exist_ok=True)
    print(f"[HF] Downloading {model_id} into {target} ...")
    snapshot_download(
        repo_id=model_id,
        local_dir=str(target),
        allow_patterns=["*.safetensors", "*.json", "tokenizer*", "vocab*", "merges*"],
    )
    return target


def _resolve_adapter_ckpt(work_dir: Path) -> Path:
    candidates = [
        work_dir / "hl2c-adapter-v2.0.4" / "artifacts" / "production_release" / "adapter_v204_fp16.pt",
        work_dir / "hl2c-adapter-v2.0.4" / "checkpoints" / "stage_b_v3" / "adapter_stage_b_final.pt",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Adapter checkpoint not found in: {candidates}")


def _wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2))


def _bootstrap_ci_95(vals: Sequence[float], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    if not vals:
        return (0.0, 0.0)
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(100.0 * float(lo), 2), round(100.0 * float(hi), 2))


def _mcnemar_exact_p(a_hits: Sequence[int], b_hits: Sequence[int]) -> Dict[str, Any]:
    """Exact two-sided binomial McNemar test on discordant binary pairs."""
    n = min(len(a_hits), len(b_hits))
    b_cnt = 0  # A=1, B=0
    c_cnt = 0  # A=0, B=1
    for i in range(n):
        ai, bi = int(bool(a_hits[i])), int(bool(b_hits[i]))
        if ai == 1 and bi == 0:
            b_cnt += 1
        elif ai == 0 and bi == 1:
            c_cnt += 1
    m = b_cnt + c_cnt
    if m == 0:
        return {"n": n, "a1_b0": 0, "a0_b1": 0, "p_value": 1.0}
    k_min = min(b_cnt, c_cnt)
    # Exact two-sided binomial tail at p=0.5
    if m <= 1000:
        tail = sum(math.comb(m, k) for k in range(k_min + 1)) * (0.5 ** m)
        pval = min(1.0, 2.0 * tail)
    else:
        chi2 = ((abs(b_cnt - c_cnt) - 1.0) ** 2) / m
        pval = math.erfc(math.sqrt(chi2 / 2.0))
    return {"n": n, "a1_b0": b_cnt, "a0_b1": c_cnt, "p_value": round(float(pval), 6)}


def _format_chat_thinking(tokenizer: Any, user_content: str, enable_thinking: bool = False) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return str(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": user_content}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            )
        except Exception:
            try:
                return str(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": user_content}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            except Exception:
                pass
    return user_content + "\nAnswer:"


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


@torch.no_grad()
def verify_turing_startup(model: Any, tokenizer: Any) -> Dict[str, Any]:
    from hl2c_adapter.backbone_pt import HybridKVCache
    from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache
    from hl2c_v22.turing_sm75_patch import apply_turing_sm75_patches

    dev = next(model.parameters()).device
    sdpa_info = apply_turing_sm75_patches(model.backbone)

    # Sanity check finite logits on Stock R=1 and FastContiguous KIVI INT8 R=2
    ids = torch.randint(10, min(200, model.text_cfg.vocab_size), (1, 128), device=dev)
    for label, loops, use_kivi in (("Stock_R1", 1, False), ("HL2C_v22_INT8_R2", 2, True)):
        c = (
            FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=128, page_size=64, kv_bits=8, residual_len=32)
            if use_kivi
            else HybridKVCache(model.text_cfg, n_sink=16, t_keep=256)
        )
        out = model(ids, cache=c, num_loops=loops, compute_logits=True)
        assert torch.isfinite(out.logits).all(), f"Non-finite prefill logits in startup check ({label})!"
        c.evict_full_kv_if_needed(w_chunk=64, t_keep_override=128)
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for _ in range(4):
            out_d = model(nxt, cache=c, num_loops=loops, compute_logits=True)
            assert torch.isfinite(out_d.logits).all(), f"Non-finite decode logits in startup check ({label})!"
            nxt = out_d.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    gpu_info = {
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "compute_capability": list(torch.cuda.get_device_capability(dev)) if dev.type == "cuda" else [0, 0],
        "total_vram_mib": round(torch.cuda.get_device_properties(dev).total_memory / (1024**2), 1) if dev.type == "cuda" else 0.0,
        "dtype": str(next(model.parameters()).dtype),
        "torch_version": torch.__version__,
        "sdpa": sdpa_info,
        "startup_finite_check": "PASS",
    }
    print("[StartupCheck]", json.dumps(gpu_info))
    return gpu_info


@torch.no_grad()
def greedy_generate_fast(
    model: Any,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    cache: Any,
    num_loops: int = 2,
    t_keep: int = 4096,
    page_size: int = 64,
    max_new_tokens: int = 256,
    stop_strings: Optional[List[str]] = None,
) -> Tuple[str, float]:
    stop_strings = stop_strings or []
    out = None
    for s in range(0, int(prompt_ids.shape[1]), 512):
        e = min(s + 512, int(prompt_ids.shape[1]))
        out = model(
            prompt_ids[:, s:e],
            cache=cache,
            subdag_buffer=None,
            num_loops=num_loops,
            compute_logits=(e == int(prompt_ids.shape[1])),
        )
        cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)
    assert out is not None
    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen = [int(nxt.item())]
    eos = getattr(tokenizer, "eos_token_id", None)
    if prompt_ids.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        if eos is not None and gen[-1] == eos:
            break
        out = model(nxt, cache=cache, subdag_buffer=None, num_loops=num_loops, compute_logits=True)
        cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(int(nxt.item()))
        if stop_strings and len(gen) % 8 == 0:
            dec = tokenizer.decode(gen, skip_special_tokens=True)
            if any(st in dec for st in stop_strings):
                break
    if prompt_ids.is_cuda:
        torch.cuda.synchronize()
    tpot_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(gen) - 1)
    txt = tokenizer.decode(gen, skip_special_tokens=True)
    for st in stop_strings:
        if st in txt:
            txt = txt.split(st, 1)[0]
    return txt, tpot_ms


def _clone_cache_for_causal_arm(
    src_pages_cache: Any,
    deltanet_mode: str,  # "remat" | "stale" | "zero"
    stale_deltanet_cache: Optional[Any] = None,
) -> Any:
    """Clone exact 6 Full-Attention KV tensors from src_pages_cache and set ONLY the 18 Gated DeltaNet
    states to one of three causal conditions:
      - 'remat': refreshed DeltaNet states from retrieved pages (Full 24-Layer Rematerialization)
      - 'stale': post-distractor evicted DeltaNet states S_evicted (True KV-Swap-Only)
      - 'zero' : zeroed DeltaNet states S=0 (isolates missing passage representation vs distractor noise)
    """
    from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache

    dst = FastContiguousKIVICache(
        src_pages_cache.config,
        n_sink=src_pages_cache.n_sink,
        t_keep=src_pages_cache.t_keep,
        page_size=getattr(src_pages_cache, "page_size", 64),
        kv_bits=getattr(src_pages_cache, "kv_bits", 16),
        residual_len=getattr(src_pages_cache, "residual_len", 128),
        deltanet_state_dtype=getattr(src_pages_cache, "deltanet_state_dtype", "fp32"),
        freeze_deltanet_state=False,
    )
    dst.key_cache = {k: v.clone() for k, v in src_pages_cache.key_cache.items()}
    dst.value_cache = {k: v.clone() for k, v in src_pages_cache.value_cache.items()}
    for attr in ("q_kq", "q_ks", "q_kz", "q_vq", "q_vs", "q_vz"):
        src_d = getattr(src_pages_cache, attr, {})
        setattr(dst, attr, {k: v.clone() for k, v in src_d.items()})
    dst.total_seen_tokens = int(src_pages_cache.total_seen_tokens)
    dst.total_evicted_tokens = int(src_pages_cache.total_evicted_tokens)

    if deltanet_mode == "remat":
        dst.recurrent_state = {k: v.clone() for k, v in src_pages_cache.recurrent_state.items()}
        dst.conv_state = {k: v.clone() for k, v in src_pages_cache.conv_state.items()}
    elif deltanet_mode == "stale":
        assert stale_deltanet_cache is not None
        dst.recurrent_state = {k: v.clone() for k, v in stale_deltanet_cache.recurrent_state.items()}
        dst.conv_state = {k: v.clone() for k, v in stale_deltanet_cache.conv_state.items()}
    elif deltanet_mode == "zero":
        dst.recurrent_state = {k: torch.zeros_like(v) for k, v in src_pages_cache.recurrent_state.items()}
        dst.conv_state = {k: torch.zeros_like(v) for k, v in src_pages_cache.conv_state.items()}
    else:
        raise ValueError(f"Unknown deltanet_mode={deltanet_mode}")
    return dst


@torch.no_grad()
def run_microarch_layer_breakdown(
    model: Any,
    batch_configs: Sequence[Tuple[str, int, int, int, int, str]] = (
        ("Stock_FullKV_R1_B1_4K", 1, 1, 4096, 16, "fp32"),
        ("HL2C_v22_KIVI8_R2_B1_4K", 2, 1, 4096, 8, "fp32"),
        ("Stock_FullKV_R1_B32_16K", 1, 32, 16384, 16, "fp32"),
        ("HL2C_v22_KIVI8_1K_R2_B32_16K", 2, 32, 16384, 8, "fp32"),
        ("HL2C_v22_KIVI8_1K_R1_B32_16K", 1, 32, 16384, 8, "fp32"),
    ),
    n_steps: int = 8,
) -> List[Dict[str, Any]]:
    """Measure exact per-component decode latency breakdown (18 Gated DeltaNet vs 6 Full-Attention
    vs KIVI Dequant vs 24 SwiGLU MLP) using forward pre/post hooks and CUDA synchronization."""
    from hl2c_adapter.backbone_pt import HybridKVCache
    from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache

    dev = next(model.parameters()).device
    vocab_lim = min(50000, model.text_cfg.vocab_size)
    rows: List[Dict[str, Any]] = []

    for label, loops, bsz, ctx_len, bits, dn_dt in batch_configs:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        t_keep = 131072 if (bits == 16 and "FullKV" in label) else (1024 if "_1K_" in label else ctx_len)
        try:
            c = (
                HybridKVCache(model.text_cfg, n_sink=16, t_keep=t_keep)
                if (bits == 16 and t_keep > 65536)
                else FastContiguousKIVICache(
                    model.text_cfg, n_sink=16, t_keep=t_keep, page_size=64, kv_bits=bits, residual_len=128, deltanet_state_dtype=dn_dt
                )
            )
            ids = torch.randint(10, vocab_lim, (bsz, ctx_len), device=dev)
            for s in range(0, ctx_len, 512):
                _ = model(ids[:, s : min(s + 512, ctx_len)], cache=c, num_loops=loops, compute_logits=False)
                c.evict_full_kv_if_needed(w_chunk=64, t_keep_override=t_keep)
            for wi in range(2):
                _ = model(torch.full((bsz, 1), 50 + wi, dtype=torch.long, device=dev), cache=c, num_loops=loops, compute_logits=True)
                c.evict_full_kv_if_needed(w_chunk=64, t_keep_override=t_keep)

            timers = {"deltanet_ms": 0.0, "full_attn_ms": 0.0, "mlp_ms": 0.0, "kivi_dequant_ms": 0.0}
            active_starts: Dict[int, float] = {}
            hooks = []

            def _make_pre(bucket: str):
                def _pre(mod, _inp):
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    active_starts[id(mod)] = time.perf_counter()
                return _pre

            def _make_post(bucket: str):
                def _post(mod, _inp, _out):
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = active_starts.pop(id(mod), None)
                    if t0 is not None:
                        timers[bucket] += (time.perf_counter() - t0) * 1000.0
                return _post

            for layer in model.backbone.layers:
                if getattr(layer, "layer_type", None) == "linear_attention":
                    hooks.append(layer.linear_attn.register_forward_pre_hook(_make_pre("deltanet_ms")))
                    hooks.append(layer.linear_attn.register_forward_hook(_make_post("deltanet_ms")))
                else:
                    hooks.append(layer.self_attn.register_forward_pre_hook(_make_pre("full_attn_ms")))
                    hooks.append(layer.self_attn.register_forward_hook(_make_post("full_attn_ms")))
                hooks.append(layer.mlp.register_forward_pre_hook(_make_pre("mlp_ms")))
                hooks.append(layer.mlp.register_forward_hook(_make_post("mlp_ms")))

            # Wrap get_full_kv on FastContiguousKIVICache to isolate KIVI dequant time inside full_attn_ms
            orig_get_kv = None
            if isinstance(c, FastContiguousKIVICache) and bits in (4, 8):
                orig_get_kv = c.get_full_kv
                def _timed_get_kv(layer_idx: int, _orig=orig_get_kv):
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    tk0 = time.perf_counter()
                    res = _orig(layer_idx)
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    timers["kivi_dequant_ms"] += (time.perf_counter() - tk0) * 1000.0
                    return res
                c.get_full_kv = _timed_get_kv  # type: ignore[assignment]

            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_all0 = time.perf_counter()
            for di in range(n_steps):
                _ = model(torch.full((bsz, 1), 100 + di, dtype=torch.long, device=dev), cache=c, num_loops=loops, compute_logits=True)
                c.evict_full_kv_if_needed(w_chunk=64, t_keep_override=t_keep)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            total_step_ms = (time.perf_counter() - t_all0) * 1000.0 / max(1, n_steps)

            for h in hooks:
                h.remove()
            if orig_get_kv is not None:
                c.get_full_kv = orig_get_kv  # type: ignore[assignment]

            dn_ms = timers["deltanet_ms"] / n_steps
            fa_ms = timers["full_attn_ms"] / n_steps
            mlp_ms = timers["mlp_ms"] / n_steps
            kivi_ms = timers["kivi_dequant_ms"] / n_steps
            other_ms = max(0.0, total_step_ms - (dn_ms + fa_ms + mlp_ms))
            row = {
                "config": label,
                "batch_size": bsz,
                "context_len": ctx_len,
                "num_loops": loops,
                "kv_bits": bits,
                "oom": False,
                "total_step_ms": round(total_step_ms, 2),
                "deltanet_18l_ms": round(dn_ms, 2),
                "full_attn_6l_ms": round(fa_ms, 2),
                "kivi_dequant_ms": round(kivi_ms, 2),
                "mlp_24l_ms": round(mlp_ms, 2),
                "norm_lmhead_other_ms": round(other_ms, 2),
                "deltanet_pct": round(100.0 * dn_ms / max(total_step_ms, 1e-6), 1),
                "full_attn_pct": round(100.0 * fa_ms / max(total_step_ms, 1e-6), 1),
                "mlp_pct": round(100.0 * mlp_ms / max(total_step_ms, 1e-6), 1),
                "kivi_dequant_pct": round(100.0 * kivi_ms / max(total_step_ms, 1e-6), 1),
            }
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            row = {"config": label, "batch_size": bsz, "context_len": ctx_len, "num_loops": loops, "kv_bits": bits, "oom": True}
        rows.append(row)
        print(f"[Block1E-Microarch] {row}")
    return rows


@torch.no_grad()
def verify_fp16_turing_stability(model_dir: Path, adapter_ckpt: Path, device: torch.device, out_path: Path) -> Dict[str, Any]:
    """Explicit FP16 (exact Kaggle Tesla T4 sm_75 precision) stability & logit parity gate on real Qwen3.5-2B."""
    from safetensors.torch import load_file
    from hl2c_adapter.adapter_pt import SubDAGLoopModel
    from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
    from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache
    from hl2c_v22.turing_sm75_patch import apply_turing_sm75_patches

    tc = Qwen35TextConfig.from_hf_json(model_dir / "config.json")
    ac = HL2CAdapterConfig(mdag_slots=128, enable_coda_lora=False)
    m_fp16 = SubDAGLoopModel(tc, ac)
    state: Dict[str, torch.Tensor] = {}
    for sf in sorted(model_dir.glob("*.safetensors")):
        state.update(load_file(str(sf)))
    m_fp16.backbone.load_from_hf_state_dict(state, strict=True)
    m_fp16 = m_fp16.to(device=device, dtype=torch.float16).eval()
    ckpt = torch.load(adapter_ckpt, map_location=device, weights_only=False)
    sd = ckpt.get("adapter_state_dict", ckpt)
    sd_cast = {k: v.to(device=device, dtype=torch.float16) if v.is_floating_point() else v.to(device=device) for k, v in sd.items()}
    m_fp16.load_state_dict(sd_cast, strict=False)
    sdpa_fp16 = apply_turing_sm75_patches(m_fp16.backbone)

    torch.manual_seed(42)
    ids = torch.randint(10, 50000, (1, 1280), device=device)
    checks = []
    for label, loops, bits, dn_dt in (
        ("FP16_Stock_R1", 1, 16, "fp32"),
        ("FP16_HL2C_KIVI8_FP32DN_R2", 2, 8, "fp32"),
        ("FP16_HL2C_KIVI8_FP16DN_R2", 2, 8, "fp16"),
        ("FP16_HL2C_KIVI4_FP32DN_R2", 2, 4, "fp32"),
    ):
        c = FastContiguousKIVICache(tc, n_sink=16, t_keep=1024, page_size=64, kv_bits=bits, residual_len=128, deltanet_state_dtype=dn_dt)
        finite_all = True
        max_abs_logit = 0.0
        for s in range(0, 1280, 512):
            e = min(s + 512, 1280)
            out = m_fp16(ids[:, s:e], cache=c, num_loops=loops, compute_logits=(e == 1280))
            c.evict_full_kv_if_needed(w_chunk=64, t_keep_override=1024)
            if e == 1280:
                finite_all = finite_all and bool(torch.isfinite(out.logits).all().item())
                max_abs_logit = max(max_abs_logit, float(out.logits.float().abs().max().item()))
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for _ in range(16):
            out_d = m_fp16(nxt, cache=c, num_loops=loops, compute_logits=True)
            c.evict_full_kv_if_needed(w_chunk=64, t_keep_override=1024)
            finite_all = finite_all and bool(torch.isfinite(out_d.logits).all().item())
            max_abs_logit = max(max_abs_logit, float(out_d.logits.float().abs().max().item()))
            nxt = out_d.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        checks.append({
            "mode": label,
            "finite": finite_all,
            "max_abs_logit": round(max_abs_logit, 3),
            "fp16_clamp_events": int(getattr(c, "fp16_clamp_events", 0)),
            "nonfinite_events": int(getattr(c, "nonfinite_events", 0)),
            "evicted_tokens": int(c.total_evicted_tokens),
        })
        print(f"[FP16-TuringGate] {checks[-1]}")

    del m_fp16, state
    if device.type == "cuda":
        torch.cuda.empty_cache()
    payload = {"dtype": "torch.float16", "sdpa": sdpa_fp16, "checks": checks, "all_pass": all(x["finite"] and x["nonfinite_events"] == 0 for x in checks)}
    _save_json(out_path, payload)
    return payload


def _measure_model_step_weight_bytes(model: Any) -> Tuple[int, int]:
    """Return exact (R=1 backbone weight bytes, R=2 extra core+adapter bytes) from live model."""
    bb_bytes = sum(p.numel() * p.element_size() for p in model.backbone.parameters())
    cfg = model.adapter_cfg
    core_bytes = sum(
        p.numel() * p.element_size()
        for idx in range(cfg.core_start, cfg.core_end)
        for p in model.backbone.layers[idx].parameters()
    )
    ad_bytes = (
        sum(p.numel() * p.element_size() for p in model.orthoinj.parameters())
        + sum(p.numel() * p.element_size() for p in model.lora_modules.parameters())
    )
    return int(bb_bytes), int(core_bytes + ad_bytes)


@torch.no_grad()
def run_block1_systems(
    model: Any,
    out_path: Path,
    scaling_lengths: Sequence[int] = (2048, 4096, 8192, 16384, 32768),
    batch_sizes: Sequence[int] = (1, 4, 8, 16, 24, 32, 48, 64),
    multibatch_ctx_len: int = 16384,
    run_microarch: bool = True,
) -> Dict[str, Any]:
    """Block 1: FastContiguousKIVI B=1 4K + HBM Roofline + PCIe H2D DMA + 2K-32K Scaling + Multi-Batch 16K."""
    from hl2c_adapter.backbone_pt import HybridKVCache
    from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache

    dev = next(model.parameters()).device
    bb_bytes, extra_r2_bytes = _measure_model_step_weight_bytes(model)
    # T4 theoretical peak HBM bandwidth = 320 GB/s (L4 = 300 GB/s)
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    peak_bw_gbs = 300.0 if "L4" in gpu_name else 320.0

    # Warmup kernels once
    vocab_lim = min(50000, model.text_cfg.vocab_size)
    wc = FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=1024, page_size=64, kv_bits=8, residual_len=128)
    _ = model(torch.randint(10, vocab_lim, (1, 256), device=dev), cache=wc, num_loops=2, compute_logits=True)
    _ = model(torch.tensor([[50]], device=dev), cache=wc, num_loops=2, compute_logits=True)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    del wc
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 1A. FastContiguousKIVICache B=1, 4K + Roofline
    b1_rows = []
    b1_len = min(4096, max(scaling_lengths))
    b1_configs = [
        ("Stock_FullKV_R1", 1, 131072, 16, "fp32"),
        ("HL2C_v22_FP16_R2", 2, b1_len, 16, "fp32"),
        ("HL2C_v22_FastKIVI_INT8_R2", 2, b1_len, 8, "fp32"),
        ("HL2C_v22_FastKIVI_INT4_R2", 2, b1_len, 4, "fp32"),
    ]
    for label, loops, t_keep, bits, dn_dt in b1_configs:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
        c = (
            HybridKVCache(model.text_cfg, n_sink=16, t_keep=t_keep)
            if (bits == 16 and t_keep > 65536)
            else FastContiguousKIVICache(
                model.text_cfg, n_sink=16, t_keep=t_keep, page_size=64, kv_bits=bits, residual_len=128, deltanet_state_dtype=dn_dt
            )
        )
        ids = torch.randint(10, vocab_lim, (1, b1_len), device=dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        tp0 = time.perf_counter()
        for s in range(0, b1_len, 512):
            _ = model(ids[:, s : min(s + 512, b1_len)], cache=c, num_loops=loops, compute_logits=False)
            c.evict_full_kv_if_needed(w_chunk=64, t_keep_override=t_keep)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - tp0) * 1000.0

        for wi in range(2):
            _ = model(torch.tensor([[50 + wi]], device=dev), cache=c, num_loops=loops, compute_logits=True)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        td0 = time.perf_counter()
        n_dec = 20
        for di in range(n_dec):
            _ = model(torch.tensor([[100 + di]], device=dev), cache=c, num_loops=loops, compute_logits=True)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        tpot_ms = (time.perf_counter() - td0) * 1000.0 / n_dec
        st = c.clone_state_summary()
        peak_mib = (torch.cuda.max_memory_allocated(dev) / (1024**2)) if dev.type == "cuda" else 0.0

        weight_bytes = bb_bytes + (extra_r2_bytes if loops >= 2 else 0)
        # During R=2 decode, quantized KV & DeltaNet states are read in Pass 0 and Pass 1
        state_reads = st["total_bytes"] * (2 if loops >= 2 else 1)
        total_bytes_step = weight_bytes + state_reads
        achieved_gbs = (total_bytes_step / 1e9) / max(tpot_ms * 1e-3, 1e-9)
        b1_rows.append({
            "variant": label,
            "context_len": b1_len,
            "kv_mib": round(st["full_attn_kv_bytes"] / (1024**2), 3),
            "deltanet_mib": round(st["deltanet_state_bytes"] / (1024**2), 3),
            "total_state_mib": round(st["total_bytes"] / (1024**2), 3),
            "peak_vram_mib": round(peak_mib, 1),
            "prefill_ms": round(prefill_ms, 2),
            "tpot_ms": round(tpot_ms, 3),
            "decode_tok_s": round(1000.0 / max(tpot_ms, 1e-6), 2),
            "step_bytes_gb": round(total_bytes_step / 1e9, 3),
            "achieved_hbm_gb_s": round(achieved_gbs, 2),
            "hbm_util_pct": round(100.0 * achieved_gbs / peak_bw_gbs, 2),
        })
        print(f"[Block1-B1] {label:28s} | KV={b1_rows[-1]['kv_mib']:6.2f} MiB | TPOT={tpot_ms:6.2f} ms | HBM={achieved_gbs:5.1f} GB/s")

    # 1B. Pinned PCIe H2D DMA profiling
    pcie_dma: Dict[str, Any] = {}
    if dev.type == "cuda":
        for k_pages, label in ((4, "4pages_6layers_1.50MiB"), (6, "6pages_6layers_2.25MiB")):
            n_bytes_per_layer = k_pages * 64 * 2 * 2 * 256  # approximate K+V INT8 payload across H_kv=2, D=256
            payload_cpu = torch.empty((6, n_bytes_per_layer), dtype=torch.uint8, pin_memory=True)
            for _ in range(5):
                _ = payload_cpu.to(dev, non_blocking=False)
            torch.cuda.synchronize()
            tdma0 = time.perf_counter()
            for _ in range(50):
                _ = payload_cpu.to(dev, non_blocking=False)
            torch.cuda.synchronize()
            dma_ms = (time.perf_counter() - tdma0) * 1000.0 / 50.0
            n_mib = payload_cpu.numel() / (1024**2)
            bw_gbs = (payload_cpu.numel() / 1e9) / max(dma_ms * 1e-3, 1e-9)
            pcie_dma[label] = {"payload_mib": round(n_mib, 3), "h2d_ms": round(dma_ms, 4), "pcie_gb_s": round(bw_gbs, 2)}
        print("[Block1-PCIe]", json.dumps(pcie_dma))

    # 1C. Fair Context Scaling (2K..32K, B=1)
    scale_rows = []
    scale_configs = [
        ("Stock_FullKV_R1", 1, 131072, 16),
        ("HL2C_v22_FastKIVI_INT8_4K_R2", 2, 4096, 8),
        ("HL2C_v22_FastKIVI_INT4_4K_R2", 2, 4096, 4),
    ]
    for name, loops, t_keep, bits in scale_configs:
        for ctx_len in scaling_lengths:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            try:
                c = (
                    HybridKVCache(model.text_cfg, n_sink=16, t_keep=t_keep)
                    if (bits == 16 and t_keep > 65536)
                    else FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=t_keep, page_size=64, kv_bits=bits, residual_len=128)
                )
                ids = torch.randint(10, vocab_lim, (1, ctx_len), device=dev)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for s in range(0, ctx_len, 512):
                    _ = model(ids[:, s : min(s + 512, ctx_len)], cache=c, num_loops=loops, compute_logits=False)
                    c.evict_full_kv_if_needed(w_chunk=64, t_keep_override=t_keep)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                prefill_ms = (time.perf_counter() - t0) * 1000.0
                for wi in range(2):
                    _ = model(torch.tensor([[50 + wi]], device=dev), cache=c, num_loops=loops, compute_logits=True)
                    c.evict_full_kv_if_needed(w_chunk=64, t_keep_override=t_keep)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                td0 = time.perf_counter()
                for di in range(15):
                    _ = model(torch.tensor([[100 + di]], device=dev), cache=c, num_loops=loops, compute_logits=True)
                    c.evict_full_kv_if_needed(w_chunk=64, t_keep_override=t_keep)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                tpot_ms = (time.perf_counter() - td0) * 1000.0 / 15.0
                st = c.clone_state_summary()
                peak_mib = (torch.cuda.max_memory_allocated(dev) / (1024**2)) if dev.type == "cuda" else 0.0
                scale_rows.append({
                    "variant": name,
                    "context_len": ctx_len,
                    "oom": False,
                    "kv_gpu_mib": round(st["full_attn_kv_bytes"] / (1024**2), 3),
                    "total_state_mib": round(st["total_bytes"] / (1024**2), 3),
                    "peak_vram_mib": round(peak_mib, 1),
                    "prefill_ms": round(prefill_ms, 2),
                    "tpot_ms": round(tpot_ms, 3),
                    "decode_tok_s": round(1000.0 / max(tpot_ms, 1e-6), 2),
                })
                print(f"[Scale] {name:30s} T={ctx_len:5d} | KV={scale_rows[-1]['kv_gpu_mib']:6.2f} MiB | Pre={prefill_ms:7.1f} ms | TPOT={tpot_ms:5.2f} ms")
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                scale_rows.append({"variant": name, "context_len": ctx_len, "oom": True, "kv_gpu_mib": -1.0, "total_state_mib": -1.0, "peak_vram_mib": -1.0, "prefill_ms": -1.0, "tpot_ms": -1.0, "decode_tok_s": 0.0})
                break

    # 1D. Multi-Batch Concurrency (16K, captures T4 OOM boundary!)
    batch_rows = []
    dn_half = "bf16" if (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported()) else "fp16"
    mb_configs = [
        ("Stock_FullKV_R1", 1, 131072, 16, "fp32"),
        ("HL2C_v22_FastKIVI_INT8_1K_R1", 1, 1024, 8, "fp32"),
        ("HL2C_v22_FastKIVI_INT8_1K_R2", 2, 1024, 8, "fp32"),
        (f"HL2C_v22_FastKIVI_INT8_{dn_half.upper()}DN_1K_R2", 2, 1024, 8, dn_half),
    ]
    for name, loops, t_keep, bits, dn_dt in mb_configs:
        for bsz in batch_sizes:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            try:
                c = (
                    HybridKVCache(model.text_cfg, n_sink=16, t_keep=t_keep)
                    if (bits == 16 and t_keep > 65536)
                    else FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=t_keep, page_size=64, kv_bits=bits, residual_len=128, deltanet_state_dtype=dn_dt)
                )
                ids = torch.randint(10, vocab_lim, (bsz, multibatch_ctx_len), device=dev)
                for s in range(0, multibatch_ctx_len, 512):
                    _ = model(ids[:, s : min(s + 512, multibatch_ctx_len)], cache=c, num_loops=loops, compute_logits=False)
                    c.evict_full_kv_if_needed(w_chunk=64, t_keep_override=t_keep)
                for wi in range(2):
                    _ = model(torch.full((bsz, 1), 50 + wi, dtype=torch.long, device=dev), cache=c, num_loops=loops, compute_logits=True)
                    c.evict_full_kv_if_needed(w_chunk=64, t_keep_override=t_keep)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                td0 = time.perf_counter()
                for di in range(10):
                    _ = model(torch.full((bsz, 1), 100 + di, dtype=torch.long, device=dev), cache=c, num_loops=loops, compute_logits=True)
                    c.evict_full_kv_if_needed(w_chunk=64, t_keep_override=t_keep)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                step_ms = (time.perf_counter() - td0) * 1000.0 / 10.0
                agg_tok_s = (bsz * 1000.0) / max(step_ms, 1e-6)
                st = c.clone_state_summary()
                peak_mib = (torch.cuda.max_memory_allocated(dev) / (1024**2)) if dev.type == "cuda" else 0.0
                row = {
                    "variant": name,
                    "batch_size": bsz,
                    "context_len": multibatch_ctx_len,
                    "oom": False,
                    "kv_gpu_mib": round(st["full_attn_kv_bytes"] / (1024**2), 2),
                    "total_state_mib": round(st["total_bytes"] / (1024**2), 2),
                    "peak_vram_mib": round(peak_mib, 1),
                    "step_ms": round(step_ms, 2),
                    "agg_decode_tok_s": round(agg_tok_s, 1),
                }
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                row = {"variant": name, "batch_size": bsz, "context_len": multibatch_ctx_len, "oom": True, "kv_gpu_mib": -1.0, "total_state_mib": -1.0, "peak_vram_mib": -1.0, "step_ms": -1.0, "agg_decode_tok_s": 0.0}
            batch_rows.append(row)
            print(f"[Batch16K] {name:38s} B={bsz:2d} | OOM={str(row['oom']):5s} | Peak={row['peak_vram_mib']:7.1f} MiB | Agg={row['agg_decode_tok_s']:6.1f} tok/s")
            if row["oom"]:
                break

    microarch_rows = []
    if run_microarch:
        b1_l = min(4096, max(scaling_lengths))
        mb_b = min(32, max(batch_sizes))
        mb_l = multibatch_ctx_len
        microarch_rows = run_microarch_layer_breakdown(
            model,
            batch_configs=(
                (f"Stock_FullKV_R1_B1_{b1_l}", 1, 1, b1_l, 16, "fp32"),
                (f"HL2C_v22_KIVI8_R2_B1_{b1_l}", 2, 1, b1_l, 8, "fp32"),
                (f"Stock_FullKV_R1_B{mb_b}_{mb_l}", 1, mb_b, mb_l, 16, "fp32"),
                (f"HL2C_v22_KIVI8_1K_R2_B{mb_b}_{mb_l}", 2, mb_b, mb_l, 8, "fp32"),
                (f"HL2C_v22_KIVI8_1K_R1_B{mb_b}_{mb_l}", 1, mb_b, mb_l, 8, "fp32"),
            ),
            n_steps=6 if dev.type == "cuda" else 2,
        )

    payload = {
        "peak_hbm_bandwidth_gb_s": peak_bw_gbs,
        "fast_kivi_b1_4k_roofline": b1_rows,
        "pcie_h2d_dma": pcie_dma,
        "fair_scaling": scale_rows,
        "multibatch_16k": batch_rows,
        "microarch_layer_breakdown": microarch_rows,
    }
    _save_json(out_path, payload)
    return payload


@torch.no_grad()
def _eval_wt2_single(
    model: Any,
    all_ids: List[int],
    variant: str,
    num_loops: int,
    t_keep: int,
    kv_bits: int,
    page_size: int,
    dn_dt: str,
    max_tokens: Optional[int] = None,
    checkpoint_tokens: int = 12288,
) -> Dict[str, Any]:
    from hl2c_adapter.backbone_pt import HybridKVCache
    from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache

    dev = next(model.parameters()).device
    use_ids = all_ids[: max_tokens + 1] if max_tokens is not None else all_ids
    ids = torch.tensor([use_ids], dtype=torch.long, device=dev)

    if kv_bits == 16 and page_size >= 512 and dn_dt == "fp32":
        cache = HybridKVCache(model.text_cfg, n_sink=16, t_keep=t_keep)
    else:
        cache = FastContiguousKIVICache(
            model.text_cfg, n_sink=16, t_keep=t_keep, page_size=page_size, kv_bits=kv_bits, residual_len=128, deltanet_state_dtype=dn_dt
        )

    nll_sum = 0.0
    tok_cnt = 0
    post_nll = 0.0
    post_cnt = 0
    ckpt_12k: Optional[Dict[str, Any]] = None

    total_len = int(ids.shape[1]) - 1
    for start in tqdm(range(0, total_len, 512), desc=f"WT2-{variant}", leave=False):
        end = min(start + 512, total_len)
        inp = ids[:, start:end]
        tgt = ids[:, start + 1 : end + 1]
        pos = torch.arange(start, end, device=dev).unsqueeze(0)
        out = model(inp, position_ids=pos, cache=cache, subdag_buffer=None, num_loops=num_loops, compute_logits=True)
        loss_val = float(F.cross_entropy(out.logits.float().reshape(-1, out.logits.shape[-1]), tgt.reshape(-1), reduction="sum").item())
        n_c = int(tgt.numel())
        nll_sum += loss_val
        tok_cnt += n_c
        if cache.total_evicted_tokens > 0:
            post_nll += loss_val
            post_cnt += n_c
        cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)

        if ckpt_12k is None and tok_cnt >= checkpoint_tokens:
            ckpt_12k = {
                "tokens": tok_cnt,
                "ppl": round(math.exp(min(nll_sum / max(1, tok_cnt), 20.0)), 4),
                "post_evict_ppl": round(math.exp(min(post_nll / max(1, post_cnt), 20.0)), 4) if post_cnt > 0 else None,
            }

    st = cache.clone_state_summary()
    mean_nll = nll_sum / max(1, tok_cnt)
    ppl = math.exp(min(mean_nll, 20.0))
    post_ppl = math.exp(min(post_nll / max(1, post_cnt), 20.0)) if post_cnt > 0 else ppl
    return {
        "variant": variant,
        "tokens_evaluated": tok_cnt,
        "t_keep": t_keep,
        "kv_bits": kv_bits,
        "page_size": page_size,
        "deltanet_state_dtype": dn_dt,
        "ppl": round(ppl, 4),
        "post_evict_ppl": round(post_ppl, 4),
        "kv_gpu_mib": round(st["full_attn_kv_bytes"] / (1024**2), 3),
        "total_state_mib": round(st["total_bytes"] / (1024**2), 3),
        "evicted_tokens": int(cache.total_evicted_tokens),
        "checkpoint_12k": ckpt_12k,
        "fp16_clamp_events": int(getattr(cache, "fp16_clamp_events", 0)),
        "nonfinite_events": int(getattr(cache, "nonfinite_events", 0)),
    }


def run_block2_wikitext2(
    model: Any,
    tokenizer: Any,
    wt2_path: Path,
    out_path: Path,
    max_tokens_full: Optional[int] = None,
) -> Dict[str, Any]:
    raw_texts = [json.loads(l)["text"] for l in wt2_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    joined = "\n\n".join(raw_texts)
    all_ids = tokenizer.encode(joined, add_special_tokens=False)
    if max_tokens_full is not None:
        all_ids = all_ids[: max_tokens_full + 1]

    dev = next(model.parameters()).device
    dn_half = "bf16" if (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported()) else "fp16"

    rows = []
    # Exact 12K Full-KV reference baseline
    rows.append(_eval_wt2_single(model, all_ids, "Stock_FullKV_12K_Ref_R1", 1, 131072, 16, 512, "fp32", max_tokens=min(12288, len(all_ids) - 1)))
    # Full WikiText-2 (~290K tok) sweeps
    configs = [
        ("Stock_Sliding8K_FullWT2_R1", 1, 8192, 16, 512, "fp32"),
        ("StreamingLLM_Evict1K_FP16_R1", 1, 1024, 16, 512, "fp32"),
        ("HL2C_v22_Smooth64_FP16_R2", 2, 1024, 16, 64, "fp32"),
        ("HL2C_v22_FastKIVI_INT8_FP32DN_R2", 2, 1024, 8, 64, "fp32"),
        (f"HL2C_v22_FastKIVI_INT8_{dn_half.upper()}DN_R2", 2, 1024, 8, 64, dn_half),
        ("HL2C_v22_FastKIVI_INT4_FP32DN_R2", 2, 1024, 4, 64, "fp32"),
    ]
    for vname, loops, t_keep, bits, pg, dn_dt in configs:
        r = _eval_wt2_single(model, all_ids, vname, loops, t_keep, bits, pg, dn_dt)
        rows.append(r)
        print(f"[WT2] {vname:34s} | Tok={r['tokens_evaluated']} | PPL={r['ppl']:.4f} | PostEvict={r['post_evict_ppl']:.4f} | Clamp={r['fp16_clamp_events']}")
        _save_json(out_path, {"wikitext2_results": rows})

    payload = {"wikitext2_results": rows}
    _save_json(out_path, payload)
    return payload


def run_block3_reasoning(
    model: Any,
    tokenizer: Any,
    data_dir: Path,
    out_path: Path,
    n_gsm: int = 100,
    n_math: int = 100,
    batch_size: int = 8,
    max_new_tokens: int = 256,
) -> Dict[str, Any]:
    """Block 3: Batched Exact Reasoning Regression Gate (GSM8K n=100 + MATH-500 n=100)."""
    from hl2c_adapter.backbone_pt import HybridKVCache
    from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache
    from hl2c_v22.turing_sm75_patch import batched_greedy_generate_exact
    from scripts.evaluate_full_suite import _extract_last_number, _normalize_qa, _numbers_equal

    dev = next(model.parameters()).device
    gsm_recs = json.loads((data_dir / "eval_gsm8k_test.json").read_text(encoding="utf-8"))[:n_gsm]
    math_recs = json.loads((data_dir / "eval_math500.json").read_text(encoding="utf-8"))[:n_math]

    gsm_prompts = []
    for rec in gsm_recs:
        msg = (
            "Solve the math problem concisely in a few short steps, and write the final numeric answer "
            f"on the last line as: #### <number>\n\nQuestion: {rec['question']}"
        )
        gsm_prompts.append(tokenizer.encode(_format_chat_thinking(tokenizer, msg, enable_thinking=False), return_tensors="pt").to(dev))

    math_prompts = []
    for rec in math_recs:
        msg = f"Solve this math problem concisely and put your final answer inside \\boxed{{}}.\n\nProblem: {rec['problem']}"
        math_prompts.append(tokenizer.encode(_format_chat_thinking(tokenizer, msg, enable_thinking=False), return_tensors="pt").to(dev))

    dn_half = "bf16" if (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported()) else "fp16"
    modes = [
        ("Stock_Qwen35_2B_FullKV_R1", 1, 16, "fp32", True),
        ("HL2C_v22_FP16_FP32DN_R2", 2, 16, "fp32", False),
        ("HL2C_v22_FastKIVI_INT8_FP32DN_R2", 2, 8, "fp32", False),
        (f"HL2C_v22_FastKIVI_INT8_{dn_half.upper()}DN_R2", 2, 8, dn_half, False),
        ("HL2C_v22_FastKIVI_INT4_FP32DN_R2", 2, 4, "fp32", False),
    ]

    rows: List[Dict[str, Any]] = []
    hits_by_mode: Dict[str, Dict[str, List[int]]] = {}

    for name, loops, bits, dn_dt, is_stock in modes:
        def _make_cache(_idx: int, _p: torch.Tensor, _b: int = bits, _dn: str = dn_dt, _stk: bool = is_stock) -> Any:
            if _stk:
                return HybridKVCache(model.text_cfg, n_sink=16, t_keep=4096)
            return FastContiguousKIVICache(
                model.text_cfg, n_sink=16, t_keep=4096, page_size=64, kv_bits=_b, residual_len=128, deltanet_state_dtype=_dn
            )

        t0 = time.perf_counter()
        gsm_out = batched_greedy_generate_exact(
            model, tokenizer, gsm_prompts, _make_cache, num_loops=loops, t_keep=4096, page_size=64,
            max_new_tokens=max_new_tokens, stop_strings=["\nQuestion:"], batch_size=batch_size,
        )
        math_out = batched_greedy_generate_exact(
            model, tokenizer, math_prompts, _make_cache, num_loops=loops, t_keep=4096, page_size=64,
            max_new_tokens=max_new_tokens, stop_strings=["\nProblem:"], batch_size=batch_size,
        )
        elapsed_s = time.perf_counter() - t0

        gsm_hits = [
            int(_numbers_equal(_extract_last_number(res["text"]), _extract_last_number(rec["answer"])))
            for res, rec in zip(gsm_out, gsm_recs)
        ]
        math_hits = []
        for res, rec in zip(math_out, math_recs):
            gold_ans = str(rec["answer"]).strip()
            pred = res["text"]
            ok = _numbers_equal(_extract_last_number(pred), _extract_last_number(f"\\boxed{{{gold_ans}}}")) or (
                bool(gold_ans) and _normalize_qa(gold_ans) in _normalize_qa(pred[-100:])
            )
            math_hits.append(int(ok))

        hits_by_mode[name] = {"gsm8k": gsm_hits, "math500": math_hits}
        clamp_ev = sum(r.get("fp16_clamp_events", 0) for r in gsm_out + math_out)
        nf_ev = sum(r.get("nonfinite_events", 0) for r in gsm_out + math_out)
        tpots = [r["tpot_ms_amortized"] for r in gsm_out + math_out if r.get("tpot_ms_amortized", 0) > 0]

        g_k, m_k = sum(gsm_hits), sum(math_hits)
        row = {
            "variant": name,
            "num_loops": loops,
            "kv_bits": bits,
            "deltanet_state_dtype": dn_dt,
            "gsm8k_n": len(gsm_hits),
            "gsm8k_correct": g_k,
            "gsm8k_acc_pct": round(100.0 * g_k / max(1, len(gsm_hits)), 2),
            "gsm8k_ci95_pct": list(_wilson_ci_95(g_k, len(gsm_hits))),
            "math500_n": len(math_hits),
            "math500_correct": m_k,
            "math500_acc_pct": round(100.0 * m_k / max(1, len(math_hits)), 2),
            "math500_ci95_pct": list(_wilson_ci_95(m_k, len(math_hits))),
            "amortized_median_tpot_ms": round(float(np.median(tpots)) if tpots else 0.0, 2),
            "fp16_clamp_events": clamp_ev,
            "nonfinite_events": nf_ev,
            "wall_s": round(elapsed_s, 1),
        }
        rows.append(row)
        print(
            f"[Block3-Reasoning] {name:34s} | GSM8K={row['gsm8k_acc_pct']:5.2f}% | "
            f"MATH500={row['math500_acc_pct']:5.2f}% | TPOT_amort={row['amortized_median_tpot_ms']:5.2f} ms | wall={elapsed_s:.1f}s"
        )
        _save_json(out_path, {"reasoning_regression": rows})

    # Pairwise McNemar tests vs Stock & vs v2.2 FP16 Ref
    mcnemar_tests = []
    stock_key = "Stock_Qwen35_2B_FullKV_R1"
    v22_ref_key = "HL2C_v22_FP16_FP32DN_R2"
    for r in rows:
        vk = r["variant"]
        if vk != stock_key:
            mcnemar_tests.append({
                "cmp": f"{vk}_vs_Stock",
                "gsm8k": _mcnemar_exact_p(hits_by_mode[vk]["gsm8k"], hits_by_mode[stock_key]["gsm8k"]),
                "math500": _mcnemar_exact_p(hits_by_mode[vk]["math500"], hits_by_mode[stock_key]["math500"]),
            })
        if vk not in (stock_key, v22_ref_key):
            mcnemar_tests.append({
                "cmp": f"{vk}_vs_v22FP16",
                "gsm8k": _mcnemar_exact_p(hits_by_mode[vk]["gsm8k"], hits_by_mode[v22_ref_key]["gsm8k"]),
                "math500": _mcnemar_exact_p(hits_by_mode[vk]["math500"], hits_by_mode[v22_ref_key]["math500"]),
            })

    payload = {"reasoning_regression": rows, "mcnemar_tests": mcnemar_tests}
    _save_json(out_path, payload)
    return payload


@torch.no_grad()
def run_block4_causal_musique(
    model: Any,
    tokenizer: Any,
    work_dir: Path,
    out_path: Path,
    n_samples: int = 200,
    t_keep: int = 1024,
    smoke_tiny_ext3k: bool = False,
) -> Dict[str, Any]:
    """Block 4: Controlled Same-Pages Causal Hybrid 3:1 Ablation + Competitors on MuSiQue Dev."""
    from hl2c_adapter.backbone_pt import HybridKVCache
    from hl2c_adapter.subdag_memory import SubDAGBuffer
    from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache
    from hl2c_v22.subdag_v22 import (
        CONCISE_1SHOT_INSTRUCTION,
        CenterRadiusParentIndex,
        PLSSConcisePostprocessor,
        SubDAGv22Router,
        load_aligned_ext3k_store,
    )
    from scripts.evaluate_full_suite import _qa_em_f1
    from scripts.evaluate_v21_lossless import _extract_doc_mdag, _load_selected_ext_parents_into_buf

    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    repo_root = work_dir / "hl2c-adapter-v2.0.4"
    dev_recs = json.loads((repo_root / "data" / "eval_musique_dev.json").read_text(encoding="utf-8"))[:n_samples]

    arr, ext_store, prefix_to_cgids = load_aligned_ext3k_store(
        repo_root / "artifacts" / "production_corpus",
        repo_root / "data" / "external_corpus_knowledge.jsonl",
    )
    if smoke_tiny_ext3k and arr["child_vecs"].shape[-1] != model.adapter_cfg.d_dag:
        d_s = model.adapter_cfg.d_dag
        arr = dict(arr)
        arr["parent_vecs"] = arr["parent_vecs"][:, :d_s].copy()
        arr["child_vecs"] = arr["child_vecs"][:, :, :d_s].copy()
    cr_index = CenterRadiusParentIndex(arr["child_vecs"], arr["child_gids"], arr["parent_gids"], device=dev)
    pgid_to_row = {int(g): i for i, g in enumerate(arr["parent_gids"])}
    ext_router = SubDAGv22Router(model, tokenizer, ext_store)
    plss = PLSSConcisePostprocessor()

    variant_order = [
        "Stock_Qwen35_2B_FullKV_R1",
        "StreamingLLM_Evict1K_R1",
        "KIVI_INT8_Evict1K_Only_R1",
        "Arm_A_TrueKVSwapOnly_StaleDeltaNet",
        "Arm_A0_TrueKVSwapOnly_ZeroDeltaNet",
        "Arm_C_BM25Only_Full24L_Remat",
        "Arm_B_HL2C_v22_DocMem_Pure2Hop_Full24L_Remat",
        "HL2C_v22_DocMem_Hybrid2Hop_KIVI8_Full24L_Remat",
        "HL2C_v22_Ext3K_Aligned12065_BBox_KIVI8_PLSS",
    ]
    stats: Dict[str, Dict[str, Any]] = {
        v: {"ems": [], "f1s": [], "any": 0, "all": 0, "ms": 0.0, "tok": 0.0, "max_tok": 0, "n": 0}
        for v in variant_order
    }

    def _rec_metric(vname: str, pred_raw: str, golds: List[str], ms: float = 0.0, b_len: int = 0, any_h: Optional[int] = None, all_h: Optional[int] = None, use_plss: bool = True) -> None:
        pred = plss.splice_and_clean(pred_raw) if use_plss else pred_raw.strip().splitlines()[0].strip() if pred_raw.strip() else ""
        em, f1 = _qa_em_f1(pred, golds)
        s = stats[vname]
        s["ems"].append(float(em))
        s["f1s"].append(float(f1))
        if any_h is not None:
            s["any"] += int(any_h)
        if all_h is not None:
            s["all"] += int(all_h)
        s["ms"] += ms
        s["tok"] += b_len
        s["max_tok"] = max(s["max_tok"], int(b_len))
        s["n"] += 1

    for qi, rec in enumerate(tqdm(dev_recs, desc=f"Block4-MuSiQue-n{n_samples}")):
        raw_paras = rec.get("paragraphs", [])[:60]
        chunks = [f"{p.get('title', '')}: {p.get('paragraph_text', '')}".strip() for p in raw_paras]
        supp_indices = [i for i, p in enumerate(raw_paras) if p.get("is_supporting")]
        non_supp = [i for i in range(len(chunks)) if i not in set(supp_indices)]
        question = rec["question"]
        golds = [rec["answer"]] + list(rec.get("answer_aliases", []) or [])

        # Ordered context putting supporting chunks first so Evict-1K forces them out of Full-Attn KV
        ordered_chunks = [chunks[i] for i in list(supp_indices) + non_supp]
        full_prompt = _format_chat_thinking(
            tokenizer, f"{CONCISE_1SHOT_INSTRUCTION}\n\n" + "\n\n".join(ordered_chunks) + f"\n\nQuestion: {question}\nShort Answer:",
            enable_thinking=False,
        )
        full_ids = tokenizer.encode(full_prompt, return_tensors="pt").to(dev)
        plss_full_pages = []
        # 1. Stock_Qwen35_2B_FullKV_R1 (O(N) Upper Bound)
        c_full = HybridKVCache(model.text_cfg, n_sink=16, t_keep=16384)
        p_full, _ = greedy_generate_fast(model, tokenizer, full_ids, c_full, num_loops=1, t_keep=16384, max_new_tokens=20, stop_strings=["\n\n", "\nQuestion:"])
        _rec_metric("Stock_Qwen35_2B_FullKV_R1", p_full, golds, b_len=int(full_ids.shape[1]), use_plss=False)

        # 2. StreamingLLM_Evict1K_R1
        c_ev = HybridKVCache(model.text_cfg, n_sink=16, t_keep=t_keep)
        p_ev, _ = greedy_generate_fast(model, tokenizer, full_ids, c_ev, num_loops=1, t_keep=t_keep, max_new_tokens=20, stop_strings=["\n\n", "\nQuestion:"])
        _rec_metric("StreamingLLM_Evict1K_R1", p_ev, golds, b_len=min(t_keep, int(full_ids.shape[1])), use_plss=False)

        # 3. KIVI_INT8_Evict1K_Only_R1 (Liu et al., ICML 2024 competitor without Sub-DAG)
        c_kivi_only = FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=t_keep, page_size=64, kv_bits=8, residual_len=128)
        p_ko, _ = greedy_generate_fast(model, tokenizer, full_ids, c_kivi_only, num_loops=1, t_keep=t_keep, max_new_tokens=20, stop_strings=["\n\n", "\nQuestion:"])
        _rec_metric("KIVI_INT8_Evict1K_Only_R1", p_ko, golds, b_len=min(t_keep, int(full_ids.shape[1])), use_plss=False)

        # Build DocMem M_DAG & store
        p_vecs, p_gids, c_vecs, c_gids, doc_store, idx_to_cgid = _extract_doc_mdag(model, tokenizer, chunks, dev)
        gt_doc_cgids = {idx_to_cgid[i] for i in supp_indices if i in idx_to_cgid}
        doc_buf = SubDAGBuffer(model.adapter_cfg, batch_size=1, device=dev, dtype=dtype)
        doc_buf.load_static_subgraph_1phase(0, p_vecs, p_gids, c_vecs, c_gids)
        doc_router = SubDAGv22Router(model, tokenizer, doc_store)

        # Pure 2-Hop Neural Routing (Arm B) & exact passage/question split for True Causal Isolation
        rr_pure = doc_router.route_pages_v22(question, doc_buf, mode="pure_2hop_v22", top_k_total=6, t_keep=t_keep)
        b_ids_pure, prefix_len, pages_pure, b_len_pure = doc_router.build_concise_bounded_prompt_with_split(
            rr_pure.selected_child_gids, question, t_keep=t_keep, max_recall_tokens=800,
            format_chat_fn=lambda tok, s: _format_chat_thinking(tok, s, False),
        )
        prefix_ids = b_ids_pure[:, :prefix_len]
        suffix_ids = b_ids_pure[:, prefix_len:]
        plss.register_pages(pages_pure)

        # Build post-distractor DeltaNet state S_evicted for Arm A (stale DeltaNet causal test)
        ev_ctx_ids = tokenizer.encode("\n\n".join(ordered_chunks), return_tensors="pt").to(dev)
        c_s_ev = FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=t_keep, page_size=64, kv_bits=16)
        for s in range(0, int(ev_ctx_ids.shape[1]), 512):
            _ = model(ev_ctx_ids[:, s : min(s + 512, int(ev_ctx_ids.shape[1]))], cache=c_s_ev, num_loops=2, compute_logits=False)
            c_s_ev.evict_full_kv_if_needed(w_chunk=64, t_keep_override=t_keep)

        # Shared passage prefill: populates EXACT 6 Full-Attn KV tensors (shared bit-for-bit across Arm A, A0, B)
        # AND refreshed 18 Gated DeltaNet states (retained ONLY by Arm B!)
        c_pages = FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=t_keep, page_size=64, kv_bits=16)
        for s in range(0, int(prefix_ids.shape[1]), 512):
            _ = model(prefix_ids[:, s : min(s + 512, int(prefix_ids.shape[1]))], cache=c_pages, num_loops=2, compute_logits=False)
            c_pages.evict_full_kv_if_needed(w_chunk=64, t_keep_override=t_keep)

        sel_pure = set(rr_pure.selected_child_gids)
        any_p = int(bool(gt_doc_cgids & sel_pure))
        all_p = int(gt_doc_cgids.issubset(sel_pure)) if gt_doc_cgids else 0

        # 4. Arm A: TRUE KV-Swap-Only with Stale S_evicted DeltaNet (18 DeltaNet layers NEVER process retrieved pages!)
        c_arm_a = _clone_cache_for_causal_arm(c_pages, deltanet_mode="stale", stale_deltanet_cache=c_s_ev)
        p_a, _ = greedy_generate_fast(model, tokenizer, suffix_ids, c_arm_a, num_loops=2, t_keep=t_keep, max_new_tokens=20, stop_strings=["\n\n", "\nQuestion:"])
        _rec_metric("Arm_A_TrueKVSwapOnly_StaleDeltaNet", p_a, golds, ms=rr_pure.routing_ms, b_len=b_len_pure, any_h=any_p, all_h=all_p)

        # 4b. Arm A0: TRUE KV-Swap-Only with Zeroed S=0 DeltaNet (separates missing passage memory from stale distractor noise)
        c_arm_a0 = _clone_cache_for_causal_arm(c_pages, deltanet_mode="zero")
        p_a0, _ = greedy_generate_fast(model, tokenizer, suffix_ids, c_arm_a0, num_loops=2, t_keep=t_keep, max_new_tokens=20, stop_strings=["\n\n", "\nQuestion:"])
        _rec_metric("Arm_A0_TrueKVSwapOnly_ZeroDeltaNet", p_a0, golds, ms=rr_pure.routing_ms, b_len=b_len_pure, any_h=any_p, all_h=all_p)

        # 5. Arm B: Full 24-Layer Rematerialization on BIT-IDENTICAL 6 Full-Attn KV pages & RoPE positions as Arm A/A0
        c_arm_b = _clone_cache_for_causal_arm(c_pages, deltanet_mode="remat")
        p_b, _ = greedy_generate_fast(model, tokenizer, suffix_ids, c_arm_b, num_loops=2, t_keep=t_keep, max_new_tokens=20, stop_strings=["\n\n", "\nQuestion:"])
        _rec_metric("Arm_B_HL2C_v22_DocMem_Pure2Hop_Full24L_Remat", p_b, golds, ms=rr_pure.routing_ms, b_len=b_len_pure, any_h=any_p, all_h=all_p)

        # 6. Arm C: Pure BM25 routing under identical concise PLSS prompt, Full 24L Remat, AND matched kv_bits=16
        t_bm0 = time.perf_counter()
        doc_store._ensure_index()
        bm25_gids = [g for g, _ in doc_store.child_bm25.top_k(question, k=6)]
        bm25_ordered = sorted(bm25_gids, key=lambda g: doc_store.pages[g].doc_order)
        bm25_ms = (time.perf_counter() - t_bm0) * 1000.0
        b_ids_c, pages_c, b_len_c = doc_router.build_concise_bounded_prompt(
            bm25_ordered, question, t_keep=t_keep, max_recall_tokens=800,
            format_chat_fn=lambda tok, s: _format_chat_thinking(tok, s, False),
        )
        plss.register_pages(pages_c)
        c_arm_c = FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=t_keep, page_size=64, kv_bits=16, residual_len=128)
        p_c, _ = greedy_generate_fast(model, tokenizer, b_ids_c, c_arm_c, num_loops=2, t_keep=t_keep, max_new_tokens=20, stop_strings=["\n\n", "\nQuestion:"])
        sel_c = set(bm25_ordered)
        _rec_metric("Arm_C_BM25Only_Full24L_Remat", p_c, golds, ms=bm25_ms, b_len=b_len_c, any_h=int(bool(gt_doc_cgids & sel_c)), all_h=int(gt_doc_cgids.issubset(sel_c)) if gt_doc_cgids else 0)

        # 7. HL2C_v22_DocMem_Hybrid2Hop_KIVI8_Full24L_Remat (deployed O(1) KIVI-INT8 engine)
        rr_hyb = doc_router.route_pages_v22(question, doc_buf, mode="hybrid_2hop_v22", top_k_total=6, t_keep=t_keep)
        b_ids_h, pages_h, b_len_h = doc_router.build_concise_bounded_prompt(
            rr_hyb.selected_child_gids, question, t_keep=t_keep, max_recall_tokens=800,
            format_chat_fn=lambda tok, s: _format_chat_thinking(tok, s, False),
        )
        plss.register_pages(pages_h)
        c_hyb = FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=t_keep, page_size=64, kv_bits=8, residual_len=128)
        p_h, _ = greedy_generate_fast(model, tokenizer, b_ids_h, c_hyb, num_loops=2, t_keep=t_keep, max_new_tokens=20, stop_strings=["\n\n", "\nQuestion:"])
        sel_h = set(rr_hyb.selected_child_gids)
        _rec_metric("HL2C_v22_DocMem_Hybrid2Hop_KIVI8_Full24L_Remat", p_h, golds, ms=rr_hyb.routing_ms, b_len=b_len_h, any_h=int(bool(gt_doc_cgids & sel_h)), all_h=int(gt_doc_cgids.issubset(sel_h)) if gt_doc_cgids else 0)

        # 8. HL2C_v22_Ext3K_Aligned12065_BBox_KIVI8_PLSS
        t_ext0 = time.perf_counter()
        q_ids_p = tokenizer.encode(question, truncation=True, max_length=128, return_tensors="pt").to(dev)
        h11_q, _, _, _ = model.forward_prelude(q_ids_p, cache=None)
        q_768 = model.compressor.compress_static(h11_q.mean(dim=1))[0]
        bbox_top = cr_index.top_k_parents(q_768, k=30)
        bm25_p1 = ext_store.parent_bm25.top_k(question, k=30)
        top2_c = [g for g, _ in ext_store.child_bm25.top_k(question, k=2)]
        bridge_txt = " ".join(ext_store.pages[g].text[:350] for g in top2_c if g in ext_store.pages)
        bm25_p2 = ext_store.parent_bm25.top_k(question + " " + bridge_txt, k=30)
        p_rrf: Dict[int, float] = defaultdict(float)
        for rank, (pg, _) in enumerate(bbox_top):
            p_rrf[pg] += 1.0 / (20.0 + rank + 1.0)
        for rank, (pg, sc) in enumerate(bm25_p1):
            if sc > 0.0:
                p_rrf[pg] += 1.5 / (20.0 + rank + 1.0)
        for rank, (pg, sc) in enumerate(bm25_p2):
            if sc > 0.0:
                p_rrf[pg] += 1.2 / (20.0 + rank + 1.0)
        sel_15 = [pg for pg, _ in sorted(p_rrf.items(), key=lambda kv: kv[1], reverse=True)[:15]]
        ext_buf = _load_selected_ext_parents_into_buf(model, arr, pgid_to_row, sel_15, dev, dtype)
        rr_ext = ext_router.route_pages_v22(question, ext_buf, mode="hybrid_2hop_v22", top_k_total=6, t_keep=t_keep)
        ext_ms = (time.perf_counter() - t_ext0) * 1000.0
        b_ids_e, pages_e, b_len_e = ext_router.build_concise_bounded_prompt(
            rr_ext.selected_child_gids, question, t_keep=t_keep, max_recall_tokens=800,
            format_chat_fn=lambda tok, s: _format_chat_thinking(tok, s, False),
        )
        plss.register_pages(pages_e)
        c_ext = FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=t_keep, page_size=64, kv_bits=8, residual_len=128)
        p_e, _ = greedy_generate_fast(model, tokenizer, b_ids_e, c_ext, num_loops=2, t_keep=t_keep, max_new_tokens=20, stop_strings=["\n\n", "\nQuestion:"])
        sel_ext = set(rr_ext.selected_child_gids)
        gt_ext_cgids: Set[int] = set()
        all_supp_hit = True
        for si in supp_indices:
            cgs = prefix_to_cgids.get(chunks[si][:80].strip().lower(), [])
            gt_ext_cgids.update(cgs)
            if cgs and not (set(cgs) & sel_ext):
                all_supp_hit = False
        _rec_metric(
            "HL2C_v22_Ext3K_Aligned12065_BBox_KIVI8_PLSS", p_e, golds, ms=ext_ms, b_len=b_len_e,
            any_h=int(bool(gt_ext_cgids & sel_ext)), all_h=int(all_supp_hit and bool(gt_ext_cgids)),
        )

        if (qi + 1) % 25 == 0:
            _save_json(out_path, {"progress_n": qi + 1, "partial": {k: {"n": v["n"], "em": round(100 * np.mean(v["ems"]), 2)} for k, v in stats.items()}})

    rows = []
    for vname in variant_order:
        s = stats[vname]
        n = max(1, s["n"])
        em_arr = s["ems"]
        f1_arr = s["f1s"]
        rows.append({
            "variant": vname,
            "n_samples": s["n"],
            "t_keep": t_keep,
            "em_pct": round(100.0 * float(np.mean(em_arr)), 2),
            "em_ci95_pct": list(_wilson_ci_95(int(sum(em_arr)), s["n"])),
            "f1_pct": round(100.0 * float(np.mean(f1_arr)), 2),
            "f1_ci95_pct": list(_bootstrap_ci_95(f1_arr)),
            "any_support_recall_pct": round(100.0 * s["any"] / n, 2),
            "all_hops_recall_pct": round(100.0 * s["all"] / n, 2),
            "avg_routing_ms": round(s["ms"] / n, 2),
            "avg_active_tokens": round(s["tok"] / n, 1),
            "max_active_tokens": int(s["max_tok"]),
        })
        print(f"[Block4] {vname:44s} | EM={rows[-1]['em_pct']:5.2f}% | F1={rows[-1]['f1_pct']:5.2f}% | Any={rows[-1]['any_support_recall_pct']:5.2f}%")

    # Significance tests
    sig = {
        "ArmB_Pure2Hop_vs_ArmA_TrueKVSwap_StaleDN": _mcnemar_exact_p(
            stats["Arm_B_HL2C_v22_DocMem_Pure2Hop_Full24L_Remat"]["ems"],
            stats["Arm_A_TrueKVSwapOnly_StaleDeltaNet"]["ems"],
        ),
        "ArmB_Pure2Hop_vs_ArmA0_TrueKVSwap_ZeroDN": _mcnemar_exact_p(
            stats["Arm_B_HL2C_v22_DocMem_Pure2Hop_Full24L_Remat"]["ems"],
            stats["Arm_A0_TrueKVSwapOnly_ZeroDeltaNet"]["ems"],
        ),
        "ArmA0_ZeroDN_vs_ArmA_StaleDN": _mcnemar_exact_p(
            stats["Arm_A0_TrueKVSwapOnly_ZeroDeltaNet"]["ems"],
            stats["Arm_A_TrueKVSwapOnly_StaleDeltaNet"]["ems"],
        ),
        "ArmB_Pure2Hop_vs_ArmC_BM25Only": _mcnemar_exact_p(
            stats["Arm_B_HL2C_v22_DocMem_Pure2Hop_Full24L_Remat"]["ems"],
            stats["Arm_C_BM25Only_Full24L_Remat"]["ems"],
        ),
        "Hybrid2Hop_KIVI8_vs_ArmC_BM25Only": _mcnemar_exact_p(
            stats["HL2C_v22_DocMem_Hybrid2Hop_KIVI8_Full24L_Remat"]["ems"],
            stats["Arm_C_BM25Only_Full24L_Remat"]["ems"],
        ),
        "ArmB_Pure2Hop_vs_StreamingLLM": _mcnemar_exact_p(
            stats["Arm_B_HL2C_v22_DocMem_Pure2Hop_Full24L_Remat"]["ems"],
            stats["StreamingLLM_Evict1K_R1"]["ems"],
        ),
    }
    payload = {"musique_causal_ablation": rows, "mcnemar_significance": sig}
    _save_json(out_path, payload)
    return payload


@torch.no_grad()
def run_block5_ruler(
    model: Any,
    tokenizer: Any,
    musique_path: Path,
    out_path: Path,
    lengths: Sequence[int] = (4096, 8192, 16384, 32768),
    n_per_task_len: int = 25,
    subdag_qa_lengths: Sequence[int] = (16384, 32768),
) -> Dict[str, Any]:
    """Block 5: RULER-Core (NIAH_MK, VT, CWE, QA_MultiDoc) across 4K..32K + Sub-DAG 1K on QA."""
    from hl2c_adapter.backbone_pt import HybridKVCache
    from hl2c_adapter.subdag_memory import SubDAGBuffer
    from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache
    from hl2c_v22.subdag_v22 import PLSSConcisePostprocessor, SubDAGv22Router
    from ruler_core_synth import generate_ruler_core_suite, score_ruler_prediction
    from scripts.evaluate_full_suite import _qa_em_f1
    from scripts.evaluate_v21_lossless import _extract_doc_mdag

    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    samples = generate_ruler_core_suite(tokenizer, musique_path, lengths=lengths, n_per_task_len=n_per_task_len, seed=42)

    variants = [
        ("Stock_FullKV_R1", 1, 65536, 16),
        ("StreamingLLM_Evict1K_R1", 1, 1024, 16),
        ("HL2C_v22_FastKIVI_INT8_4K_R2", 2, 4096, 8),
    ]
    agg: Dict[Tuple[str, int, str], List[float]] = defaultdict(list)
    summary_rows: List[Dict[str, Any]] = []

    for vname, loops, t_keep, bits in variants:
        for item in tqdm(samples, desc=f"RULER-{vname}", leave=False):
            p_txt = _format_chat_thinking(tokenizer, item["prompt"], enable_thinking=False)
            p_ids = tokenizer.encode(p_txt, return_tensors="pt").to(dev)
            c = (
                HybridKVCache(model.text_cfg, n_sink=16, t_keep=t_keep)
                if bits == 16
                else FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=t_keep, page_size=64, kv_bits=bits, residual_len=128)
            )
            pred, _ = greedy_generate_fast(model, tokenizer, p_ids, c, num_loops=loops, t_keep=t_keep, page_size=64, max_new_tokens=32, stop_strings=["\n\n"])
            sc = score_ruler_prediction(item["task"], pred, item["gold"], qa_em_f1_fn=_qa_em_f1)
            agg[(vname, item["context_len"], item["task"])].append(sc["score"])

        for L in lengths:
            task_scores = {}
            for tname in ("NIAH_MK", "VT", "CWE", "QA_MultiDoc"):
                vals = agg[(vname, L, tname)]
                task_scores[tname] = round(100.0 * float(np.mean(vals)), 2) if vals else 0.0
            overall = round(float(np.mean(list(task_scores.values()))), 2)
            row = {"variant": vname, "context_len": L, "overall_pct": overall, **task_scores, "n_per_task": n_per_task_len}
            summary_rows.append(row)
            print(f"[RULER] {vname:30s} L={L:5d} | Avg={overall:5.2f}% | {task_scores}")
        _save_json(out_path, {"ruler_results": summary_rows})

    # Additional O(1) T_keep=1024 Sub-DAG Remat arm on QA_MultiDoc at 16K & 32K
    qa_subdag_items = [it for it in samples if it["task"] == "QA_MultiDoc" and it["context_len"] in set(subdag_qa_lengths)]
    plss = PLSSConcisePostprocessor()
    qa_sub_scores: Dict[int, List[float]] = defaultdict(list)
    for item in tqdm(qa_subdag_items, desc="RULER-QA-SubDAG1K", leave=False):
        chunks = item.get("chunks") or [item["prompt"][i : i + 1600] for i in range(0, len(item["prompt"]), 1600)]
        # Split oversized chunks to <= 1600 chars so token length <= 512 per chunk
        norm_chunks: List[str] = []
        for ch in chunks:
            for j in range(0, len(ch), 1600):
                piece = ch[j : j + 1600].strip()
                if piece:
                    norm_chunks.append(piece)
        # SubDAGBuffer holds up to 128 slots -> select coarse chunks or top BM25 prefilter if > 60 chunks
        if len(norm_chunks) > 60:
            from hl2c_adapter.lossless_page_router import EvictedPageStore
            tmp_st = EvictedPageStore()
            for ci, txt in enumerate(norm_chunks):
                tmp_st.add_page(ci, ci, txt, token_ids=[], doc_order=ci)
            tmp_st.finalize_index()
            top60 = sorted([g for g, _ in tmp_st.child_bm25.top_k(item["question"], k=60)])
            norm_chunks = [norm_chunks[g] for g in top60]

        p_vecs, p_gids, c_vecs, c_gids, doc_store, _ = _extract_doc_mdag(model, tokenizer, norm_chunks, dev)
        doc_buf = SubDAGBuffer(model.adapter_cfg, batch_size=1, device=dev, dtype=dtype)
        doc_buf.load_static_subgraph_1phase(0, p_vecs, p_gids, c_vecs, c_gids)
        router = SubDAGv22Router(model, tokenizer, doc_store)
        rr = router.route_pages_v22(item["question"], doc_buf, mode="hybrid_2hop_v22", top_k_total=6, t_keep=1024)
        b_ids, chosen_pages, _ = router.build_concise_bounded_prompt(
            rr.selected_child_gids, item["question"], t_keep=1024, max_recall_tokens=800,
            format_chat_fn=lambda tok, s: _format_chat_thinking(tok, s, False),
        )
        plss.register_pages(chosen_pages)
        c_sub = FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=1024, page_size=64, kv_bits=8, residual_len=128)
        pred_raw, _ = greedy_generate_fast(model, tokenizer, b_ids, c_sub, num_loops=2, t_keep=1024, max_new_tokens=20, stop_strings=["\n\n", "\nQuestion:"])
        pred = plss.splice_and_clean(pred_raw)
        sc = score_ruler_prediction("QA_MultiDoc", pred, item["gold"], qa_em_f1_fn=_qa_em_f1)
        qa_sub_scores[item["context_len"]].append(sc["score"])

    subdag_qa_rows = [
        {"variant": "HL2C_v22_SubDAG_Remat_1K", "context_len": L, "QA_MultiDoc": round(100.0 * float(np.mean(vals)), 2), "n": len(vals)}
        for L, vals in sorted(qa_sub_scores.items())
    ]
    payload = {"ruler_results": summary_rows, "ruler_qa_subdag_1k": subdag_qa_rows}
    _save_json(out_path, payload)
    return payload


def _extract_aime_int(text: str) -> Optional[str]:
    """Extract canonical integer answer (0..999) from Thinking-mode AIME response."""
    tail = text.split("</think>")[-1] if "</think>" in text else text[-600:]
    m_box = re.findall(r"\\boxed\{([^{}]+)\}", tail)
    if not m_box:
        m_box = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m_box:
        nums = re.findall(r"\d+", m_box[-1])
        if nums:
            return str(int(nums[-1]) % 1000)
    m_fin = re.findall(r"(?:Final Answer|Answer|####)[:\s]*\**(\d{1,3})\b", tail, flags=re.IGNORECASE)
    if m_fin:
        return str(int(m_fin[-1]) % 1000)
    nums = re.findall(r"\b(\d{1,3})\b", tail)
    return str(int(nums[-1])) if nums else None


def _load_aime_2026_records(work_dir: Path, max_n: int = 30) -> List[Dict[str, str]]:
    local_json = work_dir / "hl2c-adapter-v2.0.4" / "data" / "eval_aime_2026.json"
    if local_json.exists():
        raw = json.loads(local_json.read_text(encoding="utf-8"))
        return [{"problem": r.get("problem", r.get("question", "")), "answer": str(r.get("answer", "")).strip()} for r in raw[:max_n]]

    try:
        from datasets import load_dataset
    except ImportError:
        load_dataset = None

    for repo, split in (("MathArena/aime_2026", "train"), ("math-ai/aime26", "test"), ("zhenghaoxu/aime-2026", "train")):
        if load_dataset is not None:
            try:
                ds = load_dataset(repo, split=split)
                recs = []
                for row in ds:
                    prob = row.get("problem") or row.get("question") or row.get("Problem") or ""
                    ans = str(row.get("answer") or row.get("Answer") or row.get("solution") or "").strip()
                    if prob and ans:
                        recs.append({"problem": prob, "answer": ans})
                if recs:
                    print(f"[AIME2026] Loaded {len(recs)} problems from HF dataset {repo} ({split})")
                    return recs[:max_n]
            except Exception as exc:
                print(f"[AIME2026] Note: could not load {repo} ({exc})")
    raise RuntimeError("Unable to load AIME 2026 dataset from Hugging Face or local cache.")


def run_block6_aime2026_shard(
    model: Any,
    tokenizer: Any,
    work_dir: Path,
    out_path: Path,
    shard_idx: int = 0,
    num_shards: int = 2,
    batch_size: int = 5,
    max_new_tokens: int = 16384,
    max_hours: float = 10.5,
    start_wall_time: Optional[float] = None,
) -> Dict[str, Any]:
    """Block 6: AIME 2026 Long-CoT Thinking Mode (Stock vs v2.2 Standard vs v2.2 Prompt-Pinned)."""
    from hl2c_adapter.backbone_pt import HybridKVCache
    from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache
    from hl2c_v22.turing_sm75_patch import batched_greedy_generate_exact

    dev = next(model.parameters()).device
    t_start = start_wall_time or time.perf_counter()
    all_recs = _load_aime_2026_records(work_dir, max_n=30)
    shard_recs = [r for idx, r in enumerate(all_recs) if (idx % num_shards) == shard_idx]

    prompt_tensors = []
    for rec in shard_recs:
        msg = (
            "Solve the following AIME problem step by step. Put your final integer answer (between 000 and 999) "
            f"inside \\boxed{{}}.\n\nProblem: {rec['problem']}"
        )
        p_txt = _format_chat_thinking(tokenizer, msg, enable_thinking=True)
        prompt_tensors.append(tokenizer.encode(p_txt, return_tensors="pt").to(dev))

    modes = [
        ("Stock_FullKV_R1", 1, 32768, 16, False),
        ("HL2C_v22_FastKIVI_INT8_4K_R2", 2, 4096, 8, False),
        ("HL2C_v22_FastKIVI_INT8_4K_PromptPinned_R2", 2, 4096, 8, True),
    ]
    results = []
    for vname, loops, t_keep, bits, pin_prompt in modes:
        elapsed_hr = (time.perf_counter() - t_start) / 3600.0
        if elapsed_hr > max_hours:
            print(f"[AIME2026] Time guard reached ({elapsed_hr:.2f}h > {max_hours}h), stopping cleanly before {vname}.")
            break

        def _make_cache(idx: int, p_ids: torch.Tensor, _b: int = bits, _tk: int = t_keep, _pin: bool = pin_prompt) -> Any:
            sink = int(p_ids.shape[1]) if _pin else 16
            if _b == 16:
                return HybridKVCache(model.text_cfg, n_sink=sink, t_keep=_tk)
            return FastContiguousKIVICache(model.text_cfg, n_sink=sink, t_keep=_tk, page_size=64, kv_bits=_b, residual_len=128)

        t0 = time.perf_counter()
        outs = batched_greedy_generate_exact(
            model, tokenizer, prompt_tensors, _make_cache,
            num_loops=loops, t_keep=t_keep, page_size=64, max_new_tokens=max_new_tokens,
            stop_strings=[], batch_size=batch_size,
        )
        wall_s = time.perf_counter() - t0
        details = []
        ok_cnt = 0
        trunc_cnt = 0
        gen_lens = []
        for rec, out in zip(shard_recs, outs):
            pred_int = _extract_aime_int(out["text"])
            gold_int = str(int(re.findall(r"\d+", rec["answer"])[-1]) % 1000)
            hit = int(pred_int is not None and pred_int == gold_int)
            ok_cnt += hit
            trunc = int(out["gen_tokens"] >= max_new_tokens and "</think>" not in out["text"])
            trunc_cnt += trunc
            gen_lens.append(out["gen_tokens"])
            details.append({"gold": gold_int, "pred": pred_int, "hit": hit, "gen_tokens": out["gen_tokens"], "truncated": trunc, "evicted_tokens": out["evicted_tokens"]})

        row = {
            "variant": vname,
            "shard_idx": shard_idx,
            "num_shards": num_shards,
            "n_problems": len(shard_recs),
            "correct": ok_cnt,
            "acc_pct": round(100.0 * ok_cnt / max(1, len(shard_recs)), 2),
            "avg_gen_tokens": round(float(np.mean(gen_lens)) if gen_lens else 0.0, 1),
            "truncated_count": trunc_cnt,
            "wall_s": round(wall_s, 1),
            "details": details,
        }
        results.append(row)
        _save_json(out_path, {"aime2026_shard_results": results})
        print(f"[AIME2026 shard={shard_idx}] {vname:42s} | {ok_cnt}/{len(shard_recs)} ({row['acc_pct']:.2f}%) | avg_tok={row['avg_gen_tokens']:.0f} | wall={wall_s:.1f}s")

    payload = {"aime2026_shard_results": results}
    _save_json(out_path, payload)
    return payload


def run_cpu_smoke_all(work_dir: Path, out_dir: Path) -> None:
    """Miniature end-to-end CPU verification across all blocks + report generation ($0 GPU)."""
    from hl2c_adapter.adapter_pt import SubDAGLoopModel
    from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
    from hl2c_v22.turing_sm75_patch import apply_turing_sm75_patches
    from generate_cal_report import build_master_report

    ckpt = _resolve_adapter_ckpt(work_dir)
    tc = Qwen35TextConfig.tiny_24l()
    ac = HL2CAdapterConfig.tiny_24l(mdag_slots=128)
    model = SubDAGLoopModel(tc, ac).eval()
    apply_turing_sm75_patches(model.backbone)

    class _SmokeTok:
        eos_token_id = 2
        pad_token_id = 0
        def encode(self, txt: str, add_special_tokens: bool = False, return_tensors: Optional[str] = None, truncation: bool = False, max_length: int = 512):
            ids = [((hash(w) % 200) + 10) for w in (txt or "x").split()][: (max_length if truncation else 100000)]
            if not ids:
                ids = [10, 11]
            return torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids
        def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
            return " ".join(str(int(x)) for x in ids)

    tok = _SmokeTok()
    startup = verify_turing_startup(model, tok)
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_json(out_dir / "startup_gpu0.json", startup)

    b1 = run_block1_systems(model, out_dir / "block1_systems.json", scaling_lengths=(128, 256), batch_sizes=(1, 2), multibatch_ctx_len=192)
    b2 = run_block2_wikitext2(model, tok, work_dir / "hl2c-adapter-v2.0.4" / "data" / "val_wikitext2_test.jsonl", out_dir / "block2_wt2.json", max_tokens_full=640)
    b3 = run_block3_reasoning(model, tok, work_dir / "hl2c-adapter-v2.0.4" / "data", out_dir / "block3_reasoning.json", n_gsm=3, n_math=3, batch_size=2, max_new_tokens=16)
    b4 = run_block4_causal_musique(model, tok, work_dir, out_dir / "block4_causal_musique.json", n_samples=2, t_keep=192, smoke_tiny_ext3k=True)
    b5 = run_block5_ruler(model, tok, work_dir / "hl2c-adapter-v2.0.4" / "data" / "eval_musique_dev.json", out_dir / "block5_ruler.json", lengths=(256, 384), n_per_task_len=1, subdag_qa_lengths=(384,))
    assert b1 and b2 and b3 and b4 and b5
    build_master_report(out_dir)
    print(f"WORKER_T4_CAL_CPU_SMOKE_OK: ckpt={ckpt.name}, report={out_dir / 'hl2c_v22_t4_cal_report.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["gpu0", "gpu1", "aime_shard", "all"], default="all")
    ap.add_argument("--work-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=Path("./cal_results"))
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--n-gsm", type=int, default=100)
    ap.add_argument("--n-math", type=int, default=100)
    ap.add_argument("--n-musique", type=int, default=200)
    ap.add_argument("--ruler-n", type=int, default=25)
    ap.add_argument("--ruler-lengths", type=str, default="4096,8192,16384,32768")
    ap.add_argument("--wt2-max-tokens", type=int, default=None)
    ap.add_argument("--batch-size-reasoning", type=int, default=8)
    ap.add_argument("--verify-fp16", action="store_true")
    ap.add_argument("--blocks", type=str, default="all", help="Comma-separated block numbers e.g. 1,2,3,4,5 or all")
    ap.add_argument("--aime-max-tokens", type=int, default=16384)
    ap.add_argument("--aime-batch-size", type=int, default=5)
    ap.add_argument("--max-hours", type=float, default=10.5)
    ap.add_argument("--cpu-smoke", action="store_true")
    args = ap.parse_args()

    _setup_paths(args.work_dir)
    if args.cpu_smoke:
        run_cpu_smoke_all(args.work_dir, args.out_dir)
        return

    from scripts.evaluate_full_suite import load_model_and_tokenizer

    t_start = time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_dir = _resolve_model_dir(args.work_dir, args.model_id, args.model_dir)
    ckpt = _resolve_adapter_ckpt(args.work_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.verify_fp16 and dev.type == "cuda":
        verify_fp16_turing_stability(model_dir, ckpt, dev, args.out_dir / "block0_fp16_turing_gate.json")

    model, tokenizer, _ = load_model_and_tokenizer(model_dir, adapter_ckpt=ckpt, device=dev)
    startup = verify_turing_startup(model, tokenizer)

    data_dir = args.work_dir / "hl2c-adapter-v2.0.4" / "data"
    want_blocks = None if args.blocks == "all" else {b.strip() for b in args.blocks.split(",") if b.strip()}
    ruler_lens = tuple(int(x.strip()) for x in args.ruler_lengths.split(",") if x.strip())

    def _want(bnum: str) -> bool:
        return want_blocks is None or bnum in want_blocks

    if args.role in ("gpu0", "all"):
        _save_json(args.out_dir / "startup_gpu0.json", startup)
        if _want("1"):
            run_block1_systems(model, args.out_dir / "block1_systems.json")
        if _want("2"):
            run_block2_wikitext2(model, tokenizer, data_dir / "val_wikitext2_test.jsonl", args.out_dir / "block2_wt2.json", max_tokens_full=args.wt2_max_tokens)
        if _want("3"):
            run_block3_reasoning(model, tokenizer, data_dir, args.out_dir / "block3_reasoning.json", n_gsm=args.n_gsm, n_math=args.n_math, batch_size=args.batch_size_reasoning)

    if args.role in ("gpu1", "all"):
        _save_json(args.out_dir / "startup_gpu1.json", startup)
        if _want("4"):
            run_block4_causal_musique(model, tokenizer, args.work_dir, args.out_dir / "block4_causal_musique.json", n_samples=args.n_musique, t_keep=1024)
        if _want("5"):
            sub_lens = tuple(L for L in ruler_lens if L >= 16384) or (ruler_lens[-1],)
            run_block5_ruler(model, tokenizer, data_dir / "eval_musique_dev.json", args.out_dir / "block5_ruler.json", lengths=ruler_lens, n_per_task_len=args.ruler_n, subdag_qa_lengths=sub_lens)

    if args.role == "aime_shard":
        run_block6_aime2026_shard(
            model, tokenizer, args.work_dir, args.out_dir / f"block6_aime2026_shard{args.shard_idx}.json",
            shard_idx=args.shard_idx, num_shards=args.num_shards, batch_size=args.aime_batch_size,
            max_new_tokens=args.aime_max_tokens, max_hours=args.max_hours, start_wall_time=t_start,
        )


if __name__ == "__main__":
    main()
