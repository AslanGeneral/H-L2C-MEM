"""GPU 0 Benchmark (L4 cuda:0): H-L2C v2.2 KV-Cache Savings, Fair SDPA Scaling,
KIVI INT8/INT4 WT2 Perplexity, and Multi-Batch (B=1..16) Concurrency Throughput.

Writes raw JSON to hl2c-v2.2/artifacts/v22_gpu0_kv_results.json and records rows to
shared Qualia canonical table `hl2c-v22-kv-subdag-benchmark`.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import qualia
import torch
import torch.nn.functional as F
from tqdm import tqdm

WS_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = WS_ROOT / "hl2c-adapter-v2.0.4"
sys.path.insert(0, str(WS_ROOT / "hl2c-v2.2"))
sys.path.insert(0, str(REPO_ROOT))

from hl2c_adapter.backbone_pt import HybridKVCache
from hl2c_v22.kv_cache_v22 import KIVIHybridKVCache, apply_fair_sdpa_and_prerope_patch
from scripts.evaluate_full_suite import load_model_and_tokenizer


@torch.no_grad()
def eval_wt2_kv_variant(
    model: Any,
    tokenizer: Any,
    wt2_path: Path,
    variant: str,
    num_loops: int,
    t_keep: int,
    kv_bits: int,
    page_size: int,
    enable_prerope: bool = False,
    max_tokens: int = 12288,
) -> Dict[str, Any]:
    dev = next(model.parameters()).device
    raw_texts = [json.loads(l)["text"] for l in wt2_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    joined = "\n\n".join(raw_texts)
    all_ids = tokenizer.encode(joined, add_special_tokens=False)[: max_tokens + 1]
    ids = torch.tensor([all_ids], dtype=torch.long, device=dev)

    if page_size >= 512 and kv_bits == 16 and not enable_prerope:
        cache = HybridKVCache(model.text_cfg, n_sink=model.adapter_cfg.n_sink, t_keep=t_keep)
    else:
        cache = KIVIHybridKVCache(
            model.text_cfg,
            n_sink=model.adapter_cfg.n_sink,
            t_keep=t_keep,
            page_size=page_size,
            kv_bits=kv_bits,
            residual_len=128,
            enable_prerope_offload=enable_prerope,
        )

    w_chunk = 512
    nll_sum = 0.0
    tok_cnt = 0
    post_nll = 0.0
    post_cnt = 0

    for start in range(0, ids.shape[1] - 1, w_chunk):
        end = min(start + w_chunk, ids.shape[1] - 1)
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

    st = cache.clone_state_summary()
    mean_nll = nll_sum / max(1, tok_cnt)
    ppl = math.exp(min(mean_nll, 20.0))
    post_ppl = math.exp(min(post_nll / max(1, post_cnt), 20.0)) if post_cnt > 0 else ppl
    kv_mib = st["full_attn_kv_bytes"] / (1024.0 * 1024.0)
    tot_mib = st["total_bytes"] / (1024.0 * 1024.0)
    return {
        "exp": "WT2_Evict1K_KV",
        "variant": variant,
        "t_keep": t_keep,
        "kv_bits": kv_bits,
        "page_size": page_size,
        "ppl": round(ppl, 4),
        "post_evict_ppl": round(post_ppl, 4),
        "kv_gpu_mib": round(kv_mib, 3),
        "total_state_mib": round(tot_mib, 3),
        "evicted_tokens": int(cache.total_evicted_tokens),
    }


@torch.no_grad()
def eval_fair_scaling(model: Any) -> List[Dict[str, Any]]:
    dev = next(model.parameters()).device
    # Warmup Triton/CUDA kernels once BEFORE timing 2K (eliminates cold-JIT distortion!)
    w_cache = HybridKVCache(model.text_cfg, n_sink=16, t_keep=2048)
    _ = model(torch.randint(10, 50000, (1, 512), device=dev), cache=w_cache, num_loops=2, compute_logits=True)
    _ = model(torch.randint(10, 50000, (1, 1), device=dev), cache=w_cache, num_loops=2, compute_logits=True)
    torch.cuda.synchronize()
    del w_cache
    torch.cuda.empty_cache()

    configs = [
        ("Stock_FullKV_FairSDPA", 1, 131072, 16, 512),
        ("HL2C_v22_O1_BF16_4K", 2, 4096, 16, 64),
        ("HL2C_v22_O1_KIVI_INT8_4K", 2, 4096, 8, 64),
        ("HL2C_v22_O1_KIVI_INT4_4K", 2, 4096, 4, 64),
    ]
    rows: List[Dict[str, Any]] = []
    for name, num_loops, t_keep, kv_bits, page_size in configs:
        for ctx_len in (2048, 4096, 8192, 16384, 32768):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            if kv_bits == 16 and t_keep > 65536:
                cache = HybridKVCache(model.text_cfg, n_sink=16, t_keep=t_keep)
            else:
                cache = KIVIHybridKVCache(model.text_cfg, n_sink=16, t_keep=t_keep, page_size=page_size, kv_bits=kv_bits, residual_len=128)
            ids = torch.randint(10, 50000, (1, ctx_len), device=dev)
            t0 = time.perf_counter()
            for s in range(0, ctx_len, 512):
                e = min(s + 512, ctx_len)
                _ = model(ids[:, s:e], cache=cache, num_loops=num_loops, compute_logits=False)
                cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)
            torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - t0) * 1000.0

            # Warmup 2 decode steps + time 20 decode steps
            for wi in range(2):
                _ = model(torch.tensor([[50 + wi]], device=dev), cache=cache, num_loops=num_loops, compute_logits=True)
                cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)
            torch.cuda.synchronize()
            td0 = time.perf_counter()
            for di in range(20):
                _ = model(torch.tensor([[100 + di]], device=dev), cache=cache, num_loops=num_loops, compute_logits=True)
                cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)
            torch.cuda.synchronize()
            tpot_ms = (time.perf_counter() - td0) * 1000.0 / 20.0
            st = cache.clone_state_summary()
            peak_mib = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)
            row = {
                "exp": "Fair_Scaling_L4",
                "variant": name,
                "context_len": ctx_len,
                "kv_gpu_mib": round(st["full_attn_kv_bytes"] / (1024.0 * 1024.0), 3),
                "total_state_mib": round(st["total_bytes"] / (1024.0 * 1024.0), 3),
                "peak_vram_mib": round(peak_mib, 1),
                "prefill_ms": round(prefill_ms, 2),
                "tpot_ms": round(tpot_ms, 3),
                "decode_tok_s": round(1000.0 / max(tpot_ms, 1e-6), 2),
            }
            rows.append(row)
            print(f"[Scale] {name:26s} T={ctx_len:5d} | KV={row['kv_gpu_mib']:6.2f} MiB | Tot={row['total_state_mib']:6.2f} MiB | Pre={prefill_ms:7.1f} ms | TPOT={tpot_ms:5.2f} ms")
    return rows


@torch.no_grad()
def eval_multibatch_concurrency(model: Any, ctx_len: int = 16384) -> List[Dict[str, Any]]:
    """Measure aggregate decode throughput (tok/s) and Peak VRAM across batch sizes B=1,4,8,16,32 at 16K on L4 24GB."""
    dev = next(model.parameters()).device
    rows: List[Dict[str, Any]] = []
    variants = [
        ("Stock_FullKV_R1", 1, 131072, 16, 512),
        ("HL2C_v22_O1_KIVI_INT8_1K_R1", 1, 1024, 8, 64),
        ("HL2C_v22_O1_KIVI_INT8_1K_R2", 2, 1024, 8, 64),
    ]
    for name, num_loops, t_keep, kv_bits, page_size in variants:
        for bsz in (1, 4, 8, 16, 32):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            try:
                if kv_bits == 16 and t_keep > 65536:
                    cache = HybridKVCache(model.text_cfg, n_sink=16, t_keep=t_keep)
                else:
                    cache = KIVIHybridKVCache(model.text_cfg, n_sink=16, t_keep=t_keep, page_size=page_size, kv_bits=kv_bits, residual_len=128)
                ids = torch.randint(10, 50000, (bsz, ctx_len), device=dev)
                for s in range(0, ctx_len, 512):
                    e = min(s + 512, ctx_len)
                    _ = model(ids[:, s:e], cache=cache, num_loops=num_loops, compute_logits=False)
                    cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)
                # Warmup 2 steps + measure 12 batched decode steps
                for wi in range(2):
                    _ = model(torch.full((bsz, 1), 50 + wi, dtype=torch.long, device=dev), cache=cache, num_loops=num_loops, compute_logits=True)
                    cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)
                torch.cuda.synchronize()
                td0 = time.perf_counter()
                for di in range(12):
                    _ = model(torch.full((bsz, 1), 100 + di, dtype=torch.long, device=dev), cache=cache, num_loops=num_loops, compute_logits=True)
                    cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)
                torch.cuda.synchronize()
                step_ms = (time.perf_counter() - td0) * 1000.0 / 12.0
                agg_tok_s = (bsz * 1000.0) / max(step_ms, 1e-6)
                st = cache.clone_state_summary()
                peak_mib = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)
                row = {
                    "exp": "MultiBatch_16K_L4",
                    "variant": name,
                    "batch_size": bsz,
                    "context_len": ctx_len,
                    "oom": False,
                    "kv_gpu_mib": round(st["full_attn_kv_bytes"] / (1024.0 * 1024.0), 2),
                    "total_state_mib": round(st["total_bytes"] / (1024.0 * 1024.0), 2),
                    "peak_vram_mib": round(peak_mib, 1),
                    "step_ms": round(step_ms, 2),
                    "agg_decode_tok_s": round(agg_tok_s, 1),
                }
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                row = {
                    "exp": "MultiBatch_16K_L4",
                    "variant": name,
                    "batch_size": bsz,
                    "context_len": ctx_len,
                    "oom": True,
                    "kv_gpu_mib": -1.0,
                    "total_state_mib": -1.0,
                    "peak_vram_mib": -1.0,
                    "step_ms": -1.0,
                    "agg_decode_tok_s": 0.0,
                }
            rows.append(row)
            print(f"[Batch16K] {name:28s} B={bsz:2d} | OOM={str(row['oom']):5s} | KV={row['kv_gpu_mib']:7.1f} MiB | Peak={row['peak_vram_mib']:7.1f} MiB | Agg={row['agg_decode_tok_s']:6.1f} tok/s")
            if row["oom"]:
                break
    return rows


async def main() -> None:
    out_dir = WS_ROOT / "hl2c-v2.2" / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    model, tokenizer, _ = load_model_and_tokenizer(
        REPO_ROOT / "models" / "Qwen3.5-2B",
        adapter_ckpt=REPO_ROOT / "checkpoints" / "stage_b_v3" / "adapter_stage_b_final.pt",
        device=device,
    )
    apply_fair_sdpa_and_prerope_patch(model.backbone)

    wt2_path = REPO_ROOT / "data" / "val_wikitext2_test.jsonl"
    wt2_rows = [
        eval_wt2_kv_variant(model, tokenizer, wt2_path, "Stock_Evict1K_BF16_w512", num_loops=1, t_keep=1024, kv_bits=16, page_size=512),
        eval_wt2_kv_variant(model, tokenizer, wt2_path, "HL2C_v21_BF16_w512", num_loops=2, t_keep=1024, kv_bits=16, page_size=512),
        eval_wt2_kv_variant(model, tokenizer, wt2_path, "HL2C_v22_Smooth64_BF16", num_loops=2, t_keep=1024, kv_bits=16, page_size=64),
        eval_wt2_kv_variant(model, tokenizer, wt2_path, "HL2C_v22_Smooth64_KIVI_INT8", num_loops=2, t_keep=1024, kv_bits=8, page_size=64),
        eval_wt2_kv_variant(model, tokenizer, wt2_path, "HL2C_v22_Smooth64_KIVI_INT4", num_loops=2, t_keep=1024, kv_bits=4, page_size=64),
    ]
    for r in wt2_rows:
        print(f"[WT2] {r['variant']:30s} | PPL={r['ppl']:.4f} | PostEvict={r['post_evict_ppl']:.4f} | KV={r['kv_gpu_mib']:.2f} MiB | Tot={r['total_state_mib']:.2f} MiB")

    scale_rows = eval_fair_scaling(model)
    batch_rows = eval_multibatch_concurrency(model, ctx_len=16384)

    payload = {"wt2_kv_ablation": wt2_rows, "fair_scaling_l4": scale_rows, "multibatch_16k_l4": batch_rows}
    (out_dir / "v22_gpu0_kv_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write standardized records to shared Qualia table
    flat_rows = []
    for r in wt2_rows:
        flat_rows.append({"suite": "WT2_Evict1K", "variant": r["variant"], "context_or_n": 12288, "batch_size": 1, "primary_metric": "ppl", "primary_val": r["ppl"], "secondary_metric": "kv_gpu_mib", "secondary_val": r["kv_gpu_mib"], "latency_ms": 0.0, "detail": f"post_evict_ppl={r['post_evict_ppl']}, tot_mib={r['total_state_mib']}"})
    for r in scale_rows:
        if r["context_len"] in (4096, 16384, 32768):
            flat_rows.append({"suite": f"Scale_{r['context_len']}", "variant": r["variant"], "context_or_n": r["context_len"], "batch_size": 1, "primary_metric": "kv_gpu_mib", "primary_val": r["kv_gpu_mib"], "secondary_metric": "prefill_ms", "secondary_val": r["prefill_ms"], "latency_ms": r["tpot_ms"], "detail": f"tot_mib={r['total_state_mib']}, peak_vram={r['peak_vram_mib']}, tok_s={r['decode_tok_s']}"})
    for r in batch_rows:
        flat_rows.append({"suite": "MultiBatch_16K", "variant": r["variant"], "context_or_n": r["context_len"], "batch_size": r["batch_size"], "primary_metric": "agg_decode_tok_s", "primary_val": r["agg_decode_tok_s"], "secondary_metric": "peak_vram_mib", "secondary_val": r["peak_vram_mib"], "latency_ms": r["step_ms"], "detail": f"oom={r['oom']}, kv_gpu_mib={r['kv_gpu_mib']}"})

    tbl = qualia.table("hl2c-v22-kv-subdag-benchmark", title="H-L2C v2.2 KV-cache and Sub-DAG L4 benchmark")
    row_ids = [f"gpu0:{x['suite']}:{x['variant']}:B{x['batch_size']}" for x in flat_rows]
    rec = await tbl.write(flat_rows, row_ids=row_ids)
    print("GPU0_QUALIA_RECEIPT:", json.dumps(rec))


if __name__ == "__main__":
    asyncio.run(main())
