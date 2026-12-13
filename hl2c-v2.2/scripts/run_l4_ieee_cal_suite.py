"""Real-Hardware NVIDIA L4 IEEE CAL Verification & Qualia Evidence Recorder for H-L2C v2.2.

Runs all gap-closing IEEE CAL benchmarks directly on real Qwen/Qwen3.5-2B + frozen adapter_v204_fp16.pt:
  - Block 0B: Explicit torch.float16 Turing sm_75 stability & clamp gate
  - Block 1 : FastContiguousKIVICache B=1 4K Roofline, PCIe DMA, 2K-32K scaling, Multi-Batch 16K B=1..64 (OOM cliff),
              and Microarchitectural Layer-Type Breakdown (18 DeltaNet vs 6 Full-Attn vs KIVI Dequant vs 24 MLP)
  - Block 2 : WikiText-2 12K continuous PPL parity across BF16/FP32DN, KIVI-INT8/BF16DN, KIVI-INT8/FP16DN, KIVI-INT4
  - Block 3 : Reasoning Regression Gate (GSM8K n=100 + MATH-500 n=100, exact batched B=16) + McNemar p-values
  - Block 4 : True Single-Variable Causal Hybrid 3:1 Ablation on MuSiQue Dev (n=100, Arm A Stale / Arm A0 Zero / Arm B Remat)
  - Block 5 : RULER-Core Long-Context Sweep (4K, 8K, 16K, 32K across NIAH_MK, VT, CWE, QA_MultiDoc + Sub-DAG 1K)

Records every completed block directly into Qualia runtime tables and builds hl2c_v22_t4_cal_report.md.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import torch

WS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS_ROOT / "hl2c-v2.2"))
sys.path.insert(0, str(WS_ROOT / "hl2c-v2.2" / "kaggle"))
sys.path.insert(0, str(WS_ROOT / "hl2c-adapter-v2.0.4"))

import qualia
from generate_cal_report import build_master_report
from scripts.evaluate_full_suite import load_model_and_tokenizer
from worker_t4_cal import (
    _resolve_adapter_ckpt,
    _resolve_model_dir,
    _save_json,
    run_block1_systems,
    run_block2_wikitext2,
    run_block3_reasoning,
    run_block4_causal_musique,
    run_block5_ruler,
    verify_fp16_turing_stability,
    verify_turing_startup,
)


async def _write_table(name: str, title: str, rows: List[Dict[str, Any]], row_ids: List[str]) -> str:
    if not rows:
        return ""
    tbl = qualia.table(name, title=title, replace_own=True)
    receipt = await tbl.write(rows, row_ids=row_ids)
    await tbl.flush()
    cid = str(receipt.get("claim_id") or receipt.get("table_id") or "")
    print(f"[QualiaTable] {name} -> {cid} ({len(rows)} rows)")
    return cid


async def _record_blocks(out_dir: Path, receipts_path: Path, blocks: set[str]) -> Dict[str, str]:
    receipts: Dict[str, str] = {}
    if receipts_path.exists():
        receipts = json.loads(receipts_path.read_text(encoding="utf-8"))

    # Block 0B: FP16 Turing stability gate
    p0 = out_dir / "block0_fp16_turing_gate.json"
    if "0" in blocks and p0.exists():
        d0 = json.loads(p0.read_text(encoding="utf-8"))
        rows0 = [
            {
                "mode": str(r["mode"]),
                "finite": bool(r["finite"]),
                "max_abs_logit": float(r["max_abs_logit"]),
                "fp16_clamp_events": int(r["fp16_clamp_events"]),
                "nonfinite_events": int(r["nonfinite_events"]),
                "evicted_tokens": int(r["evicted_tokens"]),
            }
            for r in d0.get("checks", [])
        ]
        receipts["fp16_turing_gate"] = await _write_table(
            "hl2c-v22-l4-fp16-turing-gate",
            "FP16 Turing stability gate on Qwen3.5-2B",
            rows0,
            [r["mode"] for r in rows0],
        )

    # Block 1: Systems, Roofline, Multi-Batch OOM, Microarch
    p1 = out_dir / "block1_systems.json"
    if "1" in blocks and p1.exists():
        d1 = json.loads(p1.read_text(encoding="utf-8"))
        b1_rows = [
            {
                "variant": str(r["variant"]),
                "context_len": int(r["context_len"]),
                "kv_mib": float(r["kv_mib"]),
                "deltanet_mib": float(r["deltanet_mib"]),
                "total_state_mib": float(r["total_state_mib"]),
                "peak_vram_mib": float(r["peak_vram_mib"]),
                "prefill_ms": float(r["prefill_ms"]),
                "tpot_ms": float(r["tpot_ms"]),
                "decode_tok_s": float(r["decode_tok_s"]),
                "achieved_hbm_gb_s": float(r["achieved_hbm_gb_s"]),
                "hbm_util_pct": float(r["hbm_util_pct"]),
            }
            for r in d1.get("fast_kivi_b1_4k_roofline", [])
        ]
        receipts["b1_roofline"] = await _write_table(
            "hl2c-v22-l4-b1-roofline",
            "Single-batch 4K FastContiguous KIVI latency and HBM roofline",
            b1_rows,
            [r["variant"] for r in b1_rows],
        )

        dma_rows = [
            {
                "payload": str(k),
                "payload_mib": float(v["payload_mib"]),
                "h2d_ms": float(v["h2d_ms"]),
                "pcie_gb_s": float(v["pcie_gb_s"]),
            }
            for k, v in d1.get("pcie_h2d_dma", {}).items()
        ]
        if dma_rows:
            receipts["pcie_dma"] = await _write_table(
                "hl2c-v22-l4-pcie-dma",
                "Pinned-memory PCIe H2D DMA latency",
                dma_rows,
                [r["payload"] for r in dma_rows],
            )

        mb_rows = [
            {
                "variant": str(r["variant"]),
                "batch_size": int(r["batch_size"]),
                "context_len": int(r["context_len"]),
                "oom": bool(r["oom"]),
                "kv_gpu_mib": float(r["kv_gpu_mib"]),
                "total_state_mib": float(r["total_state_mib"]),
                "peak_vram_mib": float(r["peak_vram_mib"]),
                "step_ms": float(r["step_ms"]),
                "agg_decode_tok_s": float(r["agg_decode_tok_s"]),
            }
            for r in d1.get("multibatch_16k", [])
        ]
        receipts["multibatch_16k"] = await _write_table(
            "hl2c-v22-l4-multibatch-16k-oom",
            "Multi-batch 16K throughput and VRAM scaling up to B=64",
            mb_rows,
            [f"{r['variant']}_B{r['batch_size']}" for r in mb_rows],
        )

        ma_rows = [
            {
                "config": str(r["config"]),
                "batch_size": int(r["batch_size"]),
                "context_len": int(r["context_len"]),
                "num_loops": int(r["num_loops"]),
                "kv_bits": int(r["kv_bits"]),
                "oom": bool(r.get("oom", False)),
                "total_step_ms": float(r.get("total_step_ms", -1.0)),
                "deltanet_18l_ms": float(r.get("deltanet_18l_ms", -1.0)),
                "full_attn_6l_ms": float(r.get("full_attn_6l_ms", -1.0)),
                "kivi_dequant_ms": float(r.get("kivi_dequant_ms", -1.0)),
                "mlp_24l_ms": float(r.get("mlp_24l_ms", -1.0)),
                "deltanet_pct": float(r.get("deltanet_pct", 0.0)),
                "full_attn_pct": float(r.get("full_attn_pct", 0.0)),
                "kivi_dequant_pct": float(r.get("kivi_dequant_pct", 0.0)),
                "mlp_pct": float(r.get("mlp_pct", 0.0)),
            }
            for r in d1.get("microarch_layer_breakdown", [])
        ]
        if ma_rows:
            receipts["microarch"] = await _write_table(
                "hl2c-v22-l4-microarch-breakdown",
                "Microarchitectural decode latency breakdown by layer type",
                ma_rows,
                [r["config"] for r in ma_rows],
            )

    # Block 2: WikiText-2 parity
    p2 = out_dir / "block2_wt2.json"
    if "2" in blocks and p2.exists():
        d2 = json.loads(p2.read_text(encoding="utf-8"))
        wt_rows = [
            {
                "variant": str(r["variant"]),
                "tokens_evaluated": int(r["tokens_evaluated"]),
                "kv_bits": int(r["kv_bits"]),
                "deltanet_state_dtype": str(r["deltanet_state_dtype"]),
                "ppl": float(r["ppl"]),
                "post_evict_ppl": float(r["post_evict_ppl"]),
                "kv_gpu_mib": float(r["kv_gpu_mib"]),
                "total_state_mib": float(r["total_state_mib"]),
                "fp16_clamp_events": int(r["fp16_clamp_events"]),
            }
            for r in d2.get("wikitext2_results", [])
        ]
        receipts["wt2_parity"] = await _write_table(
            "hl2c-v22-l4-wt2-parity",
            "WikiText-2 continuous perplexity under KIVI and half-precision DeltaNet",
            wt_rows,
            [r["variant"] for r in wt_rows],
        )

    # Block 3: Reasoning regression gate
    p3 = out_dir / "block3_reasoning.json"
    if "3" in blocks and p3.exists():
        d3 = json.loads(p3.read_text(encoding="utf-8"))
        mcn_map = {m["cmp"]: m for m in d3.get("mcnemar_tests", [])}
        r3_rows = []
        for r in d3.get("reasoning_regression", []):
            vk = str(r["variant"])
            vs_stk = mcn_map.get(f"{vk}_vs_Stock", {})
            vs_ref = mcn_map.get(f"{vk}_vs_v22FP16", {})
            r3_rows.append({
                "variant": vk,
                "num_loops": int(r["num_loops"]),
                "kv_bits": int(r["kv_bits"]),
                "deltanet_state_dtype": str(r["deltanet_state_dtype"]),
                "gsm8k_n": int(r["gsm8k_n"]),
                "gsm8k_acc_pct": float(r["gsm8k_acc_pct"]),
                "gsm8k_ci_lo": float(r["gsm8k_ci95_pct"][0]),
                "gsm8k_ci_hi": float(r["gsm8k_ci95_pct"][1]),
                "math500_n": int(r["math500_n"]),
                "math500_acc_pct": float(r["math500_acc_pct"]),
                "math500_ci_lo": float(r["math500_ci95_pct"][0]),
                "math500_ci_hi": float(r["math500_ci95_pct"][1]),
                "mcnemar_p_gsm_vs_stock": float(vs_stk.get("gsm8k", {}).get("p_value", 1.0)),
                "mcnemar_p_math_vs_stock": float(vs_stk.get("math500", {}).get("p_value", 1.0)),
                "mcnemar_p_gsm_vs_v22ref": float(vs_ref.get("gsm8k", {}).get("p_value", 1.0)),
                "mcnemar_p_math_vs_v22ref": float(vs_ref.get("math500", {}).get("p_value", 1.0)),
                "amortized_tpot_ms": float(r["amortized_median_tpot_ms"]),
                "fp16_clamp_events": int(r["fp16_clamp_events"]),
            })
        receipts["reasoning"] = await _write_table(
            "hl2c-v22-l4-reasoning-gate",
            "GSM8K and MATH-500 reasoning regression under KIVI and half-precision DeltaNet",
            r3_rows,
            [r["variant"] for r in r3_rows],
        )

    # Block 4: True single-variable causal Hybrid 3:1 ablation on MuSiQue Dev
    p4 = out_dir / "block4_causal_musique.json"
    if "4" in blocks and p4.exists():
        d4 = json.loads(p4.read_text(encoding="utf-8"))
        r4_rows = [
            {
                "variant": str(r["variant"]),
                "n_samples": int(r["n_samples"]),
                "t_keep": int(r["t_keep"]),
                "em_pct": float(r["em_pct"]),
                "em_ci_lo": float(r["em_ci95_pct"][0]),
                "em_ci_hi": float(r["em_ci95_pct"][1]),
                "f1_pct": float(r["f1_pct"]),
                "f1_ci_lo": float(r["f1_ci95_pct"][0]),
                "f1_ci_hi": float(r["f1_ci95_pct"][1]),
                "any_support_recall_pct": float(r["any_support_recall_pct"]),
                "all_hops_recall_pct": float(r["all_hops_recall_pct"]),
                "avg_routing_ms": float(r["avg_routing_ms"]),
                "avg_active_tokens": float(r["avg_active_tokens"]),
            }
            for r in d4.get("musique_causal_ablation", [])
        ]
        receipts["causal_musique"] = await _write_table(
            "hl2c-v22-l4-causal-musique",
            "Controlled single-variable causal Hybrid 3:1 ablation on MuSiQue Dev",
            r4_rows,
            [r["variant"] for r in r4_rows],
        )
        sig_rows = [
            {
                "comparison": str(k),
                "n": int(v["n"]),
                "a1_b0": int(v["a1_b0"]),
                "a0_b1": int(v["a0_b1"]),
                "p_value": float(v["p_value"]),
            }
            for k, v in d4.get("mcnemar_significance", {}).items()
        ]
        if sig_rows:
            receipts["causal_mcnemar"] = await _write_table(
                "hl2c-v22-l4-causal-mcnemar",
                "Exact McNemar significance tests for Hybrid 3:1 causal ablation",
                sig_rows,
                [r["comparison"] for r in sig_rows],
            )

    # Block 5: RULER-Core 4K-32K
    p5 = out_dir / "block5_ruler.json"
    if "5" in blocks and p5.exists():
        d5 = json.loads(p5.read_text(encoding="utf-8"))
        r5_rows = [
            {
                "variant": str(r["variant"]),
                "context_len": int(r["context_len"]),
                "overall_pct": float(r["overall_pct"]),
                "niah_mk_pct": float(r["NIAH_MK"]),
                "vt_pct": float(r["VT"]),
                "cwe_pct": float(r["CWE"]),
                "qa_multidoc_pct": float(r["QA_MultiDoc"]),
                "n_per_task": int(r["n_per_task"]),
            }
            for r in d5.get("ruler_results", [])
        ]
        for sr in d5.get("ruler_qa_subdag_1k", []):
            r5_rows.append({
                "variant": str(sr["variant"]),
                "context_len": int(sr["context_len"]),
                "overall_pct": float(sr["QA_MultiDoc"]),
                "niah_mk_pct": -1.0,
                "vt_pct": -1.0,
                "cwe_pct": -1.0,
                "qa_multidoc_pct": float(sr["QA_MultiDoc"]),
                "n_per_task": int(sr["n"]),
            })
        receipts["ruler"] = await _write_table(
            "hl2c-v22-l4-ruler-core",
            "RULER-Core long-context sweep from 4K to 32K tokens",
            r5_rows,
            [f"{r['variant']}_L{r['context_len']}" for r in r5_rows],
        )

    _save_json(receipts_path, receipts)
    return receipts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=WS_ROOT / "hl2c-v2.2" / "artifacts" / "l4_cal_results")
    ap.add_argument("--n-gsm", type=int, default=100)
    ap.add_argument("--n-math", type=int, default=100)
    ap.add_argument("--n-musique", type=int, default=100)
    ap.add_argument("--ruler-n", type=int, default=12)
    ap.add_argument("--wt2-max-tokens", type=int, default=12288)
    ap.add_argument("--batch-size-reasoning", type=int, default=16)
    ap.add_argument("--blocks", type=str, default="0,1,2,3,4,5")
    ap.add_argument("--record-only", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    receipts_path = out_dir / "qualia_table_receipts.json"
    want = {b.strip() for b in args.blocks.split(",") if b.strip()}

    if args.record_only:
        asyncio.run(_record_blocks(out_dir, receipts_path, want))
        build_master_report(out_dir)
        return 0

    t0 = time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_dir = _resolve_model_dir(WS_ROOT, "Qwen/Qwen3.5-2B", WS_ROOT / "hl2c-adapter-v2.0.4" / "models" / "Qwen3.5-2B")
    ckpt = _resolve_adapter_ckpt(WS_ROOT)
    data_dir = WS_ROOT / "hl2c-adapter-v2.0.4" / "data"

    print(f"=== L4 IEEE CAL Suite | dev={dev} | model={model_dir} | ckpt={ckpt.name} ===")

    if "0" in want and dev.type == "cuda":
        verify_fp16_turing_stability(model_dir, ckpt, dev, out_dir / "block0_fp16_turing_gate.json")
        asyncio.run(_record_blocks(out_dir, receipts_path, {"0"}))

    model, tokenizer, _ = load_model_and_tokenizer(model_dir, adapter_ckpt=ckpt, device=dev)
    startup = verify_turing_startup(model, tokenizer)
    _save_json(out_dir / "startup_gpu0.json", startup)

    if "1" in want:
        t1 = time.perf_counter()
        run_block1_systems(model, out_dir / "block1_systems.json")
        print(f"=== Block 1 finished in {(time.perf_counter()-t1)/60:.2f} min ===")
        asyncio.run(_record_blocks(out_dir, receipts_path, {"1"}))

    if "2" in want:
        t2 = time.perf_counter()
        run_block2_wikitext2(
            model, tokenizer, data_dir / "val_wikitext2_test.jsonl",
            out_dir / "block2_wt2.json", max_tokens_full=args.wt2_max_tokens,
        )
        print(f"=== Block 2 finished in {(time.perf_counter()-t2)/60:.2f} min ===")
        asyncio.run(_record_blocks(out_dir, receipts_path, {"2"}))

    if "3" in want:
        t3 = time.perf_counter()
        run_block3_reasoning(
            model, tokenizer, data_dir, out_dir / "block3_reasoning.json",
            n_gsm=args.n_gsm, n_math=args.n_math, batch_size=args.batch_size_reasoning,
        )
        print(f"=== Block 3 finished in {(time.perf_counter()-t3)/60:.2f} min ===")
        asyncio.run(_record_blocks(out_dir, receipts_path, {"3"}))

    if "4" in want:
        t4 = time.perf_counter()
        run_block4_causal_musique(
            model, tokenizer, WS_ROOT, out_dir / "block4_causal_musique.json",
            n_samples=args.n_musique, t_keep=1024,
        )
        print(f"=== Block 4 finished in {(time.perf_counter()-t4)/60:.2f} min ===")
        asyncio.run(_record_blocks(out_dir, receipts_path, {"4"}))

    if "5" in want:
        t5 = time.perf_counter()
        run_block5_ruler(
            model, tokenizer, data_dir / "eval_musique_dev.json", out_dir / "block5_ruler.json",
            lengths=(4096, 8192, 16384, 32768), n_per_task_len=args.ruler_n, subdag_qa_lengths=(16384, 32768),
        )
        print(f"=== Block 5 finished in {(time.perf_counter()-t5)/60:.2f} min ===")
        asyncio.run(_record_blocks(out_dir, receipts_path, {"5"}))

    build_master_report(out_dir)
    print(f"=== ALL REQUESTED L4 IEEE CAL BLOCKS COMPLETE in {(time.perf_counter()-t0)/60:.2f} min ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
