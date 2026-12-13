"""Compile IEEE CAL Verification JSON Blocks into Hardware-Truthful Report & LaTeX Tables."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _read_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2))


def _merge_aime_shards(out_dir: Path) -> Optional[List[Dict[str, Any]]]:
    shard_files = sorted(out_dir.glob("block6_aime2026_shard*.json"))
    if not shard_files:
        return None
    by_var: Dict[str, Dict[str, Any]] = {}
    for sf in shard_files:
        data = json.loads(sf.read_text(encoding="utf-8"))
        for row in data.get("aime2026_shard_results", []):
            v = row["variant"]
            slot = by_var.setdefault(v, {"variant": v, "n_problems": 0, "correct": 0, "truncated_count": 0, "gen_toks_sum": 0.0, "wall_s_max": 0.0, "details": []})
            slot["n_problems"] += int(row["n_problems"])
            slot["correct"] += int(row["correct"])
            slot["truncated_count"] += int(row["truncated_count"])
            slot["gen_toks_sum"] += float(row["avg_gen_tokens"]) * int(row["n_problems"])
            slot["wall_s_max"] = max(slot["wall_s_max"], float(row["wall_s"]))
            slot["details"].extend(row.get("details", []))
    merged = []
    for v, s in by_var.items():
        n = max(1, s["n_problems"])
        merged.append({
            "variant": v,
            "n_problems": s["n_problems"],
            "correct": s["correct"],
            "acc_pct": round(100.0 * s["correct"] / n, 2),
            "ci95_pct": list(_wilson_ci_95(s["correct"], s["n_problems"])),
            "avg_gen_tokens": round(s["gen_toks_sum"] / n, 1),
            "truncated_count": s["truncated_count"],
            "wall_s": round(s["wall_s_max"], 1),
        })
    return merged


def _hardware_slug(hw: Dict[str, Any]) -> Tuple[str, str, str, bool]:
    gpu_name = str(hw.get("gpu_name") or "Unknown GPU")
    cc = hw.get("compute_capability") or []
    cc_str = f"sm_{cc[0]}{cc[1]}" if len(cc) >= 2 else "sm_unknown"
    is_sm75 = bool((hw.get("sdpa") or {}).get("is_sm75", False))
    low = gpu_name.lower()
    if is_sm75 or "t4" in low:
        slug = "t4"
    elif "l4" in low:
        slug = "l4"
    elif "h100" in low:
        slug = "h100"
    elif "a100" in low:
        slug = "a100"
    else:
        slug = "gpu"
    return gpu_name, cc_str, slug, is_sm75


def build_master_report(out_dir: Path) -> Tuple[Path, Path]:
    out_dir = Path(out_dir)
    master: Dict[str, Any] = {
        "hardware": {
            "gpu0": _read_if_exists(out_dir / "startup_gpu0.json"),
            "gpu1": _read_if_exists(out_dir / "startup_gpu1.json"),
            "fp16_numerical_check": _read_if_exists(out_dir / "block0_fp16_turing_gate.json"),
        },
        "block1_systems": _read_if_exists(out_dir / "block1_systems.json"),
        "block2_wikitext2": _read_if_exists(out_dir / "block2_wt2.json"),
        "block3_reasoning": _read_if_exists(out_dir / "block3_reasoning.json"),
        "block4_causal_musique": _read_if_exists(out_dir / "block4_causal_musique.json"),
        "block5_ruler": _read_if_exists(out_dir / "block5_ruler.json"),
        "block6_aime2026": _merge_aime_shards(out_dir),
    }

    hw0 = master["hardware"].get("gpu0") or master["hardware"].get("gpu1") or {}
    has_two_gpus = bool(master["hardware"].get("gpu0") and master["hardware"].get("gpu1"))
    gpu_name, cc_str, hw_slug, is_sm75 = _hardware_slug(hw0)
    gpu_label = f"{gpu_name} x2" if has_two_gpus else gpu_name
    arch_label = "Turing sm_75" if is_sm75 else f"{cc_str}, is_sm75=False"

    master_json_path = out_dir / f"hl2c_v22_{hw_slug}_cal_master_results.json"
    master_json_path.write_text(json.dumps(master, indent=2), encoding="utf-8")

    lines: List[str] = []
    lines.append(f"# H-L2C v2.2 (H-L2C-Mem) — {gpu_label} ({arch_label}) IEEE CAL Verification Report")
    lines.append("")
    lines.append("> **Comparison Scope**: Strictly **H-L2C v2.2** vs **Stock Qwen/Qwen3.5-2B Full-KV** and direct O(1)/retrieval competitors (`StreamingLLM Evict-1K`, `KIVI-Only INT8`, `True KV-Swap-Only Stale/Zero DeltaNet`, `BM25-Only`). Legacy v2.0.4 and v2.1 runs are excluded.")
    lines.append("")

    # Hardware Info
    if hw0:
        lines.append("## 0. Execution Hardware & Precision Environment")
        lines.append(f"- **GPU**: `{gpu_label}` (Compute `{hw0.get('compute_capability', [])}` / `{cc_str}`, `is_sm75={is_sm75}`, VRAM `{hw0.get('total_vram_mib', 0)} MiB`)")
        lines.append(f"- **Primary Suite Dtype / Torch**: `{hw0.get('dtype')}` / PyTorch `{hw0.get('torch_version')}`")
        lines.append(f"- **SDPA Backend**: `{hw0.get('sdpa', {}).get('active_sdpa_backend', 'N/A')}`")
        lines.append(f"- **Startup Finite Check**: `{hw0.get('startup_finite_check', 'N/A')}`")
        if not is_sm75:
            lines.append(
                f"- **Hardware Scope Note**: Executed on `{gpu_label}` (`{cc_str}`, `is_sm75=False`). "
                "These measurements characterize H-L2C v2.2 on this GPU and do **not** constitute live Kaggle Turing T4 x2 (`sm_75`) hardware validation."
            )
        lines.append("")

    fp16_gate = master["hardware"].get("fp16_numerical_check")
    if fp16_gate:
        fp16_is_sm75 = bool((fp16_gate.get("sdpa") or {}).get("is_sm75", False))
        fp16_scope = "Live Turing `sm_75` FP16 Gate" if fp16_is_sm75 else f"Explicit `torch.float16` Numerical-Path Check on `{gpu_label}` (`{cc_str}`, `is_sm75=False`)"
        lines.append(f"### 0.1 {fp16_scope}")
        if not fp16_is_sm75:
            lines.append(
                f"> Verified under explicit `dtype={fp16_gate.get('dtype')}` on `{gpu_label}` (`{cc_str}`, `is_sm75=False`, "
                f"`SDPA={fp16_gate.get('sdpa', {}).get('active_sdpa_backend', 'N/A')}`). This validates the FP16 arithmetic path without NaN/Inf or clamping, "
                "but does not replace live execution on physical Turing `sm_75` T4 hardware."
            )
        lines.append("| Mode | Finite | Max |Logit| | FP16 Clamps | NonFinite | Evicted Tokens |")
        lines.append("| --- | :---: | ---: | ---: | ---: | ---: |")
        for c in fp16_gate.get("checks", []):
            lines.append(
                f"| `{c['mode']}` | {c['finite']} | {c['max_abs_logit']} | "
                f"{c['fp16_clamp_events']} | {c['nonfinite_events']} | {c['evicted_tokens']} |"
            )
        lines.append("")

    # Block 1
    b1 = master.get("block1_systems")
    if b1:
        lines.append("## 1. Systems & Hardware Roofline (`FastContiguousKIVICache`, PCIe DMA, Scaling, Multi-Batch 16K)")
        lines.append("### 1.1 Single-Batch `B=1, 4K` Latency & HBM Bandwidth Roofline")
        lines.append("| Variant | KV (MiB) | DeltaNet (MiB) | Prefill (ms) | TPOT (ms) | Decode (tok/s) | HBM BW (GB/s) | Peak Util (%) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in b1.get("fast_kivi_b1_4k_roofline", []):
            lines.append(f"| `{r['variant']}` | {r['kv_mib']} | {r['deltanet_mib']} | {r['prefill_ms']} | {r['tpot_ms']} | {r['decode_tok_s']} | {r['achieved_hbm_gb_s']} | {r['hbm_util_pct']}% |")
        lines.append("")

        dma = b1.get("pcie_h2d_dma", {})
        if dma:
            lines.append("### 1.2 Pinned-Memory PCIe H2D DMA Latency")
            lines.append("| Payload | Size (MiB) | H2D Latency (ms) | Bandwidth (GB/s) |")
            lines.append("| --- | ---: | ---: | ---: |")
            for k, v in dma.items():
                lines.append(f"| `{k}` | {v['payload_mib']} | {v['h2d_ms']} | {v['pcie_gb_s']} |")
            lines.append("")

        mb = b1.get("multibatch_16k", [])
        if mb:
            lines.append("### 1.3 Multi-Batch `16K` Throughput & VRAM Scaling (OOM Boundary)")
            lines.append("| Variant | B | OOM | KV GPU (MiB) | Peak VRAM (MiB) | Step (ms) | Agg Decode (tok/s) |")
            lines.append("| --- | ---: | :---: | ---: | ---: | ---: | ---: |")
            for r in mb:
                lines.append(f"| `{r['variant']}` | {r['batch_size']} | {r['oom']} | {r['kv_gpu_mib']} | {r['peak_vram_mib']} | {r['step_ms']} | {r['agg_decode_tok_s']} |")
            lines.append("")

        ma = b1.get("microarch_layer_breakdown", [])
        if ma:
            lines.append("### 1.4 Microarchitectural Layer-Type Decode Latency Breakdown (18 DeltaNet vs 6 Full-Attn vs 24 MLP)")
            lines.append("| Config | Total (ms) | 18x DeltaNet (ms / %) | 6x Full-Attn (ms / %) | KIVI Dequant (ms / %) | 24x MLP (ms / %) |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            for r in ma:
                if r.get("oom"):
                    lines.append(f"| `{r['config']}` | OOM | - | - | - | - |")
                else:
                    lines.append(
                        f"| `{r['config']}` | {r['total_step_ms']} | {r['deltanet_18l_ms']} ({r['deltanet_pct']}%) | "
                        f"{r['full_attn_6l_ms']} ({r['full_attn_pct']}%) | {r['kivi_dequant_ms']} ({r['kivi_dequant_pct']}%) | "
                        f"{r['mlp_24l_ms']} ({r['mlp_pct']}%) |"
                    )
            lines.append("")

    # Block 2
    b2 = master.get("block2_wikitext2")
    if b2:
        lines.append("## 2. WikiText-2 Full Continuous Perplexity")
        lines.append("| Variant | Tokens | PPL (Full) | Post-Evict PPL | KV (MiB) | State Total (MiB) | FP16 Clamps | 12K Checkpoint PPL |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in b2.get("wikitext2_results", []):
            ck12 = (r.get("checkpoint_12k") or {}).get("ppl", "-")
            lines.append(f"| `{r['variant']}` | {r['tokens_evaluated']} | {r['ppl']} | {r['post_evict_ppl']} | {r['kv_gpu_mib']} | {r['total_state_mib']} | {r['fp16_clamp_events']} | {ck12} |")
        lines.append("")

    # Block 3
    b3 = master.get("block3_reasoning")
    if b3:
        lines.append("## 3. Reasoning Regression Gate (`GSM8K` & `MATH-500`)")
        lines.append("| Variant | KV / DN Dtype | GSM8K (%) [95% CI] | MATH-500 (%) [95% CI] | Amortized TPOT (ms) | FP16 Clamps | NonFinite |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
        for r in b3.get("reasoning_regression", []):
            g_ci = r.get("gsm8k_ci95_pct", [0, 0])
            m_ci = r.get("math500_ci95_pct", [0, 0])
            lines.append(
                f"| `{r['variant']}` | INT{r['kv_bits']} / {r['deltanet_state_dtype']} | "
                f"{r['gsm8k_acc_pct']} [{g_ci[0]}, {g_ci[1]}] | {r['math500_acc_pct']} [{m_ci[0]}, {m_ci[1]}] | "
                f"{r['amortized_median_tpot_ms']} | {r['fp16_clamp_events']} | {r['nonfinite_events']} |"
            )
        lines.append("")
        if b3.get("mcnemar_tests"):
            lines.append("**McNemar Exact Tests (Block 3):**")
            for m in b3["mcnemar_tests"]:
                lines.append(f"- `{m['cmp']}`: GSM8K p={m['gsm8k']['p_value']} (discordant {m['gsm8k']['a1_b0']}/{m['gsm8k']['a0_b1']}), MATH-500 p={m['math500']['p_value']} ({m['math500']['a1_b0']}/{m['math500']['a0_b1']})")
            lines.append("")

    # Block 4
    b4 = master.get("block4_causal_musique")
    if b4:
        lines.append("## 4. Controlled Same-Pages Causal Hybrid 3:1 Ablation (`MuSiQue Dev`)")
        lines.append("| Variant | n | EM (%) [95% CI] | F1 (%) [95% CI] | Any-Supp (%) | All-Hops (%) | Route (ms) | Active Tok |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in b4.get("musique_causal_ablation", []):
            eci = r.get("em_ci95_pct", [0, 0])
            fci = r.get("f1_ci95_pct", [0, 0])
            lines.append(
                f"| `{r['variant']}` | {r['n_samples']} | {r['em_pct']} [{eci[0]}, {eci[1]}] | {r['f1_pct']} [{fci[0]}, {fci[1]}] | "
                f"{r['any_support_recall_pct']} | {r['all_hops_recall_pct']} | {r['avg_routing_ms']} | {r['avg_active_tokens']} |"
            )
        lines.append("")
        if b4.get("mcnemar_significance"):
            lines.append("**McNemar Exact Causal Significance (Block 4):**")
            for k, v in b4["mcnemar_significance"].items():
                lines.append(f"- `{k}`: p = `{v['p_value']}` (A=1/B=0: {v['a1_b0']}, A=0/B=1: {v['a0_b1']})")
            lines.append("")

    # Block 5
    b5 = master.get("block5_ruler")
    if b5:
        lines.append("## 5. RULER-Core Long-Context Sweep (`4K` – `32K`)")
        lines.append("| Variant | Context | Overall (%) | NIAH_MK (%) | VT (%) | CWE (%) | QA_MultiDoc (%) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in b5.get("ruler_results", []):
            lines.append(f"| `{r['variant']}` | {r['context_len']} | {r['overall_pct']} | {r['NIAH_MK']} | {r['VT']} | {r['CWE']} | {r['QA_MultiDoc']} |")
        if b5.get("ruler_qa_subdag_1k"):
            lines.append("")
            lines.append("**RULER QA_MultiDoc O(1) T_keep=1024 Sub-DAG Rematerialization:**")
            for r in b5["ruler_qa_subdag_1k"]:
                lines.append(f"- `{r['variant']}` @ `{r['context_len']}` (n={r['n']}): `QA_MultiDoc = {r['QA_MultiDoc']}%`")
        lines.append("")

    # Block 6
    b6 = master.get("block6_aime2026")
    if b6:
        lines.append("## 6. AIME 2026 Long-CoT Thinking Mode (`max_new_tokens=16K`)")
        lines.append("| Variant | n | Acc (%) [95% CI] | Avg Gen Tok | Truncated | Wall (s) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for r in b6:
            ci = r.get("ci95_pct", [0, 0])
            lines.append(f"| `{r['variant']}` | {r['n_problems']} | {r['acc_pct']} [{ci[0]}, {ci[1]}] | {r['avg_gen_tokens']} | {r['truncated_count']} | {r['wall_s']} |")
        lines.append("")

    # Copy-ready IEEE CAL LaTeX tables
    lines.append("## 7. Copy-Ready IEEE CAL LaTeX `booktabs` Tables")
    lines.append("```latex")
    if b4:
        lines.append("\\begin{table}[t]")
        lines.append("\\centering\\footnotesize")
        lines.append("\\caption{Controlled Same-Pages Causal Hybrid 3:1 Ablation on MuSiQue Dev ($T_{\\text{keep}}=1024$).}")
        lines.append("\\begin{tabular}{lrrr}")
        lines.append("\\toprule")
        lines.append("Configuration & EM (\\%) & F1 (\\%) & Recall Any/All (\\%) \\\\")
        lines.append("\\midrule")
        for r in b4.get("musique_causal_ablation", []):
            name_tex = r["variant"].replace("_", "\\_")
            lines.append(f"\\texttt{{{name_tex}}} & {r['em_pct']:.2f} & {r['f1_pct']:.2f} & {r['any_support_recall_pct']:.1f}/{r['all_hops_recall_pct']:.1f} \\\\")
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")
    if b3:
        lines.append("")
        lines.append("\\begin{table}[t]")
        lines.append("\\centering\\footnotesize")
        lines.append("\\caption{Reasoning Regression Gate under Contiguous KIVI \\& Half-Precision DeltaNet State.}")
        lines.append("\\begin{tabular}{lrrr}")
        lines.append("\\toprule")
        lines.append("Mode & GSM8K (\\%) & MATH-500 (\\%) & Clamps \\\\")
        lines.append("\\midrule")
        for r in b3.get("reasoning_regression", []):
            name_tex = r["variant"].replace("_", "\\_")
            lines.append(f"\\texttt{{{name_tex}}} & {r['gsm8k_acc_pct']:.2f} & {r['math500_acc_pct']:.2f} & {r['fp16_clamp_events']} \\\\")
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")
    lines.append("```")

    md_path = out_dir / f"hl2c_v22_{hw_slug}_cal_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return master_json_path, md_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    j_path, m_path = build_master_report(args.out_dir)
    print(f"REPORT_GENERATED: json={j_path}, md={m_path}")


if __name__ == "__main__":
    main()
