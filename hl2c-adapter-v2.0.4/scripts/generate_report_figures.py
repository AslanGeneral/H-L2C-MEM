"""Generate visually verified theme-aware publication figures for the H-L2C-Adapter v2.0.4 Performance Report."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import qualia
    from qualia import colors
    HAS_QUALIA_STYLE = True
except Exception:
    qualia = None
    colors = None
    HAS_QUALIA_STYLE = False

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _palette() -> dict:
    if HAS_QUALIA_STYLE and colors is not None:
        return {
            "stock_full": colors.theme_blue,
            "stock_evict": colors.theme_red,
            "stage_a": colors.theme_orange,
            "stage_b_doc": colors.theme_green,
            "stage_b_avx2": colors.theme_purple,
            "neutral": colors.theme_gray,
        }
    return {
        "stock_full": "#2563EB",
        "stock_evict": "#DC2626",
        "stage_a": "#D97706",
        "stage_b_doc": "#059669",
        "stage_b_avx2": "#7C3AED",
        "neutral": "#6B7280",
    }


def _rolling(vals: list[float], w: int = 25) -> np.ndarray:
    arr = np.asarray(vals, dtype=float)
    if len(arr) < w:
        return arr
    kernel = np.ones(w) / w
    pad = np.pad(arr, (w - 1, 0), mode="edge")
    return np.convolve(pad, kernel, mode="valid")


def _save_fig(fig: plt.Figure, stem: str) -> None:
    if HAS_QUALIA_STYLE and qualia is not None:
        qualia.style(fig)
        qualia.save_figure(fig, str(FIG_DIR / f"{stem}.svg"))
    else:
        fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    # Save PNG for visual inspection via file_read
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_training_convergence(pal: dict) -> None:
    hist_a = json.loads((REPO_ROOT / "checkpoints" / "stage_a" / "stage_a_history.json").read_text())
    hist_b1 = json.loads((REPO_ROOT / "checkpoints" / "stage_b" / "stage_b_history.json").read_text())
    p_b2 = REPO_ROOT / "checkpoints" / "stage_b_v2" / "stage_b_history.json"
    p_b3 = REPO_ROOT / "checkpoints" / "stage_b_v3" / "stage_b_history.json"
    hist_b = list(hist_b1)
    for p_next in (p_b2, p_b3):
        if p_next.exists():
            h_n = json.loads(p_next.read_text())
            off = hist_b[-1]["step"]
            hist_b.extend([{**h, "step": h["step"] + off} for h in h_n])

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)

    # Panel A: Stage A CE convergence
    ax = axes[0]
    steps_a = [h["step"] for h in hist_a]
    ce_a = [h["loss_ce"] for h in hist_a]
    ax.plot(steps_a, ce_a, color=pal["stage_a"], alpha=0.22, linewidth=0.9, label="Raw step CE")
    ax.plot(steps_a, _rolling(ce_a, 35), color=pal["stage_a"], linewidth=2.2, label="35-step rolling mean")
    ax.set_title("Stage A: Shared-KV/State Alignment (13.1M tokens)")
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Cross-entropy loss (nats)")
    ax.set_xlim(0, max(steps_a))
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", frameon=False)

    # Panel B: Stage B multi-objective eviction recovery
    ax = axes[1]
    steps_b = [h["step"] for h in hist_b]
    ce_b = [h["loss_ce"] for h in hist_b]
    kd_b = [h["loss_kd"] for h in hist_b]
    ptr_b = [h["loss_ptr"] for h in hist_b]
    w_b = min(25, max(5, len(steps_b) // 15))
    ax.plot(steps_b, _rolling(ce_b, w_b), color=pal["stage_b_doc"], linewidth=2.2, label="Answer/Evict CE")
    ax.plot(steps_b, _rolling(kd_b, w_b), color=pal["stock_full"], linewidth=2.0, linestyle="--", label="Full-KV Teacher Self-KD KL")
    ax.plot(steps_b, _rolling(ptr_b, w_b), color=pal["stage_b_avx2"], linewidth=2.0, linestyle=":", label="Multi-hop Pointer CE")
    if max(steps_b) >= 1100:
        ax.axvline(500, color=pal["neutral"], linestyle="-.", linewidth=0.9, alpha=0.65)
        ax.axvline(1100, color=pal["neutral"], linestyle="-.", linewidth=0.9, alpha=0.65)
        ymax = ax.get_ylim()[1]
        ax.text(508, ymax * 0.96, "P2: titles+gate", fontsize=7.5, va="top", color=pal["neutral"])
        ax.text(1108, ymax * 0.96, "P3: frozen A+WT", fontsize=7.5, va="top", color=pal["neutral"])
    ax.set_title("Stage B: Sub-DAG Eviction Recovery (T_keep=1024)")
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Loss (nats)")
    ax.set_xlim(0, max(steps_b))
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", frameon=False, fontsize=8)

    fig.suptitle("H-L2C-Adapter v2.0.4 Two-Stage Training Convergence on Qwen/Qwen3.5-2B (H100)", fontsize=12)
    _save_fig(fig, "fig1_training_convergence")


def plot_eviction_recovery_benchmarks(pal: dict) -> None:
    report = json.loads((REPO_ROOT / "artifacts" / "full_comparison_report.json").read_text())
    rows = {r["variant"]: r for r in report["comparison"]}

    order = [
        ("Stock_Qwen35_2B_R1_FullKV", "Stock R=1\n(Full-KV)", pal["stock_full"]),
        ("Stock_Qwen35_2B_R1_Evicted1024", "Stock R=1\n(Evicted 1K)", pal["stock_evict"]),
        ("StageA_HL2C_R2_SharedKV", "Stage A R=2\n(Shared-KV)", pal["stage_a"]),
        ("StageB_HL2C_R2_SubDAG_DocMem", "Stage B R=2\n(SubDAG Doc)", pal["stage_b_doc"]),
    ]
    if "StageB_HL2C_R2_SubDAG_AVX2Live" in rows:
        order.append(("StageB_HL2C_R2_SubDAG_AVX2Live", "Stage B R=2\n(Live AVX2)", pal["stage_b_avx2"]))
    order = [o for o in order if o[0] in rows]

    labels = [o[1] for o in order]
    bar_colors = [o[2] for o in order]
    x = np.arange(len(order))

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5), constrained_layout=True)

    # Panel 1: MuSiQue Multi-Hop QA EM & F1 (%)
    ax = axes[0]
    w = 0.36
    ems = [rows[o[0]]["musique_em"] * 100.0 for o in order]
    f1s = [rows[o[0]]["musique_f1"] * 100.0 for o in order]
    b1 = ax.bar(x - w / 2, ems, width=w, color=bar_colors, alpha=0.92, label="Exact Match (%)")
    b2 = ax.bar(x + w / 2, f1s, width=w, color=bar_colors, alpha=0.48, hatch="//", edgecolor=bar_colors, label="Token F1 (%)")
    for rect, v in zip(b1, ems):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.1, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    for rect, v in zip(b2, f1s):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.1, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("MuSiQue Dev Multi-Hop QA (Evicted 1K)")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, max(62.0, max(f1s) + 14.0))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=False, fontsize=8)

    # Panel 2: MuSiQue Answer NLL (lower is better)
    ax = axes[1]
    nlls = [rows[o[0]]["musique_ans_nll"] for o in order]
    bars = ax.bar(x, nlls, width=0.56, color=bar_colors)
    for rect, v in zip(bars, nlls):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_title("MuSiQue Answer NLL (Lower = Better)")
    ax.set_ylabel("Answer token NLL (nats)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, max(nlls) * 1.18)
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Gate B General Text (WikiText-2 Test PPL)
    ax = axes[2]
    wt2_full = [rows[o[0]]["wt2_fullkv_ppl"] for o in order]
    wt2_ev = [rows[o[0]]["wt2_evicted_ppl"] for o in order]
    b1 = ax.bar(x - w / 2 - 0.02, wt2_full, width=w * 0.92, color=bar_colors, alpha=0.92, label="Full-KV PPL")
    b2 = ax.bar(x + w / 2 + 0.02, wt2_ev, width=w * 0.92, color=bar_colors, alpha=0.48, hatch="..", edgecolor=bar_colors, label="Evicted 1K PPL")
    for rect, v in zip(b1, wt2_full):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.22, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
    for rect, v in zip(b2, wt2_ev):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.22, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_title("Gate B WikiText-2 Test PPL (Lower = Better)")
    ax.set_ylabel("Perplexity")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, max(max(wt2_full), max(wt2_ev)) * 1.24)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=False, fontsize=8)

    fig.suptitle("Held-Out Benchmark Comparison: Stock Qwen/Qwen3.5-2B vs. Fine-Tuned H-L2C-Adapter v2.0.4", fontsize=12)
    _save_fig(fig, "fig2_eviction_recovery_benchmarks")


def plot_long_context_scaling(pal: dict) -> None:
    report = json.loads((REPO_ROOT / "artifacts" / "full_comparison_report.json").read_text())
    s_rows = report["diagnostics"]["scaling_rows"]
    stock = sorted([r for r in s_rows if "Stock" in r["variant"]], key=lambda r: r["context_len"])
    hl2c = sorted([r for r in s_rows if "HL2C" in r["variant"]], key=lambda r: r["context_len"])

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3), constrained_layout=True)

    # Panel 1: Per-request KV + State + M_DAG Memory (MiB)
    ax = axes[0]
    xs = [r["context_len"] / 1024.0 for r in stock]
    ys_s = [r["kv_state_mib"] for r in stock]
    ys_h = [r["kv_state_mib"] for r in hl2c]
    ax.plot(xs, ys_s, marker="o", linewidth=2.2, color=pal["stock_full"], label="Stock R=1 (Full-KV, O(T))")
    ax.plot(xs, ys_h, marker="s", linewidth=2.2, color=pal["stage_b_doc"], label="H-L2C v2.0.4 R=2 (T_keep=4K, O(1))")
    for x_v, y_v in zip(xs, ys_s):
        ax.annotate(f"{y_v:.0f}", (x_v, y_v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    for x_v, y_v in zip(xs, ys_h):
        ax.annotate(f"{y_v:.0f}", (x_v, y_v), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8)
    ax.set_title("Per-Request KV + State + M_DAG Footprint")
    ax.set_xlabel("Context length (K tokens)")
    ax.set_ylabel("Cache + State memory (MiB / req)")
    ax.set_xlim(0, max(xs) * 1.09)
    ax.set_ylim(0, max(ys_s) * 1.18)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", frameon=False, fontsize=8)

    # Panel 2: Prefill Wall-Clock Time (seconds)
    ax = axes[1]
    pf_s = [r["prefill_ms"] / 1000.0 for r in stock]
    pf_h = [r["prefill_ms"] / 1000.0 for r in hl2c]
    ax.plot(xs, pf_s, marker="o", linewidth=2.2, color=pal["stock_full"], label="Stock R=1 Full-KV")
    ax.plot(xs, pf_h, marker="s", linewidth=2.2, color=pal["stage_b_doc"], label="H-L2C v2.0.4 R=2 + O(1) KV")
    for x_v, y_v in zip(xs[-2:], pf_s[-2:]):
        ax.annotate(f"{y_v:.1f}s", (x_v, y_v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    for x_v, y_v in zip(xs[-2:], pf_h[-2:]):
        ax.annotate(f"{y_v:.1f}s", (x_v, y_v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_title("Chunked Prefill Time on H100")
    ax.set_xlabel("Context length (K tokens)")
    ax.set_ylabel("Prefill latency (seconds)")
    ax.set_xlim(0, max(xs) * 1.09)
    ax.set_ylim(0, max(pf_s) * 1.18)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", frameon=False, fontsize=8)

    # Panel 3: Steady-State Eager Decode Latency (after cuDNN SDPA fix)
    ax = axes[2]
    t_s = [r["tpot_ms"] for r in stock]
    t_h = [r["tpot_ms"] for r in hl2c]
    ax.plot(xs, t_s, marker="o", linewidth=2.2, color=pal["stock_full"], label="Stock R=1 Full-KV")
    ax.plot(xs, t_h, marker="s", linewidth=2.2, color=pal["stage_b_doc"], label="H-L2C v2.0.4 R=2 + SubDAG")
    ax.set_title("Steady-State Eager Decode Latency")
    ax.set_xlabel("Context length (K tokens)")
    ax.set_ylabel("Time per output token (ms / tok)")
    ax.set_xlim(0, max(xs) * 1.09)
    ax.set_ylim(0, max(max(t_s), max(t_h)) * 1.32)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", frameon=False, fontsize=8)

    fig.suptitle("Measured H100 Long-Context Memory, Prefill, and Decode Scaling (2K to 32K Tokens)", fontsize=12)
    _save_fig(fig, "fig3_long_context_o1_scaling")


def plot_reasoning_and_retrieval_diagnostics(pal: dict) -> None:
    report = json.loads((REPO_ROOT / "artifacts" / "full_comparison_report.json").read_text())
    rows = {r["variant"]: r for r in report["comparison"]}
    corpus = json.loads((REPO_ROOT / "artifacts" / "production_corpus" / "index_manifest.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)

    # Panel 1: Gate B Reasoning (GSM8K & MATH-500)
    ax = axes[0]
    variants = [
        ("Stock_Qwen35_2B_R1_FullKV", "Stock R=1", pal["stock_full"]),
        ("StageA_HL2C_R2_SharedKV", "Stage A R=2", pal["stage_a"]),
        ("StageB_HL2C_R2_SubDAG_DocMem", "Stage B R=2", pal["stage_b_doc"]),
    ]
    variants = [v for v in variants if v[0] in rows]
    x = np.arange(len(variants))
    w = 0.35
    g_acc = [rows[v[0]]["gsm8k_acc"] * 100.0 for v in variants]
    m_acc = [rows[v[0]]["math500_acc"] * 100.0 for v in variants]
    b1 = ax.bar(x - w / 2, g_acc, width=w, color=[v[2] for v in variants], alpha=0.92, label="GSM8K Test (n=60)")
    b2 = ax.bar(x + w / 2, m_acc, width=w, color=[v[2] for v in variants], alpha=0.48, hatch="//", edgecolor=[v[2] for v in variants], label="MATH-500 (n=40)")
    for rect, v in zip(b1, g_acc):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    for rect, v in zip(b2, m_acc):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_title("Gate B Math Reasoning Accuracy (Held-Out)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([v[1] for v in variants])
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)

    # Panel 2: Real Layer #11 External Corpus Fail-Fast LSH + Pointer Recall@4
    ax = axes[1]
    lsh_d = corpus.get("lsh_diagnostics", {})
    sb_row = rows.get("StageB_HL2C_R2_SubDAG_DocMem", {})
    names = []
    vals = []
    cols = []
    if "spectemp_real_dev_recall15_exact" in lsh_d:
        names.append("SpecTemp LSH\nRecall@15 (3K P)")
        vals.append(lsh_d["spectemp_real_dev_recall15_exact"] * 100.0)
        cols.append(pal["stage_a"])
    if "infonce_rorth_dev_recall15_exact" in lsh_d:
        names.append("InfoNCE*R_orth\nRecall@15 (3K P)")
        vals.append(lsh_d["infonce_rorth_dev_recall15_exact"] * 100.0)
        cols.append(pal["stage_b_avx2"])
    names.extend(["CrossAttn Parent\nRecall@4 (M_DAG)", "CrossAttn Child\nRecall@4 (M_DAG)"])
    vals.extend([sb_row.get("ptr_parent_recall4", 0.0) * 100.0, sb_row.get("ptr_child_recall4", 0.0) * 100.0])
    cols.extend([pal["stage_b_doc"], pal["stock_full"]])

    x2 = np.arange(len(names))
    bars = ax.bar(x2, vals, width=0.55, color=cols)
    for rect, v in zip(bars, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_title("Real Layer #11 Retrieval & Sub-DAG Pointer Routing")
    ax.set_ylabel("Recall (%)")
    ax.set_xticks(x2)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Reasoning Retention and Real-Corpus Sub-DAG Retrieval Diagnostics", fontsize=12)
    _save_fig(fig, "fig4_reasoning_and_retrieval")


def plot_v21_lossless_ablation(pal: dict) -> None:
    p_v21 = REPO_ROOT / "artifacts" / "v21_lossless_report.json"
    if not p_v21.exists():
        return
    rep = json.loads(p_v21.read_text())
    rows = {r["variant"]: r for r in rep["controlled_ablation"]}

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.6), constrained_layout=True)

    # Panel 1: Controlled Same-Checkpoint MuSiQue Dev EM & F1 (strict T_keep <= 1024 vs Full-KV)
    ax = axes[0]
    order = [
        ("StageB_v3_R2_SubDAG_OFF", "Sub-DAG\nOFF", pal["stock_evict"]),
        ("StageB_HL2C_R2_SubDAG_DocMem", "v2.0.4\nVecInject", pal["neutral"]),
        ("StageB_v3_R2_v21_Lossless_Hybrid2Hop_Ext3K", "v2.1 Ext3K\n(12K docs)", pal["stage_b_avx2"]),
        ("StageB_v3_R2_v21_Lossless_BM25Only_2Hop", "v2.1 BM25\nOnly (2H)", pal["stage_a"]),
        ("StageB_v3_R2_v21_Lossless_Hybrid2Hop_DocMem", "v2.1 Hybrid\nSub-DAG+BM25", "#008080"),
        ("StageB_v3_R2_v21_Lossless_Pure1Hop", "v2.1 Pure\nSub-DAG", pal["stage_b_doc"]),
        ("Stock_Qwen35_2B_R1_FullKV", "Stock Full-KV\n(O(T) ceiling)", pal["stock_full"]),
    ]
    order = [o for o in order if o[0] in rows]
    x = np.arange(len(order))
    w = 0.36
    ems = [rows[o[0]]["musique_em"] * 100.0 for o in order]
    f1s = [rows[o[0]]["musique_f1"] * 100.0 for o in order]
    cols = [o[2] for o in order]
    b1 = ax.bar(x - w / 2, ems, width=w, color=cols, alpha=0.93, label="Exact Match (%)")
    b2 = ax.bar(x + w / 2, f1s, width=w, color=cols, alpha=0.45, hatch="//", edgecolor=cols, label="Token F1 (%)")
    for rect, v in zip(b1, ems):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6)
    for rect, v in zip(b2, f1s):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_title("Controlled MuSiQue Dev QA (Same Checkpoint, Strict T_keep<=1024)")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([o[1] for o in order], fontsize=7.8)
    ax.set_ylim(0, 52.0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)

    # Panel 2: Multi-Hop Supporting Page Recall into O(1) GPU Slot (Any-Support vs All-Hops)
    ax = axes[1]
    r_order = [
        ("StageB_v3_R2_v21_Lossless_Pure1Hop", "Pure Sub-DAG\n1-Hop (Doc)", pal["stage_b_doc"]),
        ("StageB_v3_R2_v21_Lossless_Pure2Hop", "Pure Sub-DAG\n2-Hop (Doc)", "#3A9D5D"),
        ("StageB_v3_R2_v21_Lossless_BM25Only_2Hop", "BM25-Only\n2-Hop (Doc)", pal["stage_a"]),
        ("StageB_v3_R2_v21_Lossless_Hybrid2Hop_DocMem", "Hybrid Sub-DAG\n+BM25 (Doc)", "#008080"),
        ("StageB_v3_R2_v21_Lossless_Hybrid2Hop_Ext3K", "Hybrid 2-Hop\nExt-3K (12K)", pal["stage_b_avx2"]),
    ]
    r_order = [o for o in r_order if o[0] in rows]
    x2 = np.arange(len(r_order))
    r_any = [rows[o[0]]["any_support_recall"] * 100.0 for o in r_order]
    r_all = [rows[o[0]]["all_hops_recall"] * 100.0 for o in r_order]
    c2 = [o[2] for o in r_order]
    b1 = ax.bar(x2 - w / 2, r_any, width=w, color=c2, alpha=0.92, label="Any Supporting Page Recalled (%)")
    b2 = ax.bar(x2 + w / 2, r_all, width=w, color=c2, alpha=0.45, hatch="..", edgecolor=c2, label="ALL Hops Recalled (%)")
    for rect, v in zip(b1, r_any):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
    for rect, v in zip(b2, r_all):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_title("Multi-Hop Evidence Recall into Bounded O(1) GPU KV Slot")
    ax.set_ylabel("Recall (%)")
    ax.set_xticks(x2)
    ax.set_xticklabels([o[1] for o in r_order], fontsize=8.0)
    ax.set_ylim(0, 112.0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)

    fig.suptitle("Sub-DAG v2.1 Zero-Retraining Lossless O(1) Page Router vs. v2.0.4 Vector Injection (L4 GPU)", fontsize=12)
    _save_fig(fig, "fig5_v21_lossless_ablation")


if __name__ == "__main__":
    pal = _palette()
    plot_training_convergence(pal)
    plot_eviction_recovery_benchmarks(pal)
    plot_long_context_scaling(pal)
    plot_reasoning_and_retrieval_diagnostics(pal)
    plot_v21_lossless_ablation(pal)
    print("Generated all 5 publication figures in", FIG_DIR)
