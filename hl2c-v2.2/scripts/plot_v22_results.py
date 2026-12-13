"""Generate clean 3-panel publication figure for H-L2C v2.2 L4 KV-Cache & Sub-DAG results."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import qualia
from qualia import colors

WS_ROOT = Path(__file__).resolve().parents[2]
ART_DIR = WS_ROOT / "hl2c-v2.2" / "artifacts"
V21_JSON = WS_ROOT / "hl2c-adapter-v2.0.4" / "artifacts" / "v21_lossless_report.json"

g0 = json.loads((ART_DIR / "v22_gpu0_kv_results.json").read_text(encoding="utf-8"))
g1 = json.loads((ART_DIR / "v22_gpu1_subdag_results.json").read_text(encoding="utf-8"))
v21 = json.loads(V21_JSON.read_text(encoding="utf-8"))

fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), constrained_layout=True)

# --- Panel A: Multi-Batch 16K Aggregate Throughput (tok/s) vs Batch Size on L4 ---
ax = axes[0]
mb = g0["multibatch_16k_l4"]
series_cfg = [
    ("Stock_FullKV_R1", "Stock Full-KV (R=1)", colors.theme_gray, "s", "--"),
    ("HL2C_v22_O1_KIVI_INT8_1K_R2", "H-L2C v2.2 KIVI-8 (R=2)", colors.theme_blue, "o", "-"),
    ("HL2C_v22_O1_KIVI_INT8_1K_R1", "H-L2C v2.2 KIVI-8 (R=1)", colors.theme_orange, "^", "-"),
]
for key, lbl, col, mk, ls in series_cfg:
    sub = sorted([r for r in mb if r["variant"] == key], key=lambda x: x["batch_size"])
    xs = [r["batch_size"] for r in sub]
    ys = [r["agg_decode_tok_s"] for r in sub]
    ax.plot(xs, ys, color=col, marker=mk, linestyle=ls, linewidth=2.2, markersize=7, label=lbl)
    # Direct value label on B=32 endpoint
    ax.annotate(
        f"{ys[-1]:.0f} tok/s",
        (xs[-1], ys[-1]),
        xytext=(-44, 9 if key != "Stock_FullKV_R1" else -16),
        textcoords="offset points",
        fontsize=8.2,
        color=col,
    )

ax.set_title("A. Multi-Batch 16K Throughput (L4 24 GB)", fontsize=10.5, pad=8)
ax.set_xlabel("Concurrent Batch Size (B)", fontsize=9.5)
ax.set_ylabel("Aggregate Decode Throughput (tok/s)", fontsize=9.5)
ax.set_xticks([1, 4, 8, 16, 32])
ax.set_xlim(0, 36)
ax.set_ylim(0, 500)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="upper left", frameon=False, fontsize=8.3)

# --- Panel B: KV Compression vs WikiText-2 Evicted 1K PPL (L4) ---
ax = axes[1]
wt2 = g0["wt2_kv_ablation"]
bar_specs = [
    ("Stock_Evict1K_BF16_w512", "Stock\nBF16", colors.theme_gray),
    ("HL2C_v22_Smooth64_BF16", "v2.2\nBF16", colors.theme_blue),
    ("HL2C_v22_Smooth64_KIVI_INT8", "v2.2\nKIVI-8", colors.theme_orange),
    ("HL2C_v22_Smooth64_KIVI_INT4", "v2.2\nKIVI-4", colors.theme_green),
]
x_pos = np.arange(len(bar_specs))
kv_vals = [next(r["kv_gpu_mib"] for r in wt2 if r["variant"] == k) for k, _, _ in bar_specs]
ppl_vals = [next(r["ppl"] for r in wt2 if r["variant"] == k) for k, _, _ in bar_specs]
cols_b = [c for _, _, c in bar_specs]
bars = ax.bar(x_pos, kv_vals, width=0.52, color=cols_b, alpha=0.85)
for bar, kv, ppl in zip(bars, kv_vals, ppl_vals):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        kv + 0.35,
        f"{kv:.2f} MiB\nPPL {ppl:.2f}",
        ha="center",
        va="bottom",
        fontsize=8.0,
    )
ax.set_title("B. 1K Evicted KV Size & WT2 PPL (12,288 tok)", fontsize=10.5, pad=8)
ax.set_xticks(x_pos)
ax.set_xticklabels([lbl for _, lbl, _ in bar_specs], fontsize=8.8)
ax.set_ylabel("6-Layer Full-Attn GPU KV (MiB)", fontsize=9.5)
ax.set_ylim(0, 15.8)
ax.grid(True, axis="y", linestyle="--", alpha=0.35)

# --- Panel C: Sub-DAG v2.1 vs v2.2 MuSiQue Dev Token F1 & EM (T_keep=1024) ---
ax = axes[2]
v21_map = {r["variant"]: r for r in v21["controlled_ablation"]}
v22_map = {r["variant"]: r for r in g1["musique_v22_ablation"]}
pr_row = g1["prerope_direct_kv_paging"]

cats = [
    "SubDAG\nOFF",
    "PreRoPE\nDirectKV*",
    "v2.1\nPure2Hop",
    "v2.2\nPure2Hop",
    "v2.1\nExt-3K",
    "v2.2\nExt-3K",
]
em_vals = [
    0.0,
    pr_row["em_pct"],
    v21_map["StageB_v3_R2_v21_Lossless_Pure2Hop"]["musique_em"] * 100.0,
    v22_map["v22_DocMem_Pure2Hop_FixedQ_EarlyExit_PLSS"]["em_pct"],
    v21_map["StageB_v3_R2_v21_Lossless_Hybrid2Hop_Ext3K"]["musique_em"] * 100.0,
    v22_map["v22_Ext3K_Aligned12065_BBox_Hybrid2Hop_PLSS"]["em_pct"],
]
f1_vals = [
    v21_map["StageB_v3_R2_SubDAG_OFF"]["musique_f1"] * 100.0,
    pr_row["f1_pct"],
    v21_map["StageB_v3_R2_v21_Lossless_Pure2Hop"]["musique_f1"] * 100.0,
    v22_map["v22_DocMem_Pure2Hop_FixedQ_EarlyExit_PLSS"]["f1_pct"],
    v21_map["StageB_v3_R2_v21_Lossless_Hybrid2Hop_Ext3K"]["musique_f1"] * 100.0,
    v22_map["v22_Ext3K_Aligned12065_BBox_Hybrid2Hop_PLSS"]["f1_pct"],
]
xc = np.arange(len(cats))
w = 0.36
b_em = ax.bar(xc - w / 2, em_vals, w, color=colors.theme_blue, label="EM (%)")
b_f1 = ax.bar(xc + w / 2, f1_vals, w, color=colors.theme_orange, label="Token F1 (%)")
for bar, val in zip(b_em, em_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}", ha="center", va="bottom", fontsize=7.3, color=colors.theme_blue)
for bar, val in zip(b_f1, f1_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}", ha="center", va="bottom", fontsize=7.3, color=colors.theme_orange)

ax.set_title("C. MuSiQue Dev Recovery: v2.1 vs v2.2 (n=60, *n=30)", fontsize=10.5, pad=8)
ax.set_xticks(xc)
ax.set_xticklabels(cats, fontsize=8.0)
ax.set_ylabel("Accuracy (%)", fontsize=9.5)
ax.set_ylim(0, 44)
ax.grid(True, axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper left", frameon=False, fontsize=8.3)

fig.suptitle("H-L2C v2.2 Real-Hardware L4 Verification: KV Compression, Multi-Batch Scaling & Sub-DAG QA", fontsize=11.5, y=1.04)
qualia.style(fig)
out_svg = ART_DIR / "v22_l4_kv_and_subdag_results.svg"
out_png = ART_DIR / "v22_l4_kv_and_subdag_results.png"
qualia.save_figure(fig, str(out_svg))
fig.savefig(str(out_png), dpi=180, bbox_inches="tight")
plt.close(fig)
print("SAVED:", out_svg, out_png)
