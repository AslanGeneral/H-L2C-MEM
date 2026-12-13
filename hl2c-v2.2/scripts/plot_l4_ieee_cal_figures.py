"""Generate publication-grade IEEE CAL figures from verified NVIDIA L4 H-L2C v2.2 results.

Produces two 3-panel vector SVG + PNG figures matching the workspace color palette:
  1. hl2c_v22_l4_systems_microarch.svg/.png
     (A) Multi-Batch 16K throughput & OOM boundary up to B=64
     (B) FastContiguousKIVICache B=1 4K TPOT & HBM bandwidth roofline
     (C) Microarchitectural layer-type decode latency breakdown (18 DeltaNet vs 6 Full-Attn vs KIVI vs 24 MLP)
  2. hl2c_v22_l4_causal_reasoning_ruler.svg/.png
     (A) Controlled single-variable causal Hybrid 3:1 ablation on MuSiQue Dev (n=100, T_keep=1024)
     (B) Reasoning regression gate (GSM8K n=100 & MATH-500 n=100 with 95% Wilson CIs)
     (C) RULER-Core long-context retention sweep (4K-32K) + Sub-DAG 1K QA_MultiDoc
"""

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
RES_DIR = WS_ROOT / "hl2c-v2.2" / "artifacts" / "l4_cal_results"


def _load(name: str):
    p = RES_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def make_systems_microarch_figure() -> tuple[Path, Path]:
    b1 = _load("block1_systems.json")
    assert b1 is not None, "Missing block1_systems.json"

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), constrained_layout=True)

    # Panel A: Multi-Batch 16K Throughput & OOM Boundary (B=1..64)
    ax = axes[0]
    mb = b1["multibatch_16k"]
    mb_specs = [
        ("Stock_FullKV_R1", "Stock Full-KV (R=1)", colors.theme_gray, "s", "--"),
        ("HL2C_v22_FastKIVI_INT8_1K_R2", "v2.2 KIVI-8 FP32-DN (R=2)", colors.theme_blue, "o", "-"),
        ("HL2C_v22_FastKIVI_INT8_BF16DN_1K_R2", "v2.2 KIVI-8 BF16-DN (R=2)", colors.theme_green, "D", "-."),
        ("HL2C_v22_FastKIVI_INT8_1K_R1", "v2.2 KIVI-8 FP32-DN (R=1)", colors.theme_orange, "^", "-"),
    ]
    max_y = 100.0
    max_b = 32
    for key, lbl, col, mk, ls in mb_specs:
        rows = sorted([r for r in mb if r["variant"] == key], key=lambda x: x["batch_size"])
        ok = [r for r in rows if not r["oom"]]
        ooms = [r for r in rows if r["oom"]]
        if not ok:
            continue
        xs = [r["batch_size"] for r in ok]
        ys = [r["agg_decode_tok_s"] for r in ok]
        max_y = max(max_y, max(ys))
        max_b = max(max_b, max(xs))
        ax.plot(xs, ys, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=6.5, label=lbl)
        if ooms:
            ob = ooms[0]["batch_size"]
            max_b = max(max_b, ob)
            ax.scatter([ob], [ys[-1]], color=colors.theme_red, marker="X", s=85, zorder=6)
            ax.annotate(
                f"OOM @ B={ob}",
                (ob, ys[-1]),
                xytext=(-6, 10),
                textcoords="offset points",
                fontsize=7.8,
                color=colors.theme_red,
                ha="center",
            )
    ax.set_title("A. Multi-Batch 16K Throughput & OOM (L4 24 GB)", fontsize=10.2, pad=8)
    ax.set_xlabel("Concurrent Batch Size (B)", fontsize=9.2)
    ax.set_ylabel("Aggregate Decode Throughput (tok/s)", fontsize=9.2)
    ax.set_xlim(0, max_b + 6)
    ax.set_ylim(0, max_y * 1.18)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=False, fontsize=7.8)

    # Panel B: B=1 4K FastContiguous KIVI TPOT & HBM Roofline
    ax = axes[1]
    b1_rows = b1["fast_kivi_b1_4k_roofline"]
    b1_labels = {
        "Stock_FullKV_R1": "Stock\nFull-KV R=1",
        "HL2C_v22_FP16_R2": "v2.2\nBF16 R=2",
        "HL2C_v22_FastKIVI_INT8_R2": "v2.2 Fast\nKIVI-8 R=2",
        "HL2C_v22_FastKIVI_INT4_R2": "v2.2 Fast\nKIVI-4 R=2",
    }
    b1_cols = [colors.theme_gray, colors.theme_blue, colors.theme_orange, colors.theme_green]
    xs = np.arange(len(b1_rows))
    tpots = [r["tpot_ms"] for r in b1_rows]
    bws = [r["achieved_hbm_gb_s"] for r in b1_rows]
    kvs = [r["kv_mib"] for r in b1_rows]
    bars = ax.bar(xs, tpots, width=0.55, color=b1_cols[: len(b1_rows)], alpha=0.88)
    for bar, tp, bw, kv in zip(bars, tpots, bws, kvs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            tp + max(tpots) * 0.025,
            f"{tp:.1f} ms\n{bw:.0f} GB/s\n({kv:.1f} MiB)",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )
    ax.set_title("B. Single-Batch 4K FastContiguous KIVI (B=1)", fontsize=10.2, pad=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([b1_labels.get(r["variant"], r["variant"]) for r in b1_rows], fontsize=8.3)
    ax.set_ylabel("Decode Latency TPOT (ms/tok)", fontsize=9.2)
    ax.set_ylim(0, max(tpots) * 1.32)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    # Panel C: Microarchitectural Layer-Type Decode Latency Breakdown
    ax = axes[2]
    ma = [r for r in b1.get("microarch_layer_breakdown", []) if not r.get("oom")]
    if ma:
        short_lbls = []
        for r in ma:
            cfg = r["config"]
            if "Stock" in cfg:
                short_lbls.append(f"Stock R=1\nB={r['batch_size']}")
            elif "R1" in cfg:
                short_lbls.append(f"v2.2 K8 R=1\nB={r['batch_size']}")
            else:
                short_lbls.append(f"v2.2 K8 R=2\nB={r['batch_size']}")
        xm = np.arange(len(ma))
        dn = np.array([r["deltanet_18l_ms"] for r in ma])
        kivi = np.array([r["kivi_dequant_ms"] for r in ma])
        fa_net = np.maximum(0.0, np.array([r["full_attn_6l_ms"] for r in ma]) - kivi)
        mlp = np.array([r["mlp_24l_ms"] for r in ma])
        oth = np.maximum(0.0, np.array([r["total_step_ms"] for r in ma]) - (dn + fa_net + kivi + mlp))

        w = 0.56
        ax.bar(xm, dn, w, color=colors.theme_blue, label="18x Gated DeltaNet")
        ax.bar(xm, fa_net, w, bottom=dn, color=colors.theme_red, label="6x Full-Attn (SDPA+Proj)")
        ax.bar(xm, kivi, w, bottom=dn + fa_net, color=colors.theme_purple, label="KIVI-8 Dequant")
        ax.bar(xm, mlp, w, bottom=dn + fa_net + kivi, color=colors.theme_orange, label="24x SwiGLU MLP")
        ax.bar(xm, oth, w, bottom=dn + fa_net + kivi + mlp, color=colors.theme_gray, label="Norm / LM Head")
        for i, r in enumerate(ma):
            tot = r["total_step_ms"]
            ax.text(i, tot + max(x["total_step_ms"] for x in ma) * 0.02, f"{tot:.1f} ms", ha="center", va="bottom", fontsize=7.8)
        ax.set_title("C. Decode Latency Breakdown by Layer Type", fontsize=10.2, pad=8)
        ax.set_xticks(xm)
        ax.set_xticklabels(short_lbls, fontsize=8.0)
        ax.set_ylabel("Decode Step Latency (ms)", fontsize=9.2)
        ax.set_ylim(0, max(x["total_step_ms"] for x in ma) * 1.25)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", frameon=False, fontsize=7.4)

    fig.suptitle("H-L2C v2.2 NVIDIA L4 Systems Characterization: Multi-Batch OOM, Fast KIVI Roofline & Microarchitecture", fontsize=11.2, y=1.03)
    qualia.style(fig)
    out_svg = RES_DIR / "hl2c_v22_l4_systems_microarch.svg"
    out_png = RES_DIR / "hl2c_v22_l4_systems_microarch.png"
    qualia.save_figure(fig, str(out_svg))
    fig.savefig(str(out_png), dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_svg, out_png


def make_causal_reasoning_ruler_figure() -> tuple[Path, Path]:
    b3 = _load("block3_reasoning.json")
    b4 = _load("block4_causal_musique.json")
    b5 = _load("block5_ruler.json")
    assert b3 is not None and b4 is not None and b5 is not None, "Missing Block 3, 4, or 5 JSON"

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), constrained_layout=True)

    # Panel A: Controlled Single-Variable Causal Hybrid 3:1 Ablation (Horizontal bars for clean labels)
    ax = axes[0]
    m_rows = b4["musique_causal_ablation"]
    lbl_map = {
        "Stock_Qwen35_2B_FullKV_R1": "Stock Full-KV O(N)",
        "StreamingLLM_Evict1K_R1": "StreamingLLM Evict-1K",
        "KIVI_INT8_Evict1K_Only_R1": "KIVI-8 Evict-1K Only",
        "Arm_A_TrueKVSwapOnly_StaleDeltaNet": "Arm A: KV-Swap (Stale DN)",
        "Arm_A0_TrueKVSwapOnly_ZeroDeltaNet": "Arm A0: KV-Swap (Zero DN)",
        "Arm_C_BM25Only_Full24L_Remat": "Arm C: BM25 + 24L Remat",
        "Arm_B_HL2C_v22_DocMem_Pure2Hop_Full24L_Remat": "Arm B: Pure 2H + 24L Remat",
        "HL2C_v22_DocMem_Hybrid2Hop_KIVI8_Full24L_Remat": "v2.2 Hybrid 2H (KIVI-8)",
        "HL2C_v22_Ext3K_Aligned12065_BBox_KIVI8_PLSS": "v2.2 Ext-3K 12K-pg (KIVI-8)",
    }
    y = np.arange(len(m_rows))
    h = 0.36
    ems = [r["em_pct"] for r in m_rows]
    f1s = [r["f1_pct"] for r in m_rows]
    ax.barh(y - h / 2, ems, h, color=colors.theme_blue, label="EM (%)")
    ax.barh(y + h / 2, f1s, h, color=colors.theme_orange, label="Token F1 (%)")
    for yi, em, f1 in zip(y, ems, f1s):
        ax.text(max(em, f1) + 0.8, yi, f"{em:.1f} / {f1:.1f}", va="center", ha="left", fontsize=7.4)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl_map.get(r["variant"], r["variant"]) for r in m_rows], fontsize=7.9)
    ax.invert_yaxis()
    ax.set_xlabel("MuSiQue Dev Accuracy (%)", fontsize=9.2)
    n_m = m_rows[0]["n_samples"]
    ax.set_title(f"A. Causal Hybrid 3:1 Ablation (n={n_m}, T_keep=1K)", fontsize=10.0, pad=8)
    ax.set_xlim(0, max(max(ems), max(f1s), 50) * 1.24)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=False, fontsize=8.0)

    # Panel B: Reasoning Regression Gate (GSM8K & MATH-500 with 95% Wilson CI)
    ax = axes[1]
    r_rows = b3["reasoning_regression"]
    r_lbls = []
    for r in r_rows:
        v = r["variant"]
        if "Stock" in v:
            r_lbls.append("Stock\nFullKV R=1")
        elif "INT8_BF16" in v or "INT8_FP16" in v:
            r_lbls.append("v2.2 K8\nHalf-DN")
        elif "INT8" in v:
            r_lbls.append("v2.2 K8\nFP32-DN")
        elif "INT4" in v:
            r_lbls.append("v2.2 K4\nFP32-DN")
        else:
            r_lbls.append("v2.2 BF16\nFP32-DN")
    xr = np.arange(len(r_rows))
    w = 0.36
    g_acc = np.array([r["gsm8k_acc_pct"] for r in r_rows])
    g_err = np.array([
        [max(0.0, r["gsm8k_acc_pct"] - r["gsm8k_ci95_pct"][0]) for r in r_rows],
        [max(0.0, r["gsm8k_ci95_pct"][1] - r["gsm8k_acc_pct"]) for r in r_rows],
    ])
    m_acc = np.array([r["math500_acc_pct"] for r in r_rows])
    m_err = np.array([
        [max(0.0, r["math500_acc_pct"] - r["math500_ci95_pct"][0]) for r in r_rows],
        [max(0.0, r["math500_ci95_pct"][1] - r["math500_acc_pct"]) for r in r_rows],
    ])
    ax.bar(xr - w / 2, g_acc, w, yerr=g_err, capsize=3, color=colors.theme_blue, label=f"GSM8K (n={r_rows[0]['gsm8k_n']})")
    ax.bar(xr + w / 2, m_acc, w, yerr=m_err, capsize=3, color=colors.theme_green, label=f"MATH-500 (n={r_rows[0]['math500_n']})")
    for i, (ga, ma_v) in enumerate(zip(g_acc, m_acc)):
        ax.text(i - w / 2, ga + g_err[1, i] + 1.5, f"{ga:.0f}", ha="center", va="bottom", fontsize=7.4, color=colors.theme_blue)
        ax.text(i + w / 2, ma_v + m_err[1, i] + 1.5, f"{ma_v:.0f}", ha="center", va="bottom", fontsize=7.4, color=colors.theme_green)
    ax.set_xticks(xr)
    ax.set_xticklabels(r_lbls, fontsize=8.0)
    ax.set_ylabel("Accuracy (%) ± 95% Wilson CI", fontsize=9.2)
    ax.set_ylim(0, 100)
    ax.set_title("B. Reasoning Non-Regression Gate", fontsize=10.0, pad=8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=False, fontsize=8.0)

    # Panel C: RULER-Core Long-Context Sweep (4K..32K)
    ax = axes[2]
    rul = b5["ruler_results"]
    rul_sub = b5.get("ruler_qa_subdag_1k", [])
    rul_specs = [
        ("Stock_FullKV_R1", "Stock Full-KV (Overall)", colors.theme_gray, "s", "--"),
        ("StreamingLLM_Evict1K_R1", "StreamingLLM 1K (Overall)", colors.theme_red, "x", ":"),
        ("HL2C_v22_FastKIVI_INT8_4K_R2", "v2.2 KIVI-8 4K (Overall)", colors.theme_blue, "o", "-"),
    ]
    all_lens = sorted({r["context_len"] for r in rul})
    x_map = {L: i for i, L in enumerate(all_lens)}
    for key, lbl, col, mk, ls in rul_specs:
        sub = sorted([r for r in rul if r["variant"] == key], key=lambda x: x["context_len"])
        if not sub:
            continue
        ax.plot([x_map[r["context_len"]] for r in sub], [r["overall_pct"] for r in sub],
                color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=6.5, label=lbl)
    # Overlay Sub-DAG 1K QA_MultiDoc points vs Stock QA_MultiDoc
    stk_qa = sorted([r for r in rul if r["variant"] == "Stock_FullKV_R1"], key=lambda x: x["context_len"])
    if stk_qa:
        ax.plot([x_map[r["context_len"]] for r in stk_qa], [r["QA_MultiDoc"] for r in stk_qa],
                color=colors.theme_gray, marker="^", linestyle=":", linewidth=1.4, markersize=5.5, alpha=0.8, label="Stock Full-KV (QA Only)")
    if rul_sub:
        ax.scatter([x_map[r["context_len"]] for r in rul_sub if r["context_len"] in x_map],
                   [r["QA_MultiDoc"] for r in rul_sub if r["context_len"] in x_map],
                   color=colors.theme_orange, marker="*", s=130, zorder=7, label="v2.2 Sub-DAG 1K (QA Only)")
        for r in rul_sub:
            if r["context_len"] in x_map:
                dy = -14 if r["context_len"] == 16384 else 9
                ax.annotate(f"{r['QA_MultiDoc']:.1f}%", (x_map[r["context_len"]], r["QA_MultiDoc"]),
                            xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7.8, color=colors.theme_orange)

    ax.set_xticks(range(len(all_lens)))
    ax.set_xticklabels([f"{L//1024}K" for L in all_lens], fontsize=8.8)
    ax.set_xlabel("Context Length (tokens)", fontsize=9.2)
    ax.set_ylabel("RULER-Core Score (%)", fontsize=9.2)
    ax.set_ylim(0, 105)
    ax.set_title("C. RULER-Core Sweep (4K–32K) & Sub-DAG 1K QA", fontsize=10.0, pad=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=False, fontsize=7.3)

    fig.suptitle("H-L2C v2.2 Capability Verification on Qwen/Qwen3.5-2B: Causal 3:1 Hybrid Isolation, Math & RULER-Core", fontsize=11.2, y=1.03)
    qualia.style(fig)
    out_svg = RES_DIR / "hl2c_v22_l4_causal_reasoning_ruler.svg"
    out_png = RES_DIR / "hl2c_v22_l4_causal_reasoning_ruler.png"
    qualia.save_figure(fig, str(out_svg))
    fig.savefig(str(out_png), dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_svg, out_png


if __name__ == "__main__":
    s1, p1 = make_systems_microarch_figure()
    s2, p2 = make_causal_reasoning_ruler_figure()
    print("GENERATED_FIGURES:", s1, p1, s2, p2)
