"""Record live physical Kaggle Tesla T4 (sm_75) results into Qualia runtime tables
and generate the publication-grade 3-panel IEEE CAL Turing systems figure.

Input artifact (verbatim outputs from Kaggle GPU T4 x2 interactive sessions):
  hl2c-v2.2/artifacts/t4_sm75_live_results/hl2c_v22_t4_sm75_live_results.json

Outputs:
  - 4 canonical Qualia runtime tables + qualia_t4_table_receipts.json
  - hl2c_v22_t4_sm75_systems_cliff.svg (+ sidecar .qualia.json) & .png
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import qualia
from qualia import colors

WS_ROOT = Path(__file__).resolve().parents[2]
RES_DIR = WS_ROOT / "hl2c-v2.2" / "artifacts" / "t4_sm75_live_results"
SRC_JSON = RES_DIR / "hl2c_v22_t4_sm75_live_results.json"


async def record_tables(data: dict) -> dict:
    receipts: dict[str, dict] = {}

    # 1. Physical sm_75 native FP16 numerical stability gate
    t_gate = qualia.table(
        "hl2c-v22-t4-sm75-fp16-gate",
        title="Physical Tesla T4 (sm_75) native FP16 stability gate",
        replace_own=True,
    )
    gate_rows = []
    gate_ids = []
    for r in data["sm75_fp16_gate"]:
        gate_ids.append(f"t4_gate:{r['mode']}")
        gate_rows.append({
            "mode": str(r["mode"]),
            "dtype": str(r["dtype"]),
            "finite": bool(r["finite"]),
            "max_abs_logit": float(r["max_abs_logit"]),
            "fp16_clamp_events": int(r["fp16_clamp_events"]),
            "nonfinite_events": int(r["nonfinite_events"]),
            "evicted_tokens": int(r["evicted_tokens"]),
            "total_cache_mib": float(r["total_cache_mib"]),
            "kv_mib": float(r["kv_mib"]),
            "deltanet_state_mib": round(float(r["total_cache_mib"]) - float(r["kv_mib"]), 3),
        })
    rec_gate = await t_gate.write(gate_rows, row_ids=gate_ids)
    receipts["sm75_fp16_gate"] = {
        "table_id": rec_gate.get("table_id") or rec_gate.get("claim_id"),
        "rows": len(gate_rows),
    }

    # 2. Single-batch 4K apples-to-apples roofline (8 variants)
    t_b1 = qualia.table(
        "hl2c-v22-t4-sm75-b1-4k-roofline",
        title="Physical Tesla T4 (sm_75) single-batch 4K decode roofline",
        replace_own=True,
    )
    b1_rows = []
    b1_ids = []
    for r in data["b1_4k_roofline"]:
        b1_ids.append(f"t4_b1_4k:{r['variant']}")
        b1_rows.append({
            "variant": str(r["variant"]),
            "num_loops": int(r["num_loops"]),
            "t_keep": int(r["t_keep"]),
            "kv_bits": int(r["kv_bits"]),
            "deltanet_dtype": str(r["deltanet_dtype"]),
            "prefill_4k_s": float(r["prefill_4k_s"]),
            "decode_p50_ms": float(r["decode_p50_ms"]),
            "decode_p95_ms": float(r["decode_p95_ms"]),
            "tok_s": float(r["tok_s"]),
            "evicted_tokens": int(r["evicted_tokens"]),
            "total_cache_mib": float(r["total_cache_mib"]),
            "kv_mib": float(r["kv_mib"]),
            "deltanet_state_mib": round(float(r["total_cache_mib"]) - float(r["kv_mib"]), 3),
            "peak_vram_mib": float(r["peak_vram_mib"]),
        })
    rec_b1 = await t_b1.write(b1_rows, row_ids=b1_ids)
    receipts["b1_4k_roofline"] = {
        "table_id": rec_b1.get("table_id") or rec_b1.get("claim_id"),
        "rows": len(b1_rows),
    }

    # 3. Pinned PCIe Gen3 x16 H2D DMA microbenchmark
    t_pcie = qualia.table(
        "hl2c-v22-t4-sm75-pcie-dma",
        title="Physical Tesla T4 pinned PCIe Gen3 x16 H2D DMA latency",
        replace_own=True,
    )
    pcie_rows = []
    pcie_ids = []
    for r in data["pcie_dma_t4"]:
        pcie_ids.append(f"t4_pcie:p{r['pages']}")
        pcie_rows.append({
            "pages": int(r["pages"]),
            "tokens": int(r["tokens"]),
            "payload_mib": float(r["payload_mib"]),
            "h2d_p50_ms": float(r["h2d_p50_ms"]),
            "bw_gb_s": float(r["bw_gb_s"]),
        })
    rec_pcie = await t_pcie.write(pcie_rows, row_ids=pcie_ids)
    receipts["pcie_dma_t4"] = {
        "table_id": rec_pcie.get("table_id") or rec_pcie.get("claim_id"),
        "rows": len(pcie_rows),
    }

    # 4. Multi-batch 16K OOM cliff, O(1) invariance, and chunk-128 prefill micro-chunking
    t_mb = qualia.table(
        "hl2c-v22-t4-sm75-multibatch-16k",
        title="Physical Tesla T4 (14.9 GiB) multi-batch 16K OOM cliff and chunk-128 scaling",
        replace_own=True,
    )
    mb_rows = []
    mb_ids = []
    for r in data["multibatch_16k_oom_cliff"]:
        mb_ids.append(f"t4_mb:{r['variant']}:c{r['chunk_size']}:ctx{r['ctx_tokens']}:b{r['batch']}")
        mb_rows.append({
            "variant": str(r["variant"]),
            "batch": int(r["batch"]),
            "chunk_size": int(r["chunk_size"]),
            "ctx_tokens": int(r["ctx_tokens"]),
            "status": str(r["status"]),
            "oom": bool(r["oom"]),
            "decode_p50_ms": float(r["decode_p50_ms"]) if r["decode_p50_ms"] is not None else None,
            "agg_tok_s": float(r["agg_tok_s"]) if r["agg_tok_s"] is not None else None,
            "evicted_tokens": int(r["evicted_tokens"]) if r["evicted_tokens"] is not None else None,
            "total_cache_mib": float(r["total_cache_mib"]) if r["total_cache_mib"] is not None else None,
            "kv_mib": float(r["kv_mib"]) if r["kv_mib"] is not None else None,
            "peak_vram_mib": float(r["peak_vram_mib"]) if r["peak_vram_mib"] is not None else None,
        })
    rec_mb = await t_mb.write(mb_rows, row_ids=mb_ids)
    receipts["multibatch_16k_oom_cliff"] = {
        "table_id": rec_mb.get("table_id") or rec_mb.get("claim_id"),
        "rows": len(mb_rows),
    }

    (RES_DIR / "qualia_t4_table_receipts.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")
    return receipts


def make_t4_figure(data: dict) -> tuple[Path, Path]:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4), constrained_layout=True)

    mb = data["multibatch_16k_oom_cliff"]

    # Shared semantic style matching hl2c_v22_l4_systems_microarch.svg
    series_specs = [
        ("Stock_FP16_Full16K_R1",            "Stock FP16 Full-16K (R=1)",          colors.theme_gray,   "s", "--", 2.0),
        ("Stock_KIVI_INT8_Full16K_R1",       "Stock KIVI-8 Full-16K (R=1)",        colors.theme_brown,  "P", "--", 2.0),
        ("Stock_FP16_Evict1K_R1",            "Stock FP16 Evict-1K (R=1)",          colors.theme_purple, "v", ":",  2.0),
        ("Stock_KIVI_INT8_Evict1K_R1",       "Stock KIVI-8 Evict-1K (R=1)",        colors.theme_orange, "^", "-",  2.1),
        ("HL2C_KIVI_INT8_1K_FP32DN_R2",      "v2.2 KIVI-8 FP32-DN (R=2, c=512)",   colors.theme_blue,   "o", "-",  2.2),
        ("HL2C_KIVI_INT8_1K_FP16DN_R2",      "v2.2 KIVI-8 FP16-DN (R=2, c=512)",   colors.theme_green,  "D", "-.", 2.1),
        ("HL2C_KIVI_INT8_1K_FP32DN_R2_C128", "v2.2 KIVI-8 FP32-DN (R=2, c=128)",   colors.theme_cyan,   "*", "-",  2.3),
    ]

    # --- Panel A: Multi-Batch 16K Throughput & OOM Boundary on Physical Tesla T4 (14.9 GiB) ---
    ax = axes[0]
    for key, lbl, col, mk, ls, lw in series_specs:
        rows = sorted([r for r in mb if r["variant"] == key], key=lambda x: x["batch"])
        ok = [r for r in rows if not r["oom"]]
        ooms = [r for r in rows if r["oom"]]
        if not ok:
            continue
        xs = [r["batch"] for r in ok]
        ys = [r["agg_tok_s"] for r in ok]
        ms = 9.0 if mk == "*" else 6.0
        ax.plot(xs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=ms, label=lbl)
        if ooms:
            ob = ooms[0]["batch"]
            ax.scatter([ob], [ys[-1]], color=colors.theme_red, marker="X", s=80, zorder=6)

    # Non-overlapping annotations placed in open whitespace
    ax.annotate(
        "Full-16K OOM @ B=24\n(FP16 & KIVI-8)",
        xy=(24, 52.26),
        xytext=(35, 62),
        fontsize=7.6,
        color=colors.theme_red,
        arrowprops=dict(arrowstyle="->", color=colors.theme_red, lw=1.0),
    )
    ax.annotate(
        "R=2 (c=512) OOM @ B=48",
        xy=(48, 187.02),
        xytext=(36, 132),
        fontsize=7.6,
        color=colors.theme_red,
        arrowprops=dict(arrowstyle="->", color=colors.theme_red, lw=1.0),
    )
    ax.annotate(
        "c=128 OK @ B=48\n(282.1 tok/s)",
        xy=(48, 282.06),
        xytext=(48, 226),
        fontsize=7.5,
        color=colors.theme_cyan,
        ha="left",
        arrowprops=dict(arrowstyle="->", color=colors.theme_cyan, lw=1.0),
    )

    ax.set_title("A. Multi-Batch Decode Throughput & OOM Cliff (T4 14.9 GiB)", fontsize=10.0, pad=8)
    ax.set_xlabel("Concurrent Batch Size (B)", fontsize=9.2)
    ax.set_ylabel("Aggregate Decode Throughput (tok/s)", fontsize=9.2)
    ax.set_xlim(-2, 70)
    ax.set_ylim(0, 565)
    ax.set_xticks([1, 8, 16, 24, 32, 48, 64])
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2, ncol=1)

    # --- Panel B: Peak VRAM vs Batch Size (Exposing the R=2 Prefill Activation Cliff & c=128 Fix) ---
    ax = axes[1]
    t4_limit_gib = 14911.7 / 1024.0
    ax.axhline(t4_limit_gib, color=colors.theme_red, linestyle=":", linewidth=1.6, label=f"T4 VRAM Ceiling ({t4_limit_gib:.2f} GiB)")

    for key, lbl, col, mk, ls, lw in series_specs:
        rows = sorted([r for r in mb if r["variant"] == key and not r["oom"]], key=lambda x: x["batch"])
        if not rows:
            continue
        xs = [r["batch"] for r in rows]
        ys = [r["peak_vram_mib"] / 1024.0 for r in rows]
        ms = 9.0 if mk == "*" else 5.8
        ax.plot(xs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=ms)

    # Direct 16K verification overlays (hollow rings at B=24, 32 showing 0.0 MiB growth)
    f16_rows = [r for r in mb if r["variant"] == "HL2C_KIVI_INT8_1K_FP32DN_R2_FULL16K"]
    ax.scatter(
        [r["batch"] for r in f16_rows],
        [r["peak_vram_mib"] / 1024.0 for r in f16_rows],
        facecolors="none",
        edgecolors=colors.theme_blue,
        s=115,
        linewidths=1.6,
        zorder=7,
        label="Direct 16K check (0.0 MiB Δ)",
    )

    ax.annotate(
        "c=512 → c=128\n−5.23 GiB @ B=32\n(7.86 GiB @ B=48)",
        xy=(32, 6576.5 / 1024.0),
        xytext=(37, 3.6),
        fontsize=7.6,
        color=colors.theme_cyan,
        arrowprops=dict(arrowstyle="->", color=colors.theme_cyan, lw=1.1),
    )

    ax.set_title("B. Peak VRAM vs. Batch Size (Prefill Chunking Impact)", fontsize=10.0, pad=8)
    ax.set_xlabel("Concurrent Batch Size (B)", fontsize=9.2)
    ax.set_ylabel("Peak Allocated VRAM (GiB)", fontsize=9.2)
    ax.set_xlim(-2, 70)
    ax.set_ylim(0, 16.2)
    ax.set_xticks([1, 8, 16, 24, 32, 48, 64])
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)

    # --- Panel C: Single-Batch 4K Cache Footprint (KV + DeltaNet) & Decode TPOT across 8 Variants ---
    ax = axes[2]
    b1 = data["b1_4k_roofline"]
    short_names = {
        "Stock_FP16_Full4K_R1":        "Stock FP16 Full-4K (R=1)",
        "Stock_KIVI_INT8_Full4K_R1":   "Stock KIVI-8 Full-4K (R=1)",
        "Stock_KIVI_INT4_Full4K_R1":   "Stock KIVI-4 Full-4K (R=1)",
        "Stock_FP16_Evict1K_R1":       "Stock FP16 Evict-1K (R=1)",
        "Stock_KIVI_INT8_Evict1K_R1":  "Stock KIVI-8 Evict-1K (R=1)",
        "HL2C_KIVI_INT8_1K_FP32DN_R2": "v2.2 KIVI-8 FP32-DN (R=2)",
        "HL2C_KIVI_INT4_1K_FP32DN_R2": "v2.2 KIVI-4 FP32-DN (R=2)",
        "HL2C_KIVI_INT8_1K_FP16DN_R2": "v2.2 KIVI-8 FP16-DN (R=2)",
    }
    order = list(short_names.keys())
    by_var = {r["variant"]: r for r in b1}
    ordered = [by_var[k] for k in order]

    ys = np.arange(len(ordered))
    kv_vals = np.array([r["kv_mib"] for r in ordered])
    dn_vals = np.array([r["total_cache_mib"] - r["kv_mib"] for r in ordered])
    tpots = [r["decode_p50_ms"] for r in ordered]

    ax.barh(ys, kv_vals, height=0.62, color=colors.theme_blue, alpha=0.88, label="6-Layer Full-Attn KV")
    ax.barh(ys, dn_vals, left=kv_vals, height=0.62, color=colors.theme_orange, alpha=0.88, label="18-Layer DeltaNet State")

    for y_i, tot, tp in zip(ys, kv_vals + dn_vals, tpots):
        ax.text(tot + 1.2, y_i, f"{tot:.1f} MiB | {tp:.1f} ms", va="center", ha="left", fontsize=7.6)

    ax.set_yticks(ys)
    ax.set_yticklabels([short_names[r["variant"]] for r in ordered], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0, 96)
    ax.set_xlabel("Persistent Cache Footprint at 4K Context (MiB)", fontsize=9.2)
    ax.set_title("C. Single-Batch 4K Cache Breakdown & TPOT (B=1, Native FP16)", fontsize=10.0, pad=8)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)

    fig.suptitle(
        "Physical Turing Tesla T4 (sm_75, 14.9 GiB, Native FP16 + EFFICIENT_ATTENTION): Qwen3.5-2B + H-L2C v2.2",
        fontsize=11.2,
        y=1.03,
    )
    qualia.style(fig)

    svg_path = RES_DIR / "hl2c_v22_t4_sm75_systems_cliff.svg"
    png_path = RES_DIR / "hl2c_v22_t4_sm75_systems_cliff.png"
    qualia.save_figure(fig, str(svg_path))
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return svg_path, png_path


def main() -> None:
    import sys
    data = json.loads(SRC_JSON.read_text(encoding="utf-8"))
    if "--plot-only" not in sys.argv:
        receipts = asyncio.run(record_tables(data))
        print("TABLE_RECEIPTS:", json.dumps(receipts, indent=2))
    svg_path, png_path = make_t4_figure(data)
    print("FIGURE_SVG:", svg_path)
    print("FIGURE_PNG:", png_path)


if __name__ == "__main__":
    main()
