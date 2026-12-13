# H-L2C v2.2 (`H-L2C-Mem`)

**O(1) Tiered GPU–DRAM KV-Cache & Hierarchical Sub-DAG Selective Rematerialization for 3:1 Hybrid LLMs**
**3:1 ハイブリッドLLM向け 厳密 $O(1)$ 階層型GPU–DRAM KVキャッシュおよびSub-DAG選択的再実体化システム**

[![Language](https://img.shields.io/badge/Language-English%20%7C%20%E6%97%A5%E6%9C%AC%E8%AA%9E-1e3a8a)](README.ja.md)
[![Backbone](https://img.shields.io/badge/Backbone-Qwen%2FQwen3.5--2B-0f766e)](ARCHITECTURE.md)
[![Adapter](https://img.shields.io/badge/Adapter-12.54M%20Params%20(0.67%25)-2563eb)](ARCHITECTURE.md)
[![Tests](https://img.shields.io/badge/CPU%20Tests-4%2F4%20Suites%20PASS-16a34a)](tests/run_all_tests.py)
[![RFC Monograph](https://img.shields.io/badge/RFC%20Spec-15%20Pages%20%7C%2037%20Refs-d97706)](docs/HL2C_v22_RFC_Specification.pdf)
[![Target Venue](https://img.shields.io/badge/Target-IEEE%20CAL%20(4--Page)-7c3aed)](docs/HL2C_v22_RFC_Specification.pdf)

[English (`README.md`)](README.md) | [日本語版 (`README.ja.md`)](README.ja.md) | [Architecture Specification (`ARCHITECTURE.md`)](ARCHITECTURE.md) | [Formal RFC PDF (`15 pp., 37 refs`)](docs/HL2C_v22_RFC_Specification.pdf)

---

[Overview / 概要](#1-overview--概要) · [Key Findings / 主要な実験成果](#2-key-empirical-findings--主要な実験成果) · [Pipeline / システム構成](#3-system-pipeline--システム処理パイプライン) · [Quickstart / 再現手順](#4-quickstart--reproducibility--クイックスタートと再現手順) · [Repository / 構成](#5-repository-structure--リポジトリ構成) · [Pending Ablations / 今後の検証課題](#6-known-limitations--pending-ablations--既知の制約と未検証項目) · [FAQ](#7-faq--よくある質問) · [AI Disclosure & Citation / AI開示と引用](#8-ai-assistance-disclosure--citation--ai支援に関する開示と引用)

---

> [!IMPORTANT]
> **Verified Hardware Scope / 実機検証スコープ**: All v2.2 KV scaling, multi-batch throughput, WikiText-2 perplexity, and MuSiQue multi-hop QA numbers below were measured on real **NVIDIA L4 (24 GB)** hardware under **zero retraining** on top of the frozen `stage_b_v3` adapter (`12,535,077` parameters, `25.109 MB` FP16). Remaining IEEE CAL causal and reasoning checks are pre-packaged in [`kaggle/kaggle_t4_cal_suite.py`](kaggle/kaggle_t4_cal_suite.py) for free Kaggle `T4 x2` execution.
>
> 本リポジトリに記載された v2.2 の KV スケーリング、マルチバッチ推論スループット、WikiText-2 パープレキシティ、および MuSiQue マルチホップ QA の数値は、すべて実機 **NVIDIA L4 (24 GB)** 上で凍結済み `stage_b_v3` アダプタに対する**追加再学習なし (Zero Retraining)** で実測された結果である。残余の IEEE CAL 向け因果・推論アブレーションは [`kaggle/kaggle_t4_cal_suite.py`](kaggle/kaggle_t4_cal_suite.py) に統合されており、Kaggle `T4 x2` 環境で再現可能である。

---

## 1. Overview / 概要

### English Overview

**H-L2C v2.2 (`H-L2C-Mem`)** is a systems-oriented, strictly bounded **$O(1)$ GPU memory hierarchy** for serving **3:1 Hybrid Linear/Full-Attention LLMs** (`Qwen/Qwen3.5-2B`: 18 Gated DeltaNet recurrent layers + 6 Full-Attention GQA layers) under long-context and high-concurrency workloads on memory-constrained 24 GB GPUs.

Serving hybrid models at high batch concurrency (`B = 32`, `16K–32K` context) encounters two coupled architectural bottlenecks:
1. **HBM Capacity & Bandwidth Wall**: Even with only 6 Full-Attention layers, BF16 Full-KV grows to `6,149.2 MiB` at `B = 32, 16K`, saturating NVIDIA L4 HBM bandwidth at `95.3 tok/s`.
2. **Hybrid 3:1 Memory-Recovery Asymmetry**: Enforcing strict `O(1)` KV eviction (`T_keep = 1024`) collapses multi-hop factual QA (`MuSiQue Dev EM`: `41.67% -> 0.00%`). Crucially, naive zero-reprefill Pre-RoPE KV page swapping restores only the 6 Full-Attention layers (`25%`), leaving the 18 Gated DeltaNet recurrent states (`75%`) unrefreshed.

H-L2C v2.2 resolves both constraints without retraining the backbone by combining:
- **Tier-1 GPU HBM (`O(1)` Bounded Window)**: Smooth `page_size = 64` eviction + contiguous 5D asymmetric **KIVI** quantization (`INT8`/`INT4`, per-channel Key, per-token Value, `128`-token BF16 residual tail) + optional half-precision (`BF16`/`FP16`) DeltaNet recurrent-state compression (`19.69 -> 10.69 MiB/seq`).
- **Tier-2 CPU DRAM (`Sub-DAG` Hierarchical Page Store)**: Exact `12,065`-chunk aligned page store indexed by single-GEMV **Center-Radius Bounding-Box Parents** (`[c_P, r_P] @ [q, |q|]`), routed via **Ghost-Free Early-Exit Layer `#19`** (`CrossAttn_DAG`), **Question-First 2-Hop** bridge packing, and **PLSS `<PTR_ID_k>`** zero-copy entity locking.
- **Selective Full-24-Layer Rematerialization**: Re-materializes only the selected `K <= 6` pages (`~700–800` tokens, strictly `<= T_keep`) through all 18 Gated DeltaNet and 6 Full-Attention layers.

### 日本語概要

**H-L2C v2.2 (`H-L2C-Mem`)** は、**3:1 ハイブリッド線形・全注意言語モデル**（`Qwen/Qwen3.5-2B`: Gated DeltaNet 18層 + Full Softmax GQA 6層）を、メモリ制約のある 24 GB 級 GPU（NVIDIA L4 等）上で高並列・長文脈サービングするための、**厳密 $O(1)$ GPU KV キャッシュ階層および階層的 Sub-DAG ページルーティング機構**である。

ハイブリッドモデルの長文脈・高バッチ並列推論（`B = 32`, `16K–32K` トークン）においては、以下の 2 つの構造的ボトルネックが相互に結合して発生する。
1. **HBM 容量・帯域幅の壁**：Full-Attention が全体の 25%（6層）のみであっても、`B = 32, 16K` 条件では BF16 Full-KV が `6,149.2 MiB` に達し、L4 の HBM 帯域が飽和して総スループットは `95.3 tok/s` まで低下する。
2. **ハイブリッド 3:1 構造における状態回復の非対称性**：GPU 上の KV ウィンドウを厳密 $O(1)$（`T_keep = 1024`）に制限するとマルチホップ事実 QA 精度が崩壊する（`MuSiQue Dev EM`: `41.67% -> 0.00%`）。さらに、Full-Attention 層の KV ページのみを直接スワップインする Pre-RoPE KV ページングは全層の 25%（6層）しか復元できず、残る 75%（18層）の Gated DeltaNet 再帰状態が未更新のまま残存する。

H-L2C v2.2 では、凍結バックボーンおよび `stage_b_v3` アダプタに対する**追加再学習なし**で、以下の 3 要素を協調設計することで両課題を同時に解決する。
- **Tier-1 GPU HBM（厳密 $O(1)$ ウィンドウ）**：`page_size = 64` による平滑ページ追い出し、連続 5 次元テンソル化された非対称 **KIVI 量子化**（`INT8`/`INT4`、Key チャネル単位・Value トークン単位、末尾 128 トークン BF16 保持）、および DeltaNet 再帰状態の半精度圧縮（`19.69 -> 10.69 MiB/seq`）。
- **Tier-2 CPU DRAM（階層的 Sub-DAG ページストア）**：厳密整列済み `12,065` チャンクに対する単一 GEMV **Center-Radius バウンディングボックス親索引**（`[c_P, r_P] @ [q, |q|]`）、Coda 層を省略する **Ghost-Free Early-Exit（Layer `#19`）**、質問先頭配置型 **Question-First 2-Hop** パッキング、および **PLSS `<PTR_ID_k>`** エンティティ固定機構。
- **選択的全 24 層再実体化（Selective Rematerialization）**：選出された上位 `K <= 6` ページ（約 `700–800` トークン、`<= T_keep`）のみを全 24 層（DeltaNet 18 層 + Full-Attn 6 層）へ再投入し、全層の内部状態を整合的に復元する。

---

## 2. Key Empirical Findings / 主要な実験成果

> [!NOTE]
> Complete metric provenance and raw JSON logs are stored in [`artifacts/v22_gpu0_kv_results.json`](artifacts/v22_gpu0_kv_results.json) and [`artifacts/v22_gpu1_subdag_results.json`](artifacts/v22_gpu1_subdag_results.json).
>
> 詳細な測定条件・生 JSON ログは [`artifacts/v22_gpu0_kv_results.json`](artifacts/v22_gpu0_kv_results.json) および [`artifacts/v22_gpu1_subdag_results.json`](artifacts/v22_gpu1_subdag_results.json) に収録されている。

### 2.1. High-Concurrency `16K` Throughput (`B = 32`, NVIDIA L4 24 GB) / 高並列スループット

| Configuration / 構成 | Full-Attn KV (`B=32`) | Peak VRAM (`B=32`) | Step Latency | Aggregate Throughput | Speedup vs. Stock |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Stock Full-KV (R=1)` | `6,149.2 MiB` | `15,488.4 MiB` | `335.63 ms` | `95.3 tok/s` | `1.00x` |
| **`H-L2C v2.2 KIVI-INT8 1K (R=2)`** | **`226.9 MiB`** (`27.1x`) | `10,800.3 MiB` | `89.41 ms` | **`357.9 tok/s`** | **`3.76x`** |
| **`H-L2C v2.2 KIVI-INT8 1K (R=1)`** | **`226.9 MiB`** (`27.1x`) | **`7,490.9 MiB`** (`2.07x`) | **`73.13 ms`** | **`437.6 tok/s`** | **`4.59x`** |

### 2.2. Language Modeling Fidelity (`WikiText-2`, `12,288` Continuous Tokens, Evicted `1K`) / 言語モデル品質

| Variant / 手法 | Full-Attn KV (`1K` / `4K`) | Total GPU State (`1K` / `4K`) | WikiText-2 PPL | Drift vs. BF16 |
| --- | ---: | ---: | ---: | ---: |
| `Stock Full-KV O(N)` (ref @ `32K`) | `384.26 MiB` (`32K`) | `403.95 MiB` (`32K`) | `10.5574` | — |
| `Stock Evict-1K BF16 (w=512)` | `12.00` / `48.26 MiB` | `31.69` / `67.95 MiB` | `9.9059` | — |
| `H-L2C v2.2 Smooth-64 BF16` | `12.00` / `47.51 MiB` | `31.69` / `67.20 MiB` | `8.9456` | `0.00%` |
| **`H-L2C v2.2 Smooth-64 KIVI-INT8`** | **`7.32` / `25.53 MiB`** (`15.05x` vs `32K`) | **`27.00` / `45.21 MiB`** | **`8.9413`** | **`-0.05%` (Zero Drift)** |
| **`H-L2C v2.2 Smooth-64 KIVI-INT4`** | **`4.88` / `14.09 MiB`** (`27.27x` vs `32K`) | **`24.57` / `33.78 MiB`** | **`8.9992`** | **`+0.60%`** |

### 2.3. Multi-Hop Factual QA Recovery (`MuSiQue Dev`, `T_keep = 1024`) / マルチホップ事実 QA 回復

| Variant / 手法 | `n` | EM (%) | Token F1 (%) | Any-Support (%) | All-Hops (%) | Routing Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Stock Full-KV O(N)` (Upper Bound / 上限) | `60` | `41.67` | `42.96` | — | — | — |
| `Sub-DAG OFF` (Evicted `1K` Collapse) | `60` | `0.00` | `6.59` | — | — | `0.0 ms` |
| `v2.1 DocMem Pure 1-Hop` (Legacy / 旧版) | `60` | `33.33` | `18.27` | `83.33` | `46.67` | `114.8 ms` |
| **`v2.2 DocMem Pure 2-Hop` (FixedQ + EarlyExit + PLSS)** | `60` | **`28.33`** | **`34.83`** (`2.10x` v2.1) | `80.00` | `35.00` | **`193.9 ms`** |
| `v2.1 Ext-3K Hybrid 2-Hop` (Misaligned / 旧版) | `60` | `13.33` | `12.36` | `61.67` | `26.67` | `464.9 ms` |
| **`v2.2 Ext-3K Aligned 12,065 + BBox + PLSS`** | `60` | **`21.67`** (`+8.34 pp`) | **`28.06`** (`2.27x`) | **`88.33`** (`+26.7 pp`) | **`38.33`** (`+11.7 pp`) | **`262.2 ms`** (`1.77x`) |
| `v2.2 Direct Pre-RoPE KV Paging` (Zero Re-Prefill) | `30` | `16.67` | `24.06` | — | — | *(Direct KV Swap)* |

---

## 3. System Pipeline / システム処理パイプライン

```mermaid
flowchart TB
    IN["Input Sequence / Query (x_1..T)"] --> S0

    subgraph GPU_FWD["GPU Execution Trunk · Qwen/Qwen3.5-2B (Frozen 1.88B + 12.54M Adapter)"]
        S0["Stage 0 · Frozen Prelude [Layers 0..11]<br/>9 Gated DeltaNet + 3 Full-Attn → h_11, q_768"]
        S1["Stage 1 · Looped Core [Layers 12..19], R ∈ {1, 2}<br/>Pass t=0: Bit-Exact Backbone (Kill-Switch)<br/>Pass t=1: OrthoInj + 34-Gate Pass-Gated LoRA"]
        EE["Post-Mixer Layer #19 · CrossAttn_DAG (4Q/2KV)<br/>Ghost-Free Early Exit (Routing skips Coda & lm_head)"]
        S2["Stage 2–3 · Frozen Coda [Layers 20..23] + lm_head<br/>+ PLSS &lt;PTR_ID_k&gt; Zero-Copy Canonicalizer"]
    end

    subgraph TIER2["Tier-2 · Pinned CPU DRAM (Sub-DAG Hierarchical Page Store)"]
        BBOX["Center-Radius BBox Index · 3,017 Parents<br/>1-GEMV Upper Bound: [c_P, r_P] @ [q, |q|] (0.82 ms)"]
        BM25["Aligned 12,065-Chunk Store + CPU BM25<br/>RRF Fusion → Top-15 Parents / 60 Children → M_DAG"]
        PREROPE["Optional Pre-RoPE KIVI-INT8 Offloaded Pages<br/>(0 B GPU payload; Diagnostic Comparator)"]
    end

    subgraph TIER1["Tier-1 · GPU HBM Strictly Bounded O(1) Engine (FastContiguousKIVICache)"]
        KV["6 Full-Attn Layers · Contiguous 5D Paged Tensor<br/>[16 Sinks BF16 | Smooth P=64 KIVI INT8/INT4 | 128 Tail BF16]"]
        DN["18 Gated DeltaNet Layers · Fixed O(1) States<br/>Width-4 FP32 Conv1D + FP32 (19.69 MiB) or BF16 (10.69 MiB)"]
    end

    S0 -->|"Anchor h_11"| S1
    S0 -->|"Prefetch Key q_768"| BBOX
    BBOX --> BM25
    BM25 -->|"128-Slot M_DAG (<=192 KiB)"| EE
    S1 --> EE
    EE -->|"Selected K<=6 Pages (~700 tok <= T_keep)<br/>Full 24-Layer Rematerialization"| S0
    EE -.->|"Diagnostic: KV-Only Swap (Skips 75% DeltaNet)"| PREROPE
    S1 <--> KV
    S1 <--> DN
    S1 -->|"Final Answer Pass"| S2
```

For full mathematical equations, Admissibility Theorem proof, module API contracts, and the 37-reference provenance matrix, see [`ARCHITECTURE.md`](ARCHITECTURE.md) and [`docs/HL2C_v22_RFC_Specification.pdf`](docs/HL2C_v22_RFC_Specification.pdf).

数式定義・バウンディングボックス許容性定理の証明・モジュール契約・37 件の厳密な先行研究帰属マトリクスについては、[`ARCHITECTURE.md`](ARCHITECTURE.md) および [`docs/HL2C_v22_RFC_Specification.pdf`](docs/HL2C_v22_RFC_Specification.pdf) を参照のこと。

---

## 4. Quickstart & Reproducibility / クイックスタートと再現手順

### 4.1. Run All Automated Verification Suites on CPU (`$0` GPU) / CPU 自動検証スイートの実行

```bash
python3 hl2c-v2.2/tests/run_all_tests.py
```

Expected output / 期待される出力 (`~19 s` on CPU):
- `[PASS] test_v22_cpu.py`: KIVI INT8/INT4 SNR, `page_size = 64` eviction invariants, Center-Radius BBox exactness, Question-First Hop-2 packing, PLSS entity locking.
- `[PASS] test_v22_fast_cpu.py`: Contiguous 5D `FastContiguousKIVICache` numerical parity (`max err = 0.0`), `2.0x` DeltaNet `BF16`/`FP16` state compression, and `freeze_deltanet_state` causal hook.
- `[PASS] test_forensic_invariants.py`: Zero admissibility violations across real `corpus_index.npz` (`3,017` parents / `12,065` chunks), `100%` chunk alignment check, and KIVI outlier SNR.
- `[PASS] kaggle_t4_cal_suite.py --cpu-smoke`: End-to-end packaging & import check for the Kaggle `T4 x2` runner.

### 4.2. Run Pending IEEE CAL GPU Ablations on Free Kaggle `T4 x2` / Kaggle `T4 x2` での GPU 追加検証

> [!TIP]
> **Compute Track Selection / 計算資源の使い分け**:
> - **v2.2 Inference & IEEE CAL Ablations (PyTorch CUDA)**: Use free **Kaggle `T4 x2`** (`2 x 16 GB`, FP16, `30 hr/wk`).
> - **Full Adapter Retraining (`$0` TPU Track)**: The frozen v2.0.4 repository already ships a standalone Flax NNX/JAX track (`hl2c-adapter-v2.0.4/hl2c_adapter/jax_tpu/qwen35_nnx.py` & `scripts/train_tpu_v5e8.py` via `deltanet-tpu` Pure DP=8) for **Kaggle TPU v5e-8** (`20 hr/wk`), while PyTorch v2.2 KIVI/SDPA scripts remain CUDA-only.

```bash
pip -q install transformers==5.23.0 safetensors tqdm huggingface_hub
unzip -q /kaggle/input/hl2c-v22-release/hl2c-v2.2-complete-release.zip -d /kaggle/working/hl2c
python3 /kaggle/working/hl2c/hl2c-v2.2/kaggle/kaggle_t4_cal_suite.py \
    --work-dir /kaggle/working/hl2c \
    --out-json /kaggle/working/hl2c_v22_t4_cal_results.json
```

---

## 5. Repository Structure / リポジトリ構成

```text
hl2c-v2.2/
├── README.md                           # Bilingual EN / JA Repository Overview (This File)
├── README.ja.md                        # Dedicated Japanese Academic Lab README (日本語版)
├── ARCHITECTURE.md                     # Bilingual EN / JA System Architecture & Ontology Specification
├── docs/
│   ├── HL2C_v22_RFC_Specification.tex  # 10-Section Formal RFC-Style LaTeX Monograph
│   ├── HL2C_v22_RFC_Specification.pdf  # Compiled Verified PDF Monograph (15 Pages A4, 37 Citations)
│   └── references.bib                  # Complete Function-Scoped BibTeX Master Bibliography (37 Entries)
├── hl2c_v22/
│   ├── kv_cache_v22.py                 # KIVI INT8/INT4, Smooth page_size=64, Pre-RoPE Offload, Fair SDPA
│   ├── kv_cache_v22_fast.py            # Vectorized Contiguous 5D KIVI + DeltaNet BF16/FP16 & Freeze Hook
│   └── subdag_v22.py                   # Aligned Ext-3K Loader, Center-Radius BBox, Early-Exit #19, PLSS
├── tests/                              # Dedicated CPU Automated Test Suite ($0 GPU)
│   ├── run_all_tests.py                # Single-Command Full Verification Runner
│   ├── test_v22_cpu.py                 # Core KV & Sub-DAG Unit Invariants
│   ├── test_v22_fast_cpu.py            # Contiguous 5D KIVI, DeltaNet Half & Freeze Hook Tests
│   └── test_forensic_invariants.py     # Real Corpus BBox Admissibility & KIVI SNR Invariants
├── scripts/
│   ├── eval_v22_gpu0_kv_scaling.py     # NVIDIA L4 GPU0: WT2 PPL, Fair 2K–32K Scaling, Multi-Batch B=1..32
│   ├── eval_v22_gpu1_subdag_qa.py      # NVIDIA L4 GPU1: DocMem v2.2, Aligned Ext-3K, Pre-RoPE Direct KV
│   └── plot_v22_results.py             # Publication 3-Panel SVG/PNG Figure Generator
├── kaggle/
│   └── kaggle_t4_cal_suite.py          # Self-Contained Kaggle T4 x2 (FP16) IEEE CAL Verification Runner
└── artifacts/                          # Raw JSON Measurements and Publication Figures (SVG/PNG)
```

---

## 6. Known Limitations & Pending Ablations / 既知の制約と未検証項目

> [!WARNING]
> **Scientific Honesty & Open Verification Gates / 科学的厳密性に関する留意事項**: Do not over-claim causality or reasoning invariance until the three gates below finish on GPU (`kaggle_t4_cal_suite.py`).
>
> 以下の 3 項目は GPU 実機アブレーションが未完であるため、現時点では厳密な因果証明・推論無劣化証明として断定せず、オープンな検証課題として明示する。

| # | Pending Gate / 未検証ゲート | Scientific Rationale / 検証が必要な理由 | Target Script / 実行スクリプト |
| :---: | --- | --- | --- |
| **1** | **GSM8K (`n=40`) & MATH-500 (`n=30`) under KIVI & DeltaNet-Half** | Concurrent study `arXiv:2611.38968` reports GSM8K degradation (`0.600 -> 0.345`) under naive 8-bit integer state quantization. Must verify BF16/FP16 state + KIVI INT8/INT4 preserves math accuracy. | `kaggle_t4_cal_suite.py` (Block 1) |
| **2** | **Matched Same-Pages Causal Hybrid `3:1` Ablation (`n=60`)** | Current Pre-RoPE (`n=30`, `16.67%` EM) vs. Rematerialization (`n=60`, `28.33%` EM) differs in sample count and page-selection path. Controlled `freeze_deltanet_state=True` vs. `False` on identical pages isolates the 75% DeltaNet effect causally. | `kaggle_t4_cal_suite.py` (Block 2) |
| **3** | **Single-Batch (`B=1, 4K`) Contiguous KIVI & PCIe DMA Profiling** | Reference prototype `KIVIHybridKVCache` used a Python block loop (`144.3 ms/tok` at `B=1`). Must measure GPU speedup of `FastContiguousKIVICache` and real pinned-memory H2D DMA latency. | `kaggle_t4_cal_suite.py` (Block 3) |

---

## 7. FAQ / よくある質問

- **Q1. Why was EoE Drifter (`H-L2C-EOE`) excluded from v2.2? / なぜ EoE Drifter は v2.2 に統合しなかったのか？**
  **A:** SVD spectral auditing on frozen `Qwen/Qwen3.5-2B` Layer `#15` (`k/v_proj` effective rank `680–1,577`) showed that rank-16 Drifter bases capture only `3.3%–19.5%` of weight energy, require mandatory Phase-2 retraining from `R=0`, incur `10.39x` DoRA row-norm FLOP overhead, and leave Prelude/Coda KV (`96.9%` of KV at `32K`) unbounded. v2.2 stays strictly zero-retraining and memory-hierarchy focused.
- **Q2. Why did the early H100 `32K` prefill look `7.60x` faster, and was it corrected? / 初期 H100 測定で 32K prefill が 7.60 倍速く見えた原因は？**
  **A:** Forensic auditing revealed an unguarded Hopper `CUDNN_ATTENTION` dense-mask cliff above `kv_len = 4096` (`12.29x` slowdown per `1K` tokens). After patching `apply_fair_sdpa_and_prerope_patch` (and measuring on L4 without the cliff), Stock `32K` prefill is `5.59 s` vs. H-L2C `R=2` `7.50 s` (`1.34x` faster for Stock at `B=1`). All H-L2C v2.2 claims strictly exclude that artifact and rely on real multi-batch `B=32` throughput (`3.76x–4.59x`).
- **Q3. Why are there 37 references in the RFC PDF, and how many should go in the 4-page IEEE CAL submission? / RFC の 37 件の引用と 4 頁 IEEE CAL 投稿版の使い分けは？**
  **A:** `docs/references.bib` serves as the complete lineage archive across H-L2C v2.0.3–v2.2 (`37` verified, function-scoped entries with zero citation chunking). For the strict 4-page IEEE CAL camera-ready layout, select the `14–18` highest-impact citations from `references.bib` to preserve space for hardware plots and tables.

---

## 8. AI-Assistance Disclosure & Citation / AI支援に関する開示と引用

### IEEE PSPB Operations Manual §8.2.1.D Disclosure / AI支援ツールの利用開示

> *Acknowledgments: The author conceived the core architectural ideas (Sub-DAG hierarchical memory routing, PLSS zero-copy entity locking, and H-L2C looped hybrid memory formulation) and directed the experimental methodology. The author used Qualia, an AI-assisted computational research environment, to assist with code implementation, automated test engineering, profiling scripts, and manuscript editing. All code, mathematical derivations, and empirical results were reviewed and verified by the author, who assumes full responsibility for the work.*
>
> *謝辞（日本語参考訳）：本システムの核となるアーキテクチャ構想（Sub-DAG 階層型メモリルーティング、PLSS ゼロコピーエンティティ固定機構、および H-L2C ループ型ハイブリッドメモリ定式化）および実験計画の策定は著者が主導した。実装、自動テスト構築、プロファイリングスクリプト作成、および技術文書の編集補助に AI 支援計算研究環境 Qualia を使用した。すべてのコード、数式導出、および実測結果は著者が精査・検証しており、内容に関する全責任は著者が負う。*

### BibTeX Citation / 引用形式

```bibtex
@techreport{hl2c2026mem,
  author      = {H-L2C Research Project},
  title       = {{H-L2C v2.2 (H-L2C-Mem)}: {O(1)} Tiered {GPU--DRAM} {KV}-Cache and Hierarchical {Sub-DAG} Selective Rematerialization for 3:1 Hybrid {LLMs}},
  institution = {Technical RFC Specification (15 Pages, 37 Verified References)},
  year        = {2026},
  note        = {Built on frozen Qwen/Qwen3.5-2B + 12.54M H-L2C stage\_b\_v3 adapter}
}
```
