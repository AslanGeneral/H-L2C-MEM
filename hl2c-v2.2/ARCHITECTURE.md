# H-L2C (`H-L2C-Mem` v2.2) — System Architecture & Ontology Specification
# H-L2C (`H-L2C-Mem` v2.2) — システムアーキテクチャおよび構成要素仕様書

[![Language](https://img.shields.io/badge/Format-Bilingual%20EN%20%7C%20%E6%97%A5%E6%9C%AC%E8%AA%9E-1e3a8a)](README.ja.md)
[![RFC Monograph](https://img.shields.io/badge/RFC%20PDF-15%20Pages%20%7C%2037%20Refs-d97706)](docs/HL2C_v22_RFC_Specification.pdf)
[![Scope](https://img.shields.io/badge/Scope-H--L2C%20v2.0.4%20%E2%86%92%20v2.2-0f766e)](README.md)

[Overview (`README.md`)](README.md) | [日本語版 (`README.ja.md`)](README.ja.md) | **Architecture (`ARCHITECTURE.md`)** | [Formal RFC PDF (`15 pp., 37 refs`)](docs/HL2C_v22_RFC_Specification.pdf)

---

[1. Architectural Problem / 設計課題](#1-architectural-problem--design-goals--設計課題と目標) · [2. System Topology / システム構造](#2-system-topology--dataflow--システム構造とデータフロー) · [3. Component Ontology / 構成要素表](#3-component-ontology--module-map--構成要素オントロジーとモジュール対応) · [4. Mathematical Formulations / 数式定式化](#4-key-mathematical-formulations--主要数式定式化) · [5. Empirical Summary / 実測結果](#5-verified-hardware-performance-summary--実機性能検証結果) · [6. Provenance / 先行研究帰属](#6-provenance--anti-citation-chunking-attribution--先行研究の帰属と新規性境界) · [7. Pending Ablations / 未検証項目](#7-pending-ablations--verification-commands--未検証課題と検証コマンド)

---

> [!NOTE]
> **Scope Boundary / 仕様範囲**: This document specifies **H-L2C (`v2.0.4 -> v2.1 -> v2.2` / `H-L2C-Mem`)** exclusively on top of frozen `Qwen/Qwen3.5-2B` (`1,881,825,088` text parameters + `12,535,077` trainable adapter parameters). Experimental EoE Drifter components are intentionally excluded from v2.2 because spectral SVD analysis proved rank-16 projections capture only `3.3%–19.5%` of Layer `#15` weight energy and require full retraining.
>
> 本仕様書は、凍結済み `Qwen/Qwen3.5-2B`（テキスト部 `1,881,825,088` パラメータ＋学習済みアダプタ `12,535,077` パラメータ）上の **H-L2C (`v2.0.4 -> v2.1 -> v2.2` / `H-L2C-Mem`)** のみを規定する。EoE Drifter 機構は、SVD スペクトル監査の結果 Layer `#15` の重みエネルギー捕捉率が `3.3%–19.5%` に留まり再学習が必須となるため、v2.2 スコープから明示的に除外されている。

---

## 1. Architectural Problem & Design Goals / 設計課題と目標

Modern 3:1 Hybrid Linear/Full-Attention LLMs (`Qwen3.5`, `Kimi-Linear`, `Nemotron-3`) keep 75% of layers in constant-size recurrent states (Gated DeltaNet) and 25% in growing softmax KV caches. Under high-concurrency long-context serving (`B = 32+`, `16K–32K` tokens) on 24 GB GPUs:
1. **HBM Capacity & Bandwidth Wall**: BF16 KV across the 6 Full-Attention layers reaches `6,149.2 MiB` at `B = 32, 16K`, capping NVIDIA L4 throughput at `95.3 tok/s`.
2. **Hybrid 3:1 Memory-Recovery Asymmetry**: Bounding GPU KV to `O(1)` (`T_keep = 1024`) drops `MuSiQue Dev` EM from `41.67%` to `0.00%`. Direct KV-only page swapping (`Pre-RoPE KV Paging`) restores only the 6 Full-Attention layers (`25%`), leaving the 18 DeltaNet states (`75%`) stale.

現代の 3:1 ハイブリッド LLM（線形再帰 18 層＋Full-Attention 6 層）を 24 GB GPU 上で高並列長文脈サービングする際、(1) Full-Attention 6 層の BF16 KV 膨張による HBM 帯域飽和（`B = 32, 16K` で `6,149.2 MiB`, `95.3 tok/s`）、および (2) 厳密 $O(1)$ 退避時の事実 QA 崩壊と「KV ページ復元のみでは 75% の DeltaNet 層が未更新のまま残る非対称性」の 2 課題が生じる。

**H-L2C v2.2 (`H-L2C-Mem`)** enforces four hard invariants with **zero retraining**:
- **Invariant I1 (Bit-Exact Kill-Switch / ビット一致キルスイッチ)**: At `R = 1` with empty `M_DAG`, `max|Delta logits| = 0.0` against stock `Qwen/Qwen3.5-2B`.
- **Invariant I2 (Strict $O(1)$ GPU Residency / 厳密定数 GPU メモリ)**: Smooth `page_size = 64` eviction + contiguous 5D KIVI `INT8`/`INT4` bounds KV to `7.32 / 4.88 MiB/seq` (`1K`) and `25.53 / 14.09 MiB/seq` (`4K`).
- **Invariant I3 (Admissible 1-GEMV Hierarchical Routing / 許容性保証付き単一 GEMV ルーティング)**: Center-Radius BBox parents guarantee `0` upper-bound violations across `1,206,800` real pairs (`0.82 ms` CPU, `24.49x` faster than scalar min-max).
- **Invariant I4 (24-Layer Selective State Coherence / 全 24 層整合再実体化)**: Only the selected `K <= 6` pages (`~700` tokens `<= T_keep`) are rematerialized through all 18 DeltaNet and 6 Full-Attention layers.

---

## 2. System Topology & Dataflow / システム構造とデータフロー

```mermaid
flowchart TB
    IN["Input Context & Query (x_1..T)"] --> PRE

    subgraph TRUNK["Frozen Trunk (Qwen/Qwen3.5-2B) + 12.54M H-L2C Adapter"]
        PRE["Stage 0 · Prelude [Layers 0..11]<br/>9 DeltaNet + 3 Full-Attn → h_11, q_768"]
        CORE["Stage 1 · Looped Core [Layers 12..19], R ∈ {1, 2}<br/>t=0: Frozen Pass (Writes Shared KV & DeltaNet State)<br/>t=1: OrthoInj + 34-Gate Pass-Gated LoRA (Read-Only States)"]
        DAG["Layer #19 Post-Mixer · CrossAttn_DAG (4Q/2KV)<br/>Ghost-Free Early Exit (Skips Coda 20..23 & lm_head)"]
        CODA["Stage 2–3 · Coda [Layers 20..23] + lm_head<br/>+ PLSS &lt;PTR_ID_k&gt; Entity Canonicalizer"]
    end

    subgraph HBM["Tier-1 · GPU HBM O(1) Memory Engine (FastContiguousKIVICache)"]
        KIVI["6 Full-Attn Layers · Contiguous 5D Tensor [B, H_kv, N_p, P, D]<br/>[16 Sinks BF16 | Smooth P=64 KIVI INT8/INT4 | 128 Tail BF16]"]
        DEL["18 Gated DeltaNet Layers · Constant-Size States<br/>FP32 Conv1D (width 4) + FP32 (19.69 MiB) / BF16 (10.69 MiB)"]
    end

    subgraph DRAM["Tier-2 · Pinned CPU DRAM Sub-DAG Store & Tier-3 WAL"]
        CR["Center-Radius BBox Parents (3,017)<br/>CR = [c_P, r_P] → 1-GEMV Upper Bound"]
        LEX["Aligned 12,065-Chunk Store + CPU BM25<br/>RRF Fusion + Question-First 2-Hop → M_DAG (128 slots)"]
        WAL["Tier-3 · Append-Only WAL (upserts_wal.jsonl)<br/>Crash-Safe Online Knowledge Upserts"]
    end

    PRE --> CORE
    PRE -->|"q_768"| CR
    CR --> LEX
    LEX <--> WAL
    LEX -->|"Top-15 Parents + 60 Children (<=192 KiB)"| DAG
    CORE --> DAG
    DAG -->|"Selected K<=6 Pages (~700 tok) → Full 24L Rematerialization"| PRE
    CORE <--> KIVI
    CORE <--> DEL
    CORE -->|"Final Generation Pass"| CODA
```

---

## 3. Component Ontology & Module Map / 構成要素オントロジーとモジュール対応

| Tier / 階層 | Module / モジュール | Implementation Path / 実装パス | Responsibility & Contract / 責務およびハードウェア契約 |
| --- | --- | --- | --- |
| **Backbone & Adapter** | `Qwen3_5Backbone`, `SubDAGLoopModel` | `hl2c-adapter-v2.0.4/hl2c_adapter/{backbone_pt,adapter_pt}.py` | Frozen `1.88B` `Qwen/Qwen3.5-2B` trunk (`18` DeltaNet + `6` Full-Attn) + `12.54M` adapter (`OrthoInj`, `34`-gate Pass-Gated LoRA excluding `k/v/in_proj_kv/a/b`, `CrossAttn_DAG`, `DualCompressor`). Enforces bit-exact `R=1` kill-switch (`0.0`). |
| **Tier-1 KV (Reference)** | `KIVIHybridKVCache`, `PreRoPEPageEntry` | `hl2c-v2.2/hl2c_v22/kv_cache_v22.py` | Asymmetric KIVI `INT8`/`INT4` (`page_size=64`, `residual_len=128`, `n_sink=16`), Pre-RoPE CPU page offload, and `apply_fair_sdpa_and_prerope_patch` (disables Hopper dense-mask `CUDNN_ATTENTION` cliff above `kv_len=4096`). |
| **Tier-1 Fast KV & State** | `FastContiguousKIVICache`, `apply_deltanet_state_patch` | `hl2c-v2.2/hl2c_v22/kv_cache_v22_fast.py` | Zero-loop contiguous 5D paged tensor `[B, H_kv, N_p, P, D]` eliminating Python per-block dequantization; `BF16`/`FP16` DeltaNet recurrent-state storage (`2x` compression); `freeze_deltanet_state` causal ablation hook. |
| **Tier-2 Sub-DAG Router** | `CenterRadiusParentIndex`, `SubDAGv22Router`, `PLSSConcisePostprocessor` | `hl2c-v2.2/hl2c_v22/subdag_v22.py` | Exact `12,065`-chunk aligned Ext-3K loader (`approx_chars=1600`), single-GEMV Center-Radius BBox scoring, Ghost-Free Early-Exit at Layer `#19` (dropping `W_V`/`W_O` and Coda `20..23`), Question-First Hop-2 packing (`0%` truncation), and PLSS `<PTR_ID_k>` locking. |
| **Adaptive Hop (CPU)** | `AdaptiveHopRouter` | `prototypes/v22_adaptive_hop/adaptive_hop_router.py` | Corpus-scale-normalized `log(1 + N_docs)` epistemic gate regulating Hop-2 triggers across 600x corpus growth (`20` vs. `12,000` pages). |
| **Verification & Kaggle** | Automated CPU & `T4 x2` Suites | `hl2c-v2.2/tests/run_all_tests.py`, `hl2c-v2.2/kaggle/kaggle_t4_cal_suite.py` | 4-suite CPU invariant harness (`$0` GPU, `~19 s`) + self-contained Kaggle `T4 x2` (FP16) runner for remaining IEEE CAL checks. |

---

## 4. Key Mathematical Formulations / 主要数式定式化

### 4.1. Identity-Anchored Orthogonal Residual Injection (`OrthoInj`) / 直交残差注入
For Core iteration $$t \ge 1$$, the recycled hidden state $$h^{(t)}$$ is projected orthogonal to the frozen Prelude anchor $$h_{11}$$ with Parcae-parameterized channel decay $$\lambda = \text{softplus}(\Delta) \odot \alpha$$:

$$\tilde{h}^{(t)} = h_{11} + \alpha_{\text{inj}} \cdot \lambda \odot \left(h^{(t)} - \frac{\langle h^{(t)}, h_{11}\rangle}{\|h_{11}\|_2^2 + \varepsilon} h_{11}\right).$$

When $$R = 1$$ and $$M_{\text{DAG}} = \emptyset$$, `OrthoInj`, all 34 Pass-Gated LoRA branches ($$\gamma_{t=0} \equiv 0$$), and `CrossAttn_DAG` are bypassed identically ($$\max|\Delta \text{logits}| = 0.0$$).

### 4.2. Asymmetric KIVI Quantization (`page_size = 64`, `residual_len = 128`) / 非対称 KIVI 量子化
For each evicted-to-quantized page $$K_p, V_p \in \mathbb{R}^{B \times H_{kv} \times P \times d_h}$$ at bit-width $$b \in \{4, 8\}$$, $$q_{\max} = 2^b - 1$$:
- **Keys (Per-Channel across page tokens $$P$$ / キー：チャネル単位量子化)**:

$$s^K_{c} = \frac{\max_t K_{t,c} - \min_t K_{t,c}}{q_{\max}}, \qquad \hat{K}_{t,c} = \text{round}\!\left(\frac{K_{t,c} - \min_t K_{t,c}}{s^K_c}\right).$$

- **Values (Per-Token across head channels $$d_h$$ / バリュー：トークン単位量子化)**:

$$s^V_{t} = \frac{\max_c V_{t,c} - \min_c V_{t,c}}{q_{\max}}, \qquad \hat{V}_{t,c} = \text{round}\!\left(\frac{V_{t,c} - \min_c V_{t,c}}{s^V_t}\right).$$

The leading `n_sink = 16` tokens and trailing `residual_len = 128` tokens remain in exact BF16/FP16.

### 4.3. Center-Radius Bounding-Box Admissibility Theorem / バウンディングボックス許容性定理
Given parent $$P$$ containing normalized child embeddings $$\{k_c\}_{c \in P} \subset \mathbb{R}^{d}$$, define $$k_{\min,j} = \min_{c \in P} k_{c,j}$$, $$k_{\max,j} = \max_{c \in P} k_{c,j}$$, center $$c_P = \frac{1}{2}(k_{\max} + k_{\min})$$, and non-negative radius $$r_P = \frac{1}{2}(k_{\max} - k_{\min}) \ge 0$$. Then for every query $$q \in \mathbb{R}^d$$:

$$U(q, P) = \sum_{j=1}^d \max(q_j k_{\min,j},\; q_j k_{\max,j}) \equiv \langle q, c_P \rangle + \langle |q|, r_P \rangle = \begin{bmatrix} c_P & r_P \end{bmatrix} \begin{bmatrix} q \\ |q| \end{bmatrix} \ge \max_{c \in P} \langle q, k_c \rangle.$$

Algebraic linearization converts non-linear bounding-box scoring into **one contiguous BLAS/GPU GEMV** (`24.49x` CPU speedup at `0.82 ms`, `0` violations across `1,206,800` pairs, parent `Recall@4`: `39.75% -> 82.75%`, `Recall@15`: `63.50% -> 93.25%`).

---

## 5. Verified Hardware Performance Summary / 実機性能検証結果

### 5.1. Multi-Batch `16K` Scaling (`B = 32`, NVIDIA L4 24 GB)
| Configuration | GPU KV (`B=32`) | Peak VRAM (`B=32`) | Step Latency | Throughput | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Stock Full-KV (R=1)` | `6,149.2 MiB` | `15,488.4 MiB` | `335.63 ms` | `95.3 tok/s` | `1.00x` |
| `H-L2C v2.2 KIVI-INT8 1K (R=2)` | **`226.9 MiB`** (`27.1x`) | `10,800.3 MiB` | `89.41 ms` | **`357.9 tok/s`** | **`3.76x`** |
| `H-L2C v2.2 KIVI-INT8 1K (R=1)` | **`226.9 MiB`** (`27.1x`) | **`7,490.9 MiB`** (`2.07x`) | **`73.13 ms`** | **`437.6 tok/s`** | **`4.59x`** |

### 5.2. WikiText-2 Evicted `1K` (`12,288` Tokens) & MuSiQue Dev (`T_keep = 1024`)
| Benchmark / 評価タスク | Baseline / 比較対象 | H-L2C v2.2 Result / 実測値 | Relative Gain / 改善幅 |
| --- | --- | --- | --- |
| `WikiText-2 Evicted 1K` (PPL / KV) | `Stock Evict-1K`: `9.9059` (`12.00 MiB`) | `KIVI-INT8`: **`8.9413`** (`7.32 MiB`) · `KIVI-INT4`: **`8.9992`** (`4.88 MiB`) | Zero PPL drift (`INT8`), `15.05x–27.27x` KV shrink vs `32K` |
| `MuSiQue DocMem Pure 2-Hop` (`n=60`) | `v2.1`: `16.56%` F1 / `257.4 ms` | **`34.83%` F1 / `28.33%` EM / `193.9 ms`** | **`2.10x` F1** (`81.1%` of `O(N)` Full-KV `42.96%` ceiling) |
| `MuSiQue Ext-3K Aligned 12,065` (`n=60`) | `v2.1`: `13.33%` EM / `12.36%` F1 / `464.9 ms` | **`21.67%` EM / `28.06%` F1 / `88.33%` Any / `262.2 ms`** | **`2.27x` F1**, `+8.34 pp` EM, **`1.77x` faster routing** |
| `Direct Pre-RoPE KV Paging` (`n=30`) | `Sub-DAG OFF`: `0.00%` EM / `6.59%` F1 | `16.67%` EM / `24.06%` F1 | Leaves `+11.66 pp` EM / `+10.77 pp` F1 gap vs. 24L rematerialization |

---

## 6. Provenance & Anti-Citation-Chunking Attribution / 先行研究の帰属と新規性境界

Every building block is attributed strictly by technical function (full 37-entry BibTeX in [`docs/references.bib`](docs/references.bib) and Table 3 of [`docs/HL2C_v22_RFC_Specification.pdf`](docs/HL2C_v22_RFC_Specification.pdf)):

| Component / 構成要素 | Attribution Class / 区分 | Exact Lineage / 帰属文献・由来 | H-L2C v2.2 Novelty Boundary / 本研究との明確な境界 |
| --- | --- | --- | --- |
| Prelude–Core–Coda, 34-Gate Pass-Gated LoRA, `CrossAttn_DAG`, PLSS `<PTR_ID_k>` | **Author Original** | Author's H-L2C v2.0.3–v2.2 & U-NSCA §14.1 designs on `Qwen3.5-2B` / Gated DeltaNet (Yang et al., ICLR 2025), built with LoRA (Hu et al., ICLR 2022), GQA (Ainslie et al., EMNLP 2023), RoPE (Su et al., 2024), FA2 (Dao, ICLR 2024), AdamW, `OrthoInj` (Huang et al., `arXiv:2610.06833`), and Parcae (`arXiv:2604.15259`) | Post-hoc `0.67%` adapter on a `100%`-frozen hybrid backbone locking `O(1)` memory in *both* loop depth `R` and context length `T` with bit-exact `R=1` kill-switch. |
| Tier-2 Hashing, Lexical Search & RRF | **Derived Retrieval Stack** | SimHash (Charikar, STOC 2002), SpecTemp (SIGIR 2026), InfoNCE (van den Oord et al., 2018), AVX2 `VPSHUFB`/`VPSADBW` popcount (Muła et al., 2018), Okapi BM25 (Robertson & Zaragoza, 2009), RRF (Cormack et al., SIGIR 2009) | Integrates `34.7 us` AVX2 LSH + `0.50 ms` CPU BM25 with neural `CrossAttn_DAG` pointers at `0 B` GPU VRAM. |
| Asymmetric KV Quantization & Sinks | **Derived SOTA Block** | KIVI (Liu et al., ICML 2024); Attention Sinks from StreamingLLM (Xiao et al., ICLR 2024) | **Not claimed as novel quantization.** Embedded inside contiguous 5D paged HBM engine preserving absolute RoPE. |
| Center-Radius BBox Parent Index | **Adapted Reformulation** | Min-max page bounding boxes from Quest (Tang et al., ICML 2024) & ArkVale (Chen et al., NeurIPS 2024) | Linearized into one BLAS/GPU GEMV `[c_P, r_P] @ [q, |q|]` over a 2-level semantic Sub-DAG (`24.49x` CPU speedup). |
| Pre-RoPE CPU Offloading | **Derived Mechanism** | ShadowKV (Sun et al., ICML 2025) + author's U-NSCA Paradox 1 RoPE analysis | Used as an architectural diagnostic comparator isolating KV-only swapping on `3:1` hybrid backbones. |
| Late-2026 Looped & Hybrid Memory Works | **Concurrent Literature** | Looped KV: BeNice! (`arXiv:2610.31633`), Dory1.0-4B (`arXiv:2611.03998`), Leng et al. (`arXiv:2611.13378`), TALA (`arXiv:2611.39694`), H-LPT (`arXiv:2610.02383`); Hybrid Memory: Shin (`arXiv:2611.38968`), Asymmetric Virtual Paging (`arXiv:2605.22416`) | Pre-trained looped models retain `O(T)` KV growth; concurrent 2026 hybrid memory works maintain `O(N)` GPU residency without `O(1)` eviction or Sub-DAG selective 24-layer rematerialization. |

---

## 7. Pending Ablations & Verification Commands / 未検証課題と検証コマンド

```bash
# 1. Execute all 4 CPU verification suites ($0 GPU, ~19s)
python3 hl2c-v2.2/tests/run_all_tests.py

# 2. Execute pending IEEE CAL GPU ablations on free Kaggle T4 x2 (GSM8K/MATH-500, Matched Causal 3:1, B=1 4K + DMA)
python3 hl2c-v2.2/kaggle/kaggle_t4_cal_suite.py --work-dir . --out-json hl2c_v22_t4_cal_results.json
```

For the complete 10-section LaTeX/PDF architectural monograph (including all algorithms, proofs, forensic session chronicle, design rationale, and IEEE CAL submission checklist), open [`docs/HL2C_v22_RFC_Specification.pdf`](docs/HL2C_v22_RFC_Specification.pdf).
