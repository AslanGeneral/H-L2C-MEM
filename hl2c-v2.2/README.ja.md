# H-L2C v2.2 (`H-L2C-Mem`) — 日本語技術概要・再現ガイド

**3:1 ハイブリッド線形・全注意 LLM 向け 厳密 $O(1)$ 階層型 GPU–DRAM KV キャッシュおよび Sub-DAG 選択的再実体化アーキテクチャ**

[![Language](https://img.shields.io/badge/Language-%E6%97%A5%E6%9C%AC%E8%AA%9E%20%7C%20English-1e3a8a)](README.md)
[![Backbone](https://img.shields.io/badge/Backbone-Qwen%2FQwen3.5--2B-0f766e)](ARCHITECTURE.md)
[![Adapter](https://img.shields.io/badge/Adapter-12.54M%20%E3%83%91%E3%83%A9%E3%83%A1%E3%83%BC%E3%82%BF%20(0.67%25)-2563eb)](ARCHITECTURE.md)
[![Tests](https://img.shields.io/badge/CPU%E6%A4%9C%E8%A8%BC-4%2F4%20%E3%82%B9%E3%82%A4%E3%83%BC%E3%83%88%E5%90%88%E6%A0%BC-16a34a)](tests/run_all_tests.py)
[![RFC Spec](https://img.shields.io/badge/RFC%E4%BB%95%E6%A7%98%E6%9B%B8-PDF%2015%E9%A0%81%20%7C%2037%E6%96%87%E7%8C%AE-d97706)](docs/HL2C_v22_RFC_Specification.pdf)

[English / バイリンガル版 (`README.md`)](README.md) | **日本語版 (`README.ja.md`)** | [アーキテクチャ仕様書 (`ARCHITECTURE.md`)](ARCHITECTURE.md) | [RFC 仕様書 PDF (`15頁・37文献`)](docs/HL2C_v22_RFC_Specification.pdf)

---

[1. 研究背景と概要](#1-研究背景と概要) · [2. 主要実測結果](#2-主要実測結果nvidia-l4-24-gb-追加再学習なし) · [3. システム構成図](#3-システム構成図) · [4. 動作環境と再現手順](#4-動作環境と再現手順) · [5. 既知の制約・未検証課題](#5-既知の制約と今後の検証課題) · [6. AI支援利用の開示・引用](#6-ai支援ツールの利用開示および引用)

---

> [!IMPORTANT]
> 本ドキュメントは **H-L2C v2.2 (`H-L2C-Mem`)** の日本語学術研究室向け技術リファレンスです。掲載されたすべての NVIDIA L4 (24 GB) 実験値は、凍結バックボーン `Qwen/Qwen3.5-2B` および学習済み `stage_b_v3` アダプタ（`12,535,077` パラメータ、`25.109 MB` FP16）に対する**追加再学習なし（Zero Retraining）**での実測値に基づいています。

---

## 1. 研究背景と概要

近年の長文脈大規模言語モデル（`Qwen3.5`, `Kimi-Linear`, `Nemotron-3` 等）では、**Gated DeltaNet 等の線形再帰層（75%）**と **Full Softmax Attention 層（25%）**を 3:1 の比率で混在させたハイブリッド構造が主流になりつつあります。しかしながら、24 GB クラスの単一 GPU（NVIDIA L4 等）上で高並列バッチ（`B = 32`, 文脈長 `16K–32K`）をサービングする場合、次の 2 つの深刻な課題が同時に顕在化します。

1. **HBM 容量・帯域幅の飽和**：Full-Attention が全 24 層中 6 層のみであっても、`B = 32, 16K` における BF16 Full-KV は `6,149.2 MiB` に膨張し、実効推論スループットが `95.3 tok/s` まで落ち込みます。
2. **ハイブリッド 3:1 構造特有の記憶回復の非対称性**：GPU KV ウィンドウを厳密 $O(1)$（`T_keep = 1024`）に制限すると、マルチホップ事実 QA（`MuSiQue Dev`）の完全一致率（EM）は `41.67%` から `0.00%` へ崩壊します。さらに、Full-Attention 層の KV ページのみを CPU DRAM から直接スワップインする **Pre-RoPE KV ページング**では全層の 25%（6 層）しか復元されず、残る 75%（18 層）の Gated DeltaNet 再帰状態が古い状態のまま取り残されます。

**H-L2C v2.2 (`H-L2C-Mem`)** は、これら 2 課題を協調設計によって解決する階層型メモリシステムです。

- **Tier-1 GPU HBM（厳密 $O(1)$ 圧縮ウィンドウ）**：`page_size = 64` による平滑ページ退避（従来の `w_chunk = 512` 退避崖を解消）、連続 5 次元テンソル化された非対称 **KIVI 量子化**（Key チャネル単位・Value トークン単位、`INT8`/`INT4`、先頭 16 Sink + 末尾 128 トークン BF16 保持）、および DeltaNet 再帰状態の半精度化（`19.69 -> 10.69 MiB/seq`）。
- **Tier-2 CPU DRAM（階層的 Sub-DAG ページストア）**：厳密整列済み `12,065` チャンクに対する単一 BLAS/GPU GEMV **Center-Radius バウンディングボックス親索引**（`[c_P, r_P] @ [q, |q|]`、CPU `0.82 ms`、実データ `120.68 万` ペアで許容性違反 0 件）、Layer `#19` 直後で Coda 4 層と `lm_head` をスキップする **Ghost-Free Early-Exit**、質問先頭配置型 **Question-First 2-Hop** パッキング、および **PLSS `<PTR_ID_k>`** エンティティ固定機構。
- **選択的全 24 層再実体化**：選出された上位 `K <= 6` ページ（約 `700–800` トークン、`<= T_keep`）のみを全 24 層へ再入力することで、Full-Attention 6 層と Gated DeltaNet 18 層を整合的に再構築します。

---

## 2. 主要実測結果（NVIDIA L4 24 GB・追加再学習なし）

### 2.1. マルチバッチ `16K` スケーリング（`B = 32`）

| 構成 | GPU Full-Attn KV (`B=32`) | ピーク VRAM (`B=32`) | ステップ遅延 | 総スループット | Stock 比高速化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Stock Full-KV (R=1)` | `6,149.2 MiB` | `15,488.4 MiB` | `335.63 ms` | `95.3 tok/s` | `1.00x` |
| **`H-L2C v2.2 KIVI-INT8 1K (R=2)`** | **`226.9 MiB`** (`27.1x` 削減) | `10,800.3 MiB` | `89.41 ms` | **`357.9 tok/s`** | **`3.76x`** |
| **`H-L2C v2.2 KIVI-INT8 1K (R=1)`** | **`226.9 MiB`** (`27.1x` 削減) | **`7,490.9 MiB`** (`2.07x` 削減) | **`73.13 ms`** | **`437.6 tok/s`** | **`4.59x`** |

### 2.2. 長文脈言語モデル品質（`WikiText-2` 連続 `12,288` トークン、Evicted `1K`）

| 手法 | Full-Attn KV (`1K` / `4K`) | GPU 総状態量 (`1K` / `4K`) | WikiText-2 PPL | BF16 比劣化 |
| --- | ---: | ---: | ---: | ---: |
| `Stock Full-KV O(N)` (`32K` 参考値) | `384.26 MiB` (`32K`) | `403.95 MiB` (`32K`) | `10.5574` | — |
| `Stock Evict-1K BF16 (w=512)` | `12.00` / `48.26 MiB` | `31.69` / `67.95 MiB` | `9.9059` | — |
| `H-L2C v2.2 Smooth-64 BF16` | `12.00` / `47.51 MiB` | `31.69` / `67.20 MiB` | `8.9456` | `0.00%` |
| **`H-L2C v2.2 Smooth-64 KIVI-INT8`** | **`7.32` / `25.53 MiB`** (`32K` 比 `15.05x`) | **`27.00` / `45.21 MiB`** | **`8.9413`** | **`-0.05%`（無劣化）** |
| **`H-L2C v2.2 Smooth-64 KIVI-INT4`** | **`4.88` / `14.09 MiB`** (`32K` 比 `27.27x`) | **`24.57` / `33.78 MiB`** | **`8.9992`** | **`+0.60%`** |

### 2.3. マルチホップ事実 QA 回復（`MuSiQue Dev`, 厳密 `T_keep = 1024`）

| 手法 | 評価数 `n` | EM (%) | Token F1 (%) | Any-Support (%) | All-Hops (%) | ルーティング時間 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Stock Full-KV O(N)`（理論上限） | `60` | `41.67` | `42.96` | — | — | — |
| `Sub-DAG OFF`（Evicted `1K` 崩壊） | `60` | `0.00` | `6.59` | — | — | `0.0 ms` |
| `v2.1 DocMem Pure 1-Hop`（旧版） | `60` | `33.33` | `18.27` | `83.33` | `46.67` | `114.8 ms` |
| **`v2.2 DocMem Pure 2-Hop`（質問先頭＋早期終了＋PLSS）** | `60` | **`28.33`** | **`34.83`** (`2.10x`) | `80.00` | `35.00` | **`193.9 ms`** |
| `v2.1 Ext-3K Hybrid 2-Hop`（旧版・ID不整合） | `60` | `13.33` | `12.36` | `61.67` | `26.67` | `464.9 ms` |
| **`v2.2 Ext-3K Aligned 12,065 + BBox + PLSS`** | `60` | **`21.67`** (`+8.34 pp`) | **`28.06`** (`2.27x`) | **`88.33`** (`+26.7 pp`) | **`38.33`** (`+11.7 pp`) | **`262.2 ms`** (`1.77x` 高速化) |
| `v2.2 Direct Pre-RoPE KV ページング`（再プリフィルなし） | `30` | `16.67` | `24.06` | — | — | *(直接スワップ)* |

---

## 3. システム構成図

```mermaid
flowchart LR
    Q["入力クエリ / 長文ストリーム"] --> P["Stage 0: Prelude (0..11層)<br/>DeltaNet×9 + Full-Attn×3"]
    P -->|"検索キー q_768"| DRAM["Tier-2: CPU DRAM Sub-DAG<br/>BBox 1-GEMV (3,017親) + BM25 (12,065頁)"]
    DRAM -->|"M_DAG (128枠, <=192 KiB)"| C["Stage 1: Looped Core (12..19層)<br/>OrthoInj + 34-Gate LoRA + CrossAttn_DAG"]
    P -->|"アンカー h_11"| C
    C -->|"Ghost-Free Early-Exit (#19)<br/>選出 K<=6 頁 (~700 tok)"| REM["選択的全24層再実体化<br/>(DeltaNet 18層 + Full-Attn 6層を整合更新)"]
    REM --> HBM["Tier-1: GPU HBM O(1) エンジン<br/>FastContiguousKIVICache (INT8/INT4) + DeltaNet状態"]
    HBM --> OUT["Stage 2–3: Coda (20..23層) + PLSS &lt;PTR_ID_k&gt; 出力"]
```

---

## 4. 動作環境と再現手順

### 4.1. 推奨環境

- Python `3.10+`, PyTorch `2.11.0+cu128`, `transformers==5.23.0`, `safetensors`, `numpy`, `scipy`
- バックボーン：`Qwen/Qwen3.5-2B`（推論時に Hugging Face Hub から自動ダウンロード；`visual.*` および `mtp.*` は自動除外）
- 凍結アダプタ重み：`hl2c-adapter-v2.0.4/artifacts/production_release/adapter_v204_fp16.pt`（`25.109 MB`、アーカイブ同梱）

### 4.2. CPU 上での自動検証スイート実行（GPU 不要・無料）

```bash
python3 hl2c-v2.2/tests/run_all_tests.py
```

全 4 スイート（`test_v22_cpu.py`, `test_v22_fast_cpu.py`, `test_forensic_invariants.py`, `kaggle_t4_cal_suite.py --cpu-smoke`）が約 19 秒で自動検証されます。

### 4.3. 無料 Kaggle `T4 x2` 上での IEEE CAL 残余アブレーション実行

```bash
pip -q install transformers==5.23.0 safetensors tqdm huggingface_hub
unzip -q /kaggle/input/hl2c-v22-release/hl2c-v2.2-complete-release.zip -d /kaggle/working/hl2c
python3 /kaggle/working/hl2c/hl2c-v2.2/kaggle/kaggle_t4_cal_suite.py \
    --work-dir /kaggle/working/hl2c \
    --out-json /kaggle/working/hl2c_v22_t4_cal_results.json
```

> [!NOTE]
> **TPU v5e-8 との使い分けについて**：本パッケージの v2.2 推論・KIVI ベンチマークは PyTorch/CUDA 専用であるため **Kaggle `T4 x2`** で実行してください。一方で、将来的なアダプタ再学習（`$0` 計算枠）については、凍結版 `hl2c-adapter-v2.0.4/hl2c_adapter/jax_tpu/qwen35_nnx.py` および `scripts/train_tpu_v5e8.py` に **Kaggle TPU v5e-8 向け Flax NNX/JAX (`deltanet-tpu`) 実装**が既に同梱されています。

---

## 5. 既知の制約と今後の検証課題

> [!WARNING]
> **IEEE Computer Architecture Letters (CAL) 投稿前に完了すべき 3 つの検証ゲート**：
> 1. **KIVI / DeltaNet 半精度化に伴う数学推論精度検証（`GSM8K n=40`, `MATH-500 n=30`）**：先行プレプリント `arXiv:2611.38968` は 8-bit 整数状態量子化による GSM8K 低下（`0.600 -> 0.345`）を報告しており、BF16/FP16 状態保持＋KIVI INT8/INT4 の安全性を実測確認する必要があります。
> 2. **同一ページ条件での因果アブレーション（`n = 60`）**：`freeze_deltanet_state=True`（KV ページのみ復元）対 `False`（全 24 層再実体化）を完全に同一の検索ページ集合上で比較し、75% DeltaNet 未更新による性能差を因果的に確定します。
> 3. **単一バッチ (`B = 1, 4K`) 連続 5D KIVI 高速化および PCIe DMA 実測**：`FastContiguousKIVICache` による `B = 1` デコード遅延改善（旧 Python ループ `144.3 ms/tok` の解消）と実測 Host→GPU DMA 遅延を取得します。

---

## 6. AI支援ツールの利用開示および引用

### IEEE PSPB 運用規定 §8.2.1.D に基づく開示文

> *謝辞：本アーキテクチャの核となる設計思想（Sub-DAG 階層型メモリルーティング、PLSS ゼロコピーエンティティ固定機構、および H-L2C ループ型ハイブリッドメモリ構造）は著者が考案し、実験方法論を主導した。コード実装、自動検証スイートの整備、プロファイリングスクリプト作成、および技術文書の編集補助に AI 支援計算研究環境 Qualia を利用した。すべての実装、数式導出、および実験結果は著者が精査・検証しており、本研究の全責任は著者が負う。*

詳細な数式証明、アルゴリズム擬似コード、37 文献の帰属マトリクス、および IEEE CAL 4 頁投稿構成ガイドは **[`docs/HL2C_v22_RFC_Specification.pdf`](docs/HL2C_v22_RFC_Specification.pdf)** および **[`ARCHITECTURE.md`](ARCHITECTURE.md)** をご参照ください。
