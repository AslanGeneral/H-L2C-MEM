<<<<<<< HEAD
# H-L2C v2.2 — O(1) Hierarchical Loop-to-Cache & Hybrid 3:1 Memory System for Qwen3.5-2B

**H-L2C v2.2** is a PyTorch inference, KV-cache compression, and Sub-DAG selective rematerialization system tailored for **Hybrid 3:1 (18 Gated DeltaNet + 6 Full-Attention)** language models (`Qwen/Qwen3.5-2B`).

This repository contains the complete, self-contained core runtime, pre-trained FP16 adapter weights (`adapter_v204_fp16.pt`, 25.1 MB), external corpus LSH index, drop-in Hybrid 3:1 implementations of **SnapKV, H2O, Quest, and ArkVale**, CPU & multi-GPU test/benchmark suites (with explicit hardware labels), Kaggle `GPU T4 x2` runners, and verified reference reports from physical **NVIDIA Tesla T4 (`sm_75`)** and **NVIDIA L4 (`sm_89`)** silicon.

> **Base Model Weights (`Qwen/Qwen3.5-2B`, ~4.5 GB)**: Not bundled inside this GitHub archive due to GitHub's 100 MB file limit. Every quickstart and benchmark script automatically downloads `Qwen/Qwen3.5-2B` from Hugging Face on first run (or reads a local `--model-dir`). Every file inside this release is strictly under 31 MB.

---

## Documentation Index

| Document | Audience & Purpose |
| --- | --- |
| [`FILE_GUIDE.md`](FILE_GUIDE.md) | **Complete Vietnamese + technical manual** explaining every directory, every file's function, exact CLI commands, and required hardware (`CPU` vs `T4 15GB` vs `L4/3090/4090 24GB` vs `A100/H100 80GB`). |
| [`docs/ATTACHING_ADAPTER_AND_KAGGLE.md`](docs/ATTACHING_ADAPTER_AND_KAGGLE.md) | Step-by-step guide to attaching `adapter_v204_fp16.pt` to `Qwen/Qwen3.5-2B`, running `SnapKV / H2O / Quest / ArkVale`, pushing to GitHub, and running on Kaggle `GPU T4 x2`. |
| [`results/t4_sm75/hl2c_v22_t4_sm75_live_report.md`](results/t4_sm75/hl2c_v22_t4_sm75_live_report.md) | Verified **Physical Tesla T4 (`sm_75`, 14.9 GiB, Native FP16)** systems, OOM cliff, and `chunk_size=128` report + figure. |
| [`results/l4_sm89/hl2c_v22_l4_cal_report.md`](results/l4_sm89/hl2c_v22_l4_cal_report.md) | Verified **NVIDIA L4 (`sm_89`, 24 GB, BF16)** accuracy, causal Hybrid 3:1 ablation, reasoning, RULER-Core, and microarchitecture report + figures. |

---

## Quickstart (3 Minutes)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Verify everything on CPU (`$0 GPU`, ~25 seconds)
```bash
python3 hl2c-v2.2/tests/run_all_tests.py
python3 examples/attach_adapter_to_qwen35.py --tiny-cpu
```
This runs all **6 CPU verification suites** (KIVI INT8/INT4, Sub-DAG invariants, forensic BBox admissibility on 3,017 real parents, Turing `sm_75` WY DeltaNet + SDPA fallback, drop-in `SnapKV / H2O / Quest / ArkVale` parity tests, and end-to-end tiny-model adapter attachment).

### 3. Attach the trained H-L2C adapter to real `Qwen/Qwen3.5-2B` (GPU)
```bash
# H-L2C v2.2 (R=2, FastContiguousKIVI INT8, O(1) T_keep=1024, chunk_size=128 for 15-16 GB GPUs)
python3 examples/attach_adapter_to_qwen35.py \
  --mode hl2c_r2 --t-keep 1024 --kv-bits 8 --deltanet-dtype fp32 --chunk-size 128

# Bit-exact Stock Qwen3.5-2B kill-switch (R=1)
python3 examples/attach_adapter_to_qwen35.py --mode stock_r1

# External Hybrid 3:1 KV baselines on the exact same loaded model
python3 examples/attach_adapter_to_qwen35.py --mode snapkv  --t-keep 1024
python3 examples/attach_adapter_to_qwen35.py --mode h2o     --t-keep 1024
python3 examples/attach_adapter_to_qwen35.py --mode quest   --t-keep 1024
python3 examples/attach_adapter_to_qwen35.py --mode arkvale --t-keep 1024
```

---

## Hardware Compatibility Matrix

| Hardware Class | Examples | Default Precision | Recommended Prefill `--chunk-size` | What You Can Run |
| --- | --- | --- | :---: | --- |
| **CPU Only** | Any x86_64/ARM64 laptop, CI runner | `float32` | `64` | All unit tests in `hl2c-v2.2/tests/`, `hl2c-adapter-v2.0.4/tests/`, and `examples/attach_adapter_to_qwen35.py --tiny-cpu`. |
| **Turing 15–16 GB (`sm_75`)** | Kaggle `GPU T4 x2`, Colab T4, RTX 2080 Ti | **Native `float16`** (PyTorch 2.11 BF16 emulation trap fixed!) | **`128`** (saves 5.23 GiB VRAM at `B=32` `R=2`) | Full T4 systems/OOM cliff, SOTA baselines (`run_sota_baselines_t4.py`), and full 10.5h dual-T4 IEEE CAL suite (`run_t4x2_cal_master.py`). |
| **Ampere / Ada 24 GB (`sm_80–89`)** | NVIDIA L4, RTX 3090, RTX 4090, A10G | **Native `bfloat16`** | `512` (or `128` for `B>=64`) | Full single-GPU suite (`run_l4_ieee_cal_suite.py`), MuSiQue causal ablation, GSM8K/MATH-500, RULER 4K–32K, WikiText-2. |
| **Datacenter 80 GB (`sm_80 / sm_90`)** | NVIDIA A100 80GB, H100 80GB | **Native `bfloat16`** + FlashAttention-2 | `512` | All evaluation suites + Stage A / Stage B adapter training (`hl2c-adapter-v2.0.4/scripts/train_stage_a.py`, `train_stage_b.py`). |

---

## Verified Reference Results (Per-GPU Separated)

### 1. Physical Kaggle Tesla T4 (`sm_75`, 14,911.7 MiB VRAM, Native FP16)

| Variant (16K Context Serving on T4 14.9 GiB) | Loops (`R`) | Prefill Chunk | Max Stable Batch `B` | OOM Batch | Peak Throughput (tok/s) | Peak VRAM at Max `B` (MiB) |
| --- | :---: | :---: | :---: | :---: | ---: | ---: |
| `Stock FP16 Full-16K` (`O(N)`) | 1 | 512 | `16` | `24` | `52.26` | `9,508.4` |
| `Stock KIVI-INT8 Full-16K` (`O(N)`) | 1 | 512 | `16` | `24` | `32.88` | `8,560.2` |
| `Stock FP16 Evict-1K` (`O(1)`) | 1 | 512 | `64` | `>64` | `430.37` | `14,035.3` |
| `Stock KIVI-INT8 Evict-1K` (`O(1)`) | 1 | 512 | `64` | `>64` | `362.16` | `13,588.6` |
| `H-L2C KIVI-INT8 1K FP32-DN` (`O(1)`) | 2 | 512 | `32` | `48` | `258.50` (`257.98` @ direct 16K) | `11,932.5` |
| `H-L2C KIVI-INT8 1K FP16-DN` (`O(1)`) | 2 | 512 | `32` | `48` | `187.02` (`187.86` @ direct 16K) | `11,659.5` |
| **`H-L2C KIVI-INT8 1K FP32-DN` (`O(1)`, micro-chunk)** | **2** | **`128`** | **`48`** | `64` | **`282.06` (`5.40x` vs Stock Full-16K)** | **`8,053.5`** (`6,576.5` @ `B=32`) |

![Physical Tesla T4 systems cliff](results/t4_sm75/hl2c_v22_t4_sm75_systems_cliff.png)

### 2. NVIDIA L4 (`sm_89`, 24 GB, Native BF16) — Causal Hybrid 3:1 Memory Law & Reasoning

| Benchmark (`Qwen/Qwen3.5-2B`, L4 `sm_89`) | Stock Full-KV (`O(N)`) | StreamingLLM Evict-1K | KIVI-INT8 Evict-1K Only | KV-Swap-Only (`Arm A0`, `S=0`) | KV-Swap-Only (`Arm A`, `S_ev`) | BM25-Only + 24L Remat (`Arm C`) | **H-L2C v2.2 Deployed (`T_keep=1024`)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MuSiQue Dev (`n=100`, EM% / F1%)** | `25.0 / 29.41` | `1.0 / 6.54` | `1.0 / 6.75` | `6.0 / 16.46` (`p=0.0225` vs Arm B `15.0`) | `13.0 / 20.28` (`p=0.625`) | `13.0 / 21.59` | **`20.0 / 26.46`** (`80%` EM / `90%` F1 of `O(N)`) |
| **GSM8K (`n=100`, Exact%)** | `67.0` | — | `67.0` (`R=2` KIVI-8) | — | — | — | **`67.0`** (`p=1.0` vs BF16 `68.0`) |
| **MATH-500 (`n=100`, Exact%)** | `30.0` | — | — | — | — | — | **`53.0`** (`+23.0 pp`, `p=0.000117` vs Stock) |
| **RULER-Core 32K (`n=10/task`, Overall%)** | `65.25` | `4.00` | — | — | — | — | **`25.50`** (`6.38x` vs StreamingLLM; `QA_MultiDoc` `10.0%` via Sub-DAG 1K vs `0.0%`) |

![L4 causal ablation, reasoning, and RULER-Core](results/l4_sm89/hl2c_v22_l4_causal_reasoning_ruler.png)

---

## Citation & License Notes
- Base model weights (`Qwen/Qwen3.5-2B`) are subject to their upstream Apache-2.0 license on Hugging Face.
- Full technical RFC specification and bibliography live in `hl2c-v2.2/docs/HL2C_v22_RFC_Specification.pdf` and `hl2c-v2.2/docs/references.bib`.
=======
# EightParallel-Looped
>>>>>>> 0907f2ce22b54c7c159cad6caff2dfff9e3b6770
