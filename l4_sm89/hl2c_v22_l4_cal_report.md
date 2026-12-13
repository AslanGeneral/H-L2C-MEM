# H-L2C v2.2 (H-L2C-Mem) — NVIDIA L4 (sm_89, is_sm75=False) IEEE CAL Verification Report

> **Comparison Scope**: Strictly **H-L2C v2.2** vs **Stock Qwen/Qwen3.5-2B Full-KV** and direct O(1)/retrieval competitors (`StreamingLLM Evict-1K`, `KIVI-Only INT8`, `True KV-Swap-Only Stale/Zero DeltaNet`, `BM25-Only`). Legacy v2.0.4 and v2.1 runs are excluded.

## 0. Execution Hardware & Precision Environment
- **GPU**: `NVIDIA L4` (Compute `[8, 9]` / `sm_89`, `is_sm75=False`, VRAM `22563.1 MiB`)
- **Primary Suite Dtype / Torch**: `torch.bfloat16` / PyTorch `2.11.0+cu128`
- **SDPA Backend**: `EFFICIENT_ATTENTION(bool_mask)`
- **Startup Finite Check**: `PASS`
- **Hardware Scope Note**: Executed on `NVIDIA L4` (`sm_89`, `is_sm75=False`). These measurements characterize H-L2C v2.2 on this GPU and do **not** constitute live Kaggle Turing T4 x2 (`sm_75`) hardware validation.

### 0.1 Explicit `torch.float16` Numerical-Path Check on `NVIDIA L4` (`sm_89`, `is_sm75=False`)
> Verified under explicit `dtype=torch.float16` on `NVIDIA L4` (`sm_89`, `is_sm75=False`, `SDPA=EFFICIENT_ATTENTION(bool_mask)`). This validates the FP16 arithmetic path without NaN/Inf or clamping, but does not replace live execution on physical Turing `sm_75` T4 hardware.
| Mode | Finite | Max |Logit| | FP16 Clamps | NonFinite | Evicted Tokens |
| --- |:---: | ---: | ---: | ---: | ---: |
| `FP16_Stock_R1` | True | 22.016 | 0 | 0 | 320 |
| `FP16_HL2C_KIVI8_FP32DN_R2` | True | 22.562 | 0 | 0 | 320 |
| `FP16_HL2C_KIVI8_FP16DN_R2` | True | 22.562 | 0 | 0 | 320 |
| `FP16_HL2C_KIVI4_FP32DN_R2` | True | 22.656 | 0 | 0 | 320 |

## 1. Systems & Hardware Roofline (`FastContiguousKIVICache`, PCIe DMA, Scaling, Multi-Batch 16K)
### 1.1 Single-Batch `B=1, 4K` Latency & HBM Bandwidth Roofline
| Variant | KV (MiB) | DeltaNet (MiB) | Prefill (ms) | TPOT (ms) | Decode (tok/s) | HBM BW (GB/s) | Peak Util (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Stock_FullKV_R1` | 48.258 | 19.688 | 606.12 | 53.573 | 18.67 | 71.58 | 23.86% |
| `HL2C_v22_FP16_R2` | 48.258 | 19.688 | 821.41 | 71.932 | 13.9 | 67.15 | 22.38% |
| `HL2C_v22_FastKIVI_INT8_R2` | 25.916 | 19.688 | 888.99 | 75.177 | 13.3 | 63.63 | 21.21% |
| `HL2C_v22_FastKIVI_INT4_R2` | 14.291 | 19.688 | 965.09 | 76.836 | 13.01 | 61.94 | 20.65% |

### 1.2 Pinned-Memory PCIe H2D DMA Latency
| Payload | Size (MiB) | H2D Latency (ms) | Bandwidth (GB/s) |
| --- | ---: | ---: | ---: |
| `4pages_6layers_1.50MiB` | 1.5 | 0.1484 | 10.6 |
| `6pages_6layers_2.25MiB` | 2.25 | 0.2137 | 11.04 |

### 1.3 Multi-Batch `16K` Throughput & VRAM Scaling (OOM Boundary)
| Variant | B | OOM | KV GPU (MiB) | Peak VRAM (MiB) | Step (ms) | Agg Decode (tok/s) |
| --- | ---: |:---: | ---: | ---: | ---: | ---: |
| `Stock_FullKV_R1` | 1 | False | 192.14 | 4017.8 | 50.1 | 20.0 |
| `Stock_FullKV_R1` | 4 | False | 768.56 | 5126.1 | 60.18 | 66.5 |
| `Stock_FullKV_R1` | 8 | False | 1537.12 | 6603.9 | 98.46 | 81.3 |
| `Stock_FullKV_R1` | 16 | False | 3074.25 | 9568.9 | 175.25 | 91.3 |
| `Stock_FullKV_R1` | 24 | False | 4611.38 | 12516.4 | 254.48 | 94.3 |
| `Stock_FullKV_R1` | 32 | True | -1.0 | -1.0 | -1.0 | 0.0 |
| `HL2C_v22_FastKIVI_INT8_1K_R1` | 1 | False | 7.07 | 10436.5 | 52.88 | 18.9 |
| `HL2C_v22_FastKIVI_INT8_1K_R1` | 4 | False | 28.27 | 4107.6 | 52.13 | 76.7 |
| `HL2C_v22_FastKIVI_INT8_1K_R1` | 8 | False | 56.53 | 4594.2 | 53.94 | 148.3 |
| `HL2C_v22_FastKIVI_INT8_1K_R1` | 16 | False | 113.06 | 5569.9 | 55.57 | 287.9 |
| `HL2C_v22_FastKIVI_INT8_1K_R1` | 24 | False | 169.59 | 6516.4 | 56.46 | 425.1 |
| `HL2C_v22_FastKIVI_INT8_1K_R1` | 32 | False | 226.12 | 7493.9 | 73.5 | 435.4 |
| `HL2C_v22_FastKIVI_INT8_1K_R1` | 48 | False | 339.19 | 9404.8 | 113.81 | 421.8 |
| `HL2C_v22_FastKIVI_INT8_1K_R1` | 64 | False | 452.25 | 11326.3 | 147.63 | 433.5 |
| `HL2C_v22_FastKIVI_INT8_1K_R2` | 1 | False | 7.07 | 5376.9 | 72.01 | 13.9 |
| `HL2C_v22_FastKIVI_INT8_1K_R2` | 4 | False | 28.27 | 4521.3 | 71.67 | 55.8 |
| `HL2C_v22_FastKIVI_INT8_1K_R2` | 8 | False | 56.53 | 5422.0 | 72.77 | 109.9 |
| `HL2C_v22_FastKIVI_INT8_1K_R2` | 16 | False | 113.06 | 7223.6 | 73.08 | 218.9 |
| `HL2C_v22_FastKIVI_INT8_1K_R2` | 24 | False | 169.59 | 8995.3 | 76.68 | 313.0 |
| `HL2C_v22_FastKIVI_INT8_1K_R2` | 32 | False | 226.12 | 10801.3 | 90.05 | 355.4 |
| `HL2C_v22_FastKIVI_INT8_1K_R2` | 48 | False | 339.19 | 14364.9 | 136.25 | 352.3 |
| `HL2C_v22_FastKIVI_INT8_1K_R2` | 64 | False | 452.25 | 17933.7 | 175.63 | 364.4 |
| `HL2C_v22_FastKIVI_INT8_BF16DN_1K_R2` | 1 | False | 7.07 | 5376.5 | 77.7 | 12.9 |
| `HL2C_v22_FastKIVI_INT8_BF16DN_1K_R2` | 4 | False | 28.27 | 4489.2 | 80.2 | 49.9 |
| `HL2C_v22_FastKIVI_INT8_BF16DN_1K_R2` | 8 | False | 56.53 | 5350.4 | 81.15 | 98.6 |
| `HL2C_v22_FastKIVI_INT8_BF16DN_1K_R2` | 16 | False | 113.06 | 7088.1 | 81.77 | 195.7 |
| `HL2C_v22_FastKIVI_INT8_BF16DN_1K_R2` | 24 | False | 169.59 | 8793.2 | 102.15 | 235.0 |
| `HL2C_v22_FastKIVI_INT8_BF16DN_1K_R2` | 32 | False | 226.12 | 10529.3 | 127.91 | 250.2 |
| `HL2C_v22_FastKIVI_INT8_BF16DN_1K_R2` | 48 | False | 339.19 | 13953.4 | 185.34 | 259.0 |
| `HL2C_v22_FastKIVI_INT8_BF16DN_1K_R2` | 64 | False | 452.25 | 17389.7 | 235.76 | 271.5 |

### 1.4 Microarchitectural Layer-Type Decode Latency Breakdown (18 DeltaNet vs 6 Full-Attn vs 24 MLP)
| Config | Total (ms) | 18x DeltaNet (ms / %) | 6x Full-Attn (ms / %) | KIVI Dequant (ms / %) | 24x MLP (ms / %) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Stock_FullKV_R1_B1_4096` | 62.76 | 28.15 (44.8%) | 8.14 (13.0%) | 0.0 (0.0%) | 9.17 (14.6%) |
| `HL2C_v22_KIVI8_R2_B1_4096` | 87.84 | 35.44 (40.4%) | 13.84 (15.8%) | 2.37 (2.7%) | 16.24 (18.5%) |
| `Stock_FullKV_R1_B32_16384` | OOM | - | - | - | - |
| `HL2C_v22_KIVI8_1K_R2_B32_16384` | 134.01 | 50.48 (37.7%) | 40.52 (30.2%) | 12.67 (9.5%) | 19.13 (14.3%) |
| `HL2C_v22_KIVI8_1K_R1_B32_16384` | 106.4 | 44.24 (41.6%) | 30.86 (29.0%) | 9.55 (9.0%) | 12.02 (11.3%) |

## 2. WikiText-2 Full Continuous Perplexity
| Variant | Tokens | PPL (Full) | Post-Evict PPL | KV (MiB) | State Total (MiB) | FP16 Clamps | 12K Checkpoint PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Stock_FullKV_12K_Ref_R1` | 12288 | 9.2398 | 9.2398 | 144.0 | 163.688 | 0 | 9.2398 |
| `Stock_Sliding8K_FullWT2_R1` | 12288 | 9.2438 | 6.8486 | 96.0 | 115.688 | 0 | 9.2438 |
| `StreamingLLM_Evict1K_FP16_R1` | 12288 | 9.908 | 10.2974 | 12.0 | 31.688 | 0 | 9.908 |
| `HL2C_v22_Smooth64_FP16_R2` | 12288 | 8.9444 | 9.3347 | 12.0 | 31.688 | 0 | 8.9444 |
| `HL2C_v22_FastKIVI_INT8_FP32DN_R2` | 12288 | 8.9408 | 9.3319 | 7.315 | 27.003 | 0 | 8.9408 |
| `HL2C_v22_FastKIVI_INT8_BF16DN_R2` | 12288 | 8.943 | 9.3331 | 7.315 | 18.003 | 0 | 8.943 |
| `HL2C_v22_FastKIVI_INT4_FP32DN_R2` | 12288 | 9.0012 | 9.3909 | 4.878 | 24.565 | 0 | 9.0012 |

## 3. Reasoning Regression Gate (`GSM8K` & `MATH-500`)
| Variant | KV / DN Dtype | GSM8K (%) [95% CI] | MATH-500 (%) [95% CI] | Amortized TPOT (ms) | FP16 Clamps | NonFinite |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Stock_Qwen35_2B_FullKV_R1` | INT16 / fp32 | 73.0 [63.57, 80.73] | 30.0 [21.89, 39.58] | 60.47 | 0 | 0 |
| `HL2C_v22_FP16_FP32DN_R2` | INT16 / fp32 | 68.0 [58.34, 76.33] | 52.0 [42.32, 61.54] | 114.86 | 0 | 0 |
| `HL2C_v22_FastKIVI_INT8_FP32DN_R2` | INT8 / fp32 | 67.0 [57.31, 75.44] | 53.0 [43.29, 62.49] | 156.22 | 0 | 0 |
| `HL2C_v22_FastKIVI_INT8_BF16DN_R2` | INT8 / bf16 | 67.0 [57.31, 75.44] | 53.0 [43.29, 62.49] | 164.51 | 0 | 0 |
| `HL2C_v22_FastKIVI_INT4_FP32DN_R2` | INT4 / fp32 | 67.0 [57.31, 75.44] | 53.0 [43.29, 62.49] | 167.71 | 0 | 0 |

**McNemar Exact Tests (Block 3):**
- `HL2C_v22_FP16_FP32DN_R2_vs_Stock`: GSM8K p=0.38331 (discordant 8/13), MATH-500 p=0.000313 (29/7)
- `HL2C_v22_FastKIVI_INT8_FP32DN_R2_vs_Stock`: GSM8K p=0.286279 (discordant 8/14), MATH-500 p=0.000117 (29/6)
- `HL2C_v22_FastKIVI_INT8_FP32DN_R2_vs_v22FP16`: GSM8K p=1.0 (discordant 0/1), MATH-500 p=1.0 (2/1)
- `HL2C_v22_FastKIVI_INT8_BF16DN_R2_vs_Stock`: GSM8K p=0.286279 (discordant 8/14), MATH-500 p=0.000117 (29/6)
- `HL2C_v22_FastKIVI_INT8_BF16DN_R2_vs_v22FP16`: GSM8K p=1.0 (discordant 1/2), MATH-500 p=1.0 (2/1)
- `HL2C_v22_FastKIVI_INT4_FP32DN_R2_vs_Stock`: GSM8K p=0.286279 (discordant 8/14), MATH-500 p=6.6e-05 (28/5)
- `HL2C_v22_FastKIVI_INT4_FP32DN_R2_vs_v22FP16`: GSM8K p=1.0 (discordant 0/1), MATH-500 p=1.0 (3/2)

## 4. Controlled Same-Pages Causal Hybrid 3:1 Ablation (`MuSiQue Dev`)
| Variant | n | EM (%) [95% CI] | F1 (%) [95% CI] | Any-Supp (%) | All-Hops (%) | Route (ms) | Active Tok |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Stock_Qwen35_2B_FullKV_R1` | 100 | 25.0 [17.55, 34.3] | 29.41 [21.81, 37.37] | 0.0 | 0.0 | 0.0 | 2304.6 |
| `StreamingLLM_Evict1K_R1` | 100 | 1.0 [0.18, 5.45] | 6.54 [3.61, 9.88] | 0.0 | 0.0 | 0.0 | 1024.0 |
| `KIVI_INT8_Evict1K_Only_R1` | 100 | 1.0 [0.18, 5.45] | 6.75 [3.83, 10.13] | 0.0 | 0.0 | 0.0 | 1024.0 |
| `Arm_A_TrueKVSwapOnly_StaleDeltaNet` | 100 | 13.0 [7.76, 20.98] | 20.28 [14.04, 27.12] | 71.0 | 24.0 | 209.69 | 736.0 |
| `Arm_A0_TrueKVSwapOnly_ZeroDeltaNet` | 100 | 6.0 [2.78, 12.48] | 16.46 [10.9, 22.15] | 71.0 | 24.0 | 209.69 | 736.0 |
| `Arm_C_BM25Only_Full24L_Remat` | 100 | 13.0 [7.76, 20.98] | 21.59 [14.94, 28.56] | 93.0 | 37.0 | 0.08 | 683.5 |
| `Arm_B_HL2C_v22_DocMem_Pure2Hop_Full24L_Remat` | 100 | 15.0 [9.31, 23.28] | 21.86 [15.3, 29.16] | 71.0 | 24.0 | 209.69 | 736.0 |
| `HL2C_v22_DocMem_Hybrid2Hop_KIVI8_Full24L_Remat` | 100 | 20.0 [13.34, 28.88] | 26.46 [19.31, 34.04] | 90.0 | 61.0 | 209.13 | 754.6 |
| `HL2C_v22_Ext3K_Aligned12065_BBox_KIVI8_PLSS` | 100 | 16.0 [10.1, 24.42] | 21.41 [14.61, 28.8] | 88.0 | 31.0 | 280.05 | 735.2 |

**McNemar Exact Causal Significance (Block 4):**
- `ArmB_Pure2Hop_vs_ArmA_TrueKVSwap_StaleDN`: p = `0.625` (A=1/B=0: 3, A=0/B=1: 1)
- `ArmB_Pure2Hop_vs_ArmA0_TrueKVSwap_ZeroDN`: p = `0.022461` (A=1/B=0: 11, A=0/B=1: 2)
- `ArmA0_ZeroDN_vs_ArmA_StaleDN`: p = `0.06543` (A=1/B=0: 2, A=0/B=1: 9)
- `ArmB_Pure2Hop_vs_ArmC_BM25Only`: p = `0.790527` (A=1/B=0: 8, A=0/B=1: 6)
- `Hybrid2Hop_KIVI8_vs_ArmC_BM25Only`: p = `0.06543` (A=1/B=0: 9, A=0/B=1: 2)
- `ArmB_Pure2Hop_vs_StreamingLLM`: p = `0.000519` (A=1/B=0: 15, A=0/B=1: 1)

## 5. RULER-Core Long-Context Sweep (`4K` – `32K`)
| Variant | Context | Overall (%) | NIAH_MK (%) | VT (%) | CWE (%) | QA_MultiDoc (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Stock_FullKV_R1` | 4096 | 66.88 | 100.0 | 57.5 | 100.0 | 10.0 |
| `Stock_FullKV_R1` | 8192 | 58.0 | 100.0 | 40.0 | 92.0 | 0.0 |
| `Stock_FullKV_R1` | 16384 | 65.75 | 100.0 | 55.0 | 88.0 | 20.0 |
| `Stock_FullKV_R1` | 32768 | 65.25 | 100.0 | 45.0 | 86.0 | 30.0 |
| `StreamingLLM_Evict1K_R1` | 4096 | 39.38 | 20.0 | 17.5 | 100.0 | 20.0 |
| `StreamingLLM_Evict1K_R1` | 8192 | 22.25 | 0.0 | 5.0 | 84.0 | 0.0 |
| `StreamingLLM_Evict1K_R1` | 16384 | 11.5 | 0.0 | 0.0 | 46.0 | 0.0 |
| `StreamingLLM_Evict1K_R1` | 32768 | 4.0 | 0.0 | 0.0 | 16.0 | 0.0 |
| `HL2C_v22_FastKIVI_INT8_4K_R2` | 4096 | 65.62 | 100.0 | 52.5 | 100.0 | 10.0 |
| `HL2C_v22_FastKIVI_INT8_4K_R2` | 8192 | 49.5 | 60.0 | 10.0 | 98.0 | 30.0 |
| `HL2C_v22_FastKIVI_INT8_4K_R2` | 16384 | 37.12 | 20.0 | 22.5 | 96.0 | 10.0 |
| `HL2C_v22_FastKIVI_INT8_4K_R2` | 32768 | 25.5 | 40.0 | 0.0 | 62.0 | 0.0 |

**RULER QA_MultiDoc O(1) T_keep=1024 Sub-DAG Rematerialization:**
- `HL2C_v22_SubDAG_Remat_1K` @ `16384` (n=10): `QA_MultiDoc = 10.0%`
- `HL2C_v22_SubDAG_Remat_1K` @ `32768` (n=10): `QA_MultiDoc = 10.0%`

## 7. Copy-Ready IEEE CAL LaTeX `booktabs` Tables
```latex
\begin{table}[t]
\centering\footnotesize
\caption{Controlled Same-Pages Causal Hybrid 3:1 Ablation on MuSiQue Dev ($T_{\text{keep}}=1024$).}
\begin{tabular}{lrrr}
\toprule
Configuration & EM (\%) & F1 (\%) & Recall Any/All (\%) \\
\midrule
\texttt{Stock\_Qwen35\_2B\_FullKV\_R1} & 25.00 & 29.41 & 0.0/0.0 \\
\texttt{StreamingLLM\_Evict1K\_R1} & 1.00 & 6.54 & 0.0/0.0 \\
\texttt{KIVI\_INT8\_Evict1K\_Only\_R1} & 1.00 & 6.75 & 0.0/0.0 \\
\texttt{Arm\_A\_TrueKVSwapOnly\_StaleDeltaNet} & 13.00 & 20.28 & 71.0/24.0 \\
\texttt{Arm\_A0\_TrueKVSwapOnly\_ZeroDeltaNet} & 6.00 & 16.46 & 71.0/24.0 \\
\texttt{Arm\_C\_BM25Only\_Full24L\_Remat} & 13.00 & 21.59 & 93.0/37.0 \\
\texttt{Arm\_B\_HL2C\_v22\_DocMem\_Pure2Hop\_Full24L\_Remat} & 15.00 & 21.86 & 71.0/24.0 \\
\texttt{HL2C\_v22\_DocMem\_Hybrid2Hop\_KIVI8\_Full24L\_Remat} & 20.00 & 26.46 & 90.0/61.0 \\
\texttt{HL2C\_v22\_Ext3K\_Aligned12065\_BBox\_KIVI8\_PLSS} & 16.00 & 21.41 & 88.0/31.0 \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\centering\footnotesize
\caption{Reasoning Regression Gate under Contiguous KIVI \& Half-Precision DeltaNet State.}
\begin{tabular}{lrrr}
\toprule
Mode & GSM8K (\%) & MATH-500 (\%) & Clamps \\
\midrule
\texttt{Stock\_Qwen35\_2B\_FullKV\_R1} & 73.00 & 30.00 & 0 \\
\texttt{HL2C\_v22\_FP16\_FP32DN\_R2} & 68.00 & 52.00 & 0 \\
\texttt{HL2C\_v22\_FastKIVI\_INT8\_FP32DN\_R2} & 67.00 & 53.00 & 0 \\
\texttt{HL2C\_v22\_FastKIVI\_INT8\_BF16DN\_R2} & 67.00 & 53.00 & 0 \\
\texttt{HL2C\_v22\_FastKIVI\_INT4\_FP32DN\_R2} & 67.00 & 53.00 & 0 \\
\bottomrule
\end{tabular}
\end{table}
```
