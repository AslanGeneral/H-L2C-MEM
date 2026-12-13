# Physical Turing Tesla T4 (sm_75) Live Verification of H-L2C v2.2 on Qwen3.5-2B

## Summary

We evaluated Hierarchical Loop-to-Cache (H-L2C) v2.2 on physical Kaggle NVIDIA Tesla T4 hardware (`sm_75`, 14,911.7 MiB VRAM per GPU, PyTorch 2.11.0+cu130) running `Qwen/Qwen3.5-2B`, a 24-layer hybrid architecture with 18 Gated DeltaNet recurrent layers and 6 Full-Attention layers. Live execution exposed a PyTorch 2.11 runtime trap on Turing (`torch.cuda.is_bf16_supported()` defaults to `including_emulation=True`, silently forcing emulated BF16 and the `CUDA_MATH` attention fallback). Guarding BF16 selection with a native compute-capability check (`compute_capability[0] >= 8`) restored native `torch.float16` execution and memory-efficient scaled dot-product attention (`EFFICIENT_ATTENTION(bool_mask)`), passing all four `sm_75` numerical stability modes with zero FP16 clamps or non-finite logits.

Under 16K multi-batch serving on the 14.9 GiB Tesla T4, both linear-memory (`O(N)`) Full-16K baselines ran out of memory at batch size `B=24` (`Stock FP16 Full-16K` peaked at 52.26 tok/s and `Stock KIVI-INT8 Full-16K` at 32.88 tok/s, both at `B=16`). Bounding GPU Full-Attention KV capacity to `T_keep=1024` tokens (`O(1)` memory) scaled single-pass (`R=1`) serving to `B=64` (430.37 tok/s for FP16 eviction and 362.16 tok/s for KIVI-INT8 eviction) and two-loop (`R=2`) H-L2C serving to `B=32` under standard 512-token prefill chunks (258.50 tok/s with FP32 DeltaNet state and 187.02 tok/s with FP16 DeltaNet state), with direct 16,384-token runs confirming 0.000 MiB cache growth across 15,424 evicted tokens. Reducing prefill chunk size from 512 to 128 tokens cut `B=32` peak VRAM by 5.23 GiB (from 11,932.5 MiB to 6,576.5 MiB) and unlocked `B=48` two-loop serving at 282.06 tok/s (5.40x above the Stock Full-16K maximum) using 8,053.5 MiB peak VRAM.

## Hardware Configuration and Turing Native FP16 Fix

All measurements in this report were collected on a single physical Tesla T4 (`cuda:0`, compute capability 7.5, 14,911.7 MiB total VRAM) inside a Kaggle `GPU T4 x2` notebook container running PyTorch 2.11.0+cu130, `transformers` 5.20.2, `datasets` 4.8.5, and `safetensors` 0.8.0. All CPU unit test suites passed in the same container before GPU execution (`4/4` suites in `run_all_tests.py` in 21.13 s and `4/4` checks in `test_turing_sm75_cpu.py`).

Initial execution on physical `sm_75` silicon revealed that PyTorch 2.11's `torch.cuda.is_bf16_supported()` returns `True` on Tesla T4 because its `including_emulation` parameter defaults to `True`. As a result, all six dtype-selection sites across the adapter and benchmark runners fell back to emulated BF16 and the `CUDA_MATH` attention kernel instead of native Turing FP16 tensor cores. Replacing those checks with `torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported()` restored native `torch.float16` weights and activated `EFFICIENT_ATTENTION(bool_mask)`.

## Native FP16 Stability Gate, Single-Batch 4K Roofline, and PCIe DMA

To test numerical stability on native Turing FP16 without BF16 exponent headroom, we prefilled 2,048 tokens with active eviction to `T_keep=1024` (1,088 evicted tokens per sequence) across four configurations covering `R=1` stock FP16 eviction and `R=2` H-L2C KIVI-INT8 (with FP32 or FP16 DeltaNet recurrent states) and KIVI-INT4 (with FP32 DeltaNet state). All four modes remained finite with zero FP16 clamp events, zero non-finite logits, and bounded maximum absolute logits between 20.609 and 21.453.

| Mode | Dtype | Finite | Max Abs Logit | Clamps | Evicted Tokens | Total Cache (MiB) | Full-Attn KV (MiB) | DeltaNet State (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 Stock Evict-1K (R=1) | float16 | true | 20.609 | 0 | 1088 | 31.125 | 11.438 | 19.687 |
| H-L2C KIVI-8 FP32-DN (R=2) | float16 | true | 21.453 | 0 | 1088 | 26.440 | 6.753 | 19.687 |
| H-L2C KIVI-8 FP16-DN (R=2) | float16 | true | 21.453 | 0 | 1088 | 17.440 | 6.753 | 10.687 |
| H-L2C KIVI-4 FP32-DN (R=2) | float16 | true | 21.203 | 0 | 1088 | 24.003 | 4.315 | 19.688 |

Table: Physical Tesla T4 (`sm_75`) native FP16 stability gate at 2K context evicted to `T_keep=1024`.

We then measured an apples-to-apples eight-variant matrix at single batch (`B=1`) and 4,096-token context to separate the cost of KV quantization (`KIVI-INT8` and `KIVI-INT4`), eviction (`T_keep=1024`), DeltaNet state half-precision compression (`FP16-DN`), and two-loop recursion (`R=2`). At `R=1`, `Stock KIVI-INT8 Evict-1K` matched `Stock FP16 Evict-1K` decode latency (44.68 vs. 44.30 ms/tok) while reducing persistent cache from 31.289 to 26.604 MiB. At `R=2`, H-L2C reduced total persistent state 3.86x relative to `Stock FP16 Full-4K` (68.039 MiB to 17.604 MiB with `KIVI-INT8 + FP16-DN`, or 26.604 MiB with `FP32-DN`) at a single-batch decode latency of 61.28 ms/tok (`FP32-DN`) and 66.14 ms/tok (`FP16-DN`).

| Variant | Loops (R) | T_keep | KV Bits | DeltaNet Dtype | Prefill 4K (s) | Decode p50 (ms) | Decode p95 (ms) | Speed (tok/s) | Total Cache (MiB) | KV (MiB) | Peak VRAM (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stock FP16 Full-4K | 1 | 4096 | 16 | fp32 | 1.413 | 45.30 | 52.17 | 22.08 | 68.039 | 48.352 | 4189.2 |
| Stock KIVI-8 Full-4K | 1 | 4096 | 8 | fp32 | 1.443 | 45.93 | 47.39 | 21.77 | 45.308 | 25.620 | 4169.4 |
| Stock KIVI-4 Full-4K | 1 | 4096 | 4 | fp32 | 1.457 | 47.13 | 52.22 | 21.22 | 33.870 | 14.183 | 4155.8 |
| Stock FP16 Evict-1K | 1 | 1024 | 16 | fp32 | 1.412 | 44.30 | 46.99 | 22.58 | 31.289 | 11.602 | 4163.7 |
| Stock KIVI-8 Evict-1K | 1 | 1024 | 8 | fp32 | 1.436 | 44.68 | 47.56 | 22.38 | 26.604 | 6.917 | 4151.7 |
| H-L2C KIVI-8 FP32-DN | 2 | 1024 | 8 | fp32 | 1.907 | 61.28 | 64.10 | 16.32 | 26.604 | 6.917 | 4153.7 |
| H-L2C KIVI-8 FP16-DN | 2 | 1024 | 8 | fp16 | 1.921 | 66.14 | 72.81 | 15.12 | 17.604 | 6.917 | 4144.7 |
| H-L2C KIVI-4 FP32-DN | 2 | 1024 | 4 | fp32 | 1.916 | 61.83 | 65.13 | 16.17 | 24.167 | 4.479 | 4149.7 |

Table: Single-batch (`B=1`) 4K decode latency and persistent cache breakdown across eight variants on physical Tesla T4.

Pinned host-to-device (H2D) DMA transfers for Tier-2 Sub-DAG KV page recall on the physical Kaggle PCIe Gen3 x16 bus completed in 0.363 ms for 2 pages (280 tokens, 3.281 MiB, 8.84 GB/s), 0.670 ms for 4 pages (560 tokens, 6.562 MiB, 9.56 GB/s), and 0.878 ms for 6 pages (840 tokens, 9.844 MiB, 10.95 GB/s), representing under 1.5% of a single `R=2` decode step.

## Multi-Batch 16K OOM Cliff, O(1) Invariance, and Prefill Micro-Chunking

![Physical Tesla T4 (sm_75) systems cliff and chunk-128 VRAM reduction](hl2c_v22_t4_sm75_systems_cliff.png)

Figure: Physical Tesla T4 (`sm_75`, 14.9 GiB VRAM, native FP16) multi-batch decode scaling, peak VRAM trajectories, and single-batch 4K cache composition. Panel A compares aggregate decode throughput and OOM cliffs across `O(N)` Full-16K baselines, `O(1)` `R=1` eviction baselines, and `R=2` H-L2C configurations under `chunk_size=512` and `chunk_size=128`. Panel B tracks peak allocated VRAM against the 14.56 GiB physical T4 ceiling, with hollow circles marking direct 16,384-token verification points (0.000 MiB cache delta vs. 4,096-token steady state). Panel C decomposes single-batch 4K persistent cache into 6-layer Full-Attention KV and 18-layer Gated DeltaNet recurrent state alongside p50 decode latency.

Across concurrent batch sizes `B=1` to `64` on 14.9 GiB VRAM, both `O(N)` 16K baselines exhausted memory at `B=24`. At their maximum feasible batch size (`B=16`), `Stock FP16 Full-16K` consumed 3,389.25 MiB of persistent cache (9,508.4 MiB peak VRAM) at 52.26 tok/s, while `Stock KIVI-INT8 Full-16K` reduced persistent cache to 1,924.31 MiB (8,560.2 MiB peak VRAM) but slowed to 32.88 tok/s due to un-evicted 16K dequantization overhead and still failed with CUDA OOM at `B=24`.

Bounding Full-Attention KV capacity to `T_keep=1024` eliminated linear KV growth. Both `R=1` eviction baselines scaled cleanly to `B=64` (`Stock FP16 Evict-1K`: 430.37 tok/s, 1,989.0 MiB cache, 14,035.3 MiB peak VRAM; `Stock KIVI-INT8 Evict-1K`: 362.16 tok/s, 1,712.25 MiB cache, 13,588.6 MiB peak VRAM). At `R=2` with standard 512-token prefill chunks, H-L2C reached `B=32` (`FP32-DN`: 258.50 tok/s, 856.125 MiB cache, 11,932.5 MiB peak VRAM; `FP16-DN`: 187.02 tok/s, 568.125 MiB cache, 11,659.5 MiB peak VRAM) before hitting OOM at `B=48`. Direct 32-chunk (`16,384`-token, 15,424 evicted tokens) verification at `B=24` and `B=32` matched the 4,096-token steady-state runs to the exact byte (`FP32-DN`: 856.125 MiB cache, 11,932.5 MiB peak VRAM, 257.98 tok/s at `B=32`; `FP16-DN`: 568.125 MiB cache, 11,659.5 MiB peak VRAM, 187.86 tok/s at `B=32`), verifying exact `O(1)` memory invariance and a 288.0 MiB persistent state reduction from `FP16-DN` at `B=32`.

Decomposing peak VRAM slope across `B=8` to `B=32` showed why `R=2` failed at `B=48` under `chunk_size=512` despite holding less than 860 MiB of persistent cache: transient 512-token prefill activations required approximately 259.5 MiB per request for `R=2` versus 156.1 MiB per request for `R=1`. Reducing the prefill chunk size to `chunk_size=128` (exact mathematical equivalence, no approximation) cut `HL2C KIVI-INT8 FP32-DN (R=2)` peak VRAM at `B=32` by 5,356.0 MiB (-44.9%, from 11,932.5 MiB to 6,576.5 MiB at 266.53 tok/s) and enabled `B=48` serving at 282.06 tok/s (5.40x over Stock Full-16K max) using 8,053.5 MiB peak VRAM (54.0% of T4 memory).

| Variant | Prefill Chunk | Context (tok) | Max Non-OOM B | First OOM B | Peak Throughput (tok/s) | Cache @ Max B (MiB) | Peak VRAM @ Max B (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Stock FP16 Full-16K (R=1) | 512 | 16384 | 16 | 24 | 52.26 | 3389.25 | 9508.4 |
| Stock KIVI-8 Full-16K (R=1) | 512 | 16384 | 16 | 24 | 32.88 | 1924.31 | 8560.2 |
| Stock FP16 Evict-1K (R=1) | 512 | 4096 (O(1) eq.) | 64 | >64 | 430.37 | 1989.00 | 14035.3 |
| Stock KIVI-8 Evict-1K (R=1) | 512 | 4096 (O(1) eq.) | 64 | >64 | 362.16 | 1712.25 | 13588.6 |
| H-L2C KIVI-8 FP32-DN (R=2) | 512 | 16384 (direct) | 32 | 48 | 257.98 | 856.13 | 11932.5 |
| H-L2C KIVI-8 FP16-DN (R=2) | 512 | 16384 (direct) | 32 | 48 | 187.86 | 568.13 | 11659.5 |
| H-L2C KIVI-8 FP32-DN (R=2) | 128 | 4096 (O(1) eq.) | 48+ (tested to 48) | >48 | 282.06 | 1281.94 | 8053.5 |

Table: Summary of physical Tesla T4 (14.9 GiB, native FP16) multi-batch capacity, OOM boundaries, and peak throughput.

## Scope Boundaries and Next Steps for Full IEEE CAL Submission

These physical Turing `sm_75` runs validate systems scalability, numerical stability, PCIe Gen3 DMA transfer latency, exact `O(1)` memory invariance, and prefill activation micro-chunking on real Tesla T4 hardware. Accuracy evaluations on WikiText-2, GSM8K, MATH-500, MuSiQue causal Hybrid 3:1 ablation, and RULER-Core remain measured on NVIDIA L4 (`sm_89`) and should be kept in separate per-GPU tables unless the full 10.5-hour Kaggle `T4 x2` suite is executed after re-pushing the fixed local dataset bundle (`kaggle_cli_port/dataset/hl2c-v2.2-t4-cal-kaggle.zip`, which includes the six PyTorch 2.11 BF16-emulation fixes). The `chunk_size=128` test captured `B=32` and `B=48` before the Kaggle interactive session disconnected at higher batch probing; evaluating `B=64` under `chunk_size=128` and adding per-layer CUDA-event timing on physical `sm_75` can be completed in a short follow-up run once the updated dataset is pushed.
