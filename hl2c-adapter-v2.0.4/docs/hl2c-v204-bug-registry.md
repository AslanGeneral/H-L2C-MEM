# H-L2C-Adapter v2.0.4 Bug Registry and Architectural Patch Specification

**Baseline Audited:** `sources/H-L2C-Adapter-v2.0.3-Final-Combined.pdf` (`H-L2C-Adapter v2.0.3-FINAL`)
**Verification Script:** `scripts/audit_hl2c_v203.py`
**Knowledge Tables:**,

---

## Executive Summary

Independent recomputation against `Qwen/Qwen3.5-2B` (`config.json` and `modeling_qwen3_5.py` at `transformers==5.23.0`), `google/gemma-4-E2B` (`config.json`), `deltanet-tpu` (`v0.3.0`), and NVIDIA Tesla T4 (`TU104`) hardware specifications confirms that v2.0.3's core parameter accounting (`1,881,825,088` frozen text LM params, `12,535,077` trainable adapter params, `917,512` optional Coda LoRA params), KV+State formulas (`67.78 MiB` fixed vs. `1,555.69 MiB` Stock and `774.0 MiB` Gemma 4 E2B at 128K), and calibrated DRAM roofline ratios (`1.829x` vs. Stock / `2.330x` vs. Naive Looped at 128K) are arithmetically exact.

However, **10 concrete defects and specification gaps** (2 P0 architectural/hardware defects, 4 P1 hardware/training/numerical bugs, and 4 P2 API/parameterization/citation gaps) remain in v2.0.3-FINAL. Every defect below is locked to a concrete fix implemented in `hl2c_adapter` v2.0.4.

---

## Complete Bug Registry (BUG-01 through BUG-10)

| ID | Severity | Spec Location | Defect Summary | Locked v2.0.4 Fix |
|---|---|---|---|---|
| **BUG-01** | **P0** | PDF pp. 6–8, 16 | 99% zero-H2D Monolithic CUDA Graph holds only 16/60 children in `M_DAG[16..31]`, breaking per-token top-4 parent selection `U^{static}_{0,j}` and Stage B 60-child train-decode equivalence. | Expand `M_DAG` to **128 slots (`192.5 KiB/req`)** storing all 15 parents (`1..15`) + all 60 children (`16..75`) at deterministic offsets `16 + 4*(p-1) + {0..3}`, preserving 99% Monolithic CUDA Graph and exact 60-child parity. |
| **BUG-02** | **P0** | PDF pp. 7–8, 12, 14 | Transfers raw 2048-dim static vectors over PCIe 3.0 and runs frozen `W_comp_static` (`3.22 GFLOPs` + `3.15 MB` weight read) on high-priority `stream_h2d`, preempting SMs and forcing fragile TU104 64 KiB SMEM carveout/priority coupling. | **Pre-compress static corpus nodes once to 768-dim** using frozen `RMSNorm_static + W_comp_static` at index-build/eviction time: 2.67x smaller CPU RAM & PCIe traffic, **0 GPU projection FLOPs**, single-phase 15P+60C DMA (`113.0 KiB @ B=1`, `7.06 MiB @ B=64`, `634.4 us`), and zero TU104 SMEM carveout coupling. |
| **BUG-03** | **P1** | PDF pp. 6, 10 | Misstates Tesla T4 usable VRAM as `15.36 GiB` instead of `15,360 MiB = 15.00 GiB` (`+368.6 MiB` unit error), and justifies CPU offload for `B=64 @ 128K` evicted pools (`62.0 MiB` raw / `23.25 MiB` compressed) that occupy only `0.79%`/`0.30%` of the `~7.66 GiB` remaining free VRAM. | Correct T4 capacity to `15,360 MiB (15.00 GiB)` (`11.90 GiB` free KV budget -> `B_max=7/5/64+` unchanged). Ground 2-tier CPU-PCIe offload strictly in **Regime (i) persistent multi-session external memory (`N = 10^4-10^6` nodes)** queried concurrently by `B=64` serving, with a VRAM-resident fast path when total pool fits in VRAM. |
| **BUG-04** | **P1** | PDF pp. 5, 11 | Proof 3 primary `-28.32 MB/tok` slicing assumes DeltaNet `in_proj_a`/`in_proj_b` (`N=16`) are W4 group-128 quantized, violating Marlin/Humming tile alignment (`N % 64 == 0`) and risking SSM decay instability. | Lock `in_proj_a`, `in_proj_b`, `conv1d`, and all norms to **FP16/FP32** (`+2.56 MB/tok` across 24L; `-28.90 MB/tok` `t>=1` slicing savings). Offline-split `in_proj_qkv` (`6144x2048`) into `in_proj_q` (`2048x2048`) and `in_proj_kv` (`4096x2048`) before W4 packing. |
| **BUG-05** | **P1** | PDF pp. 9, 16 | Stage B requires `60%-80%` Full-Attention KV masking on `4K-8K` training sequences, but keeping `T_keep=4,096` evicts `0%` at 4K and at most `50%` at 8K; additionally, FlashAttention-2 does not accept arbitrary 2D sink+local boolean masks. | Lock explicit **`T_keep_train = 1,024–2,048`** (`16` sinks + `1,008–2,032` recent) with **physical chunked KV cache eviction** between 512-token chunks so FA2 runs on contiguous `[sinks(16), recent(T_keep_train)]` tensors with `is_causal=True, position_ids=None`. |
| **BUG-06** | **P1** | PDF p. 5 | Decode equation writes `o_t = RMSNormGated((q^(t))^T S^(0)) ⊙ SiLU(z^(t))`, risking double `SiLU(z)` because `Qwen3_5RMSNormGated(x, z)` already applies `SiLU(z)` internally. | Enforce single `RMSNormGated(core_out, z)` call (`RMSNorm(x) * raw_weight * SiLU(z)`) across PyTorch, JAX, and CUDA/Triton implementations; add Gate D unit test against reference `modeling_qwen3_5.py`. |
| **BUG-07** | **P2** | PDF pp. 7, 10 | Table 2 allocates `Parcae Δ, α (4096)` (two 2048-dim vectors) while Eq. (1) writes only `λ` (`λ_i ≈ 1/√5`), and parenthetical `α_inj=0.0` init zeroes Step-0 gradients into `h_t` and `λ`. | Lock exact Parcae formula `λ = softplus(Δ) * α` with `Δ_init = softplus^{-1}(1.0) = ln(e - 1)` and `α_init = 1/sqrt(5)` (so `λ_init = 1/sqrt(5)` exactly), and hard-lock `α_inj_init = 0.05` (prohibit `0.0`). |
| **BUG-08** | **P2** | PDF pp. 5, 15 | Refers generically to `chunk_gated_delta_rule` on `deltanet-tpu`, whereas `deltanet-tpu` exports `chunk_gdn` / `gdn_decode_step`, defaults `qk_l2norm=False`, pins `0.3.0` to `jax>=0.11.2,<0.12` (tested on v6e; `0.2.0` on v5e), and marks multi-chip `shard_map` experimental. | Call `deltanet_tpu.chunk_gdn(..., chunk_size=128, qk_l2norm=True, recompute_states=True, output_final_state=True)` with exact Pure DP=8 (`jax.pmap` / per-device local `shard_map` over `dp` only + `pmean` on adapter gradients), automatic pure-JAX scan fallback on CPU, and a ready 1x H100 PyTorch fallback. |
| **BUG-09** | **P2** | PDF pp. 8, 9 | Eq. (5) applies edge-priority `γ_edge * I[v ∈ S_active ∧ parent_gid(v) ∈ gid(U^{static}_{t-1,j})]` without guarding `t=0` (where `t-1 = -1` is undefined), and `V_sub=0` with empty `S_active` requires guaranteed slot-0 null anchor inclusion to prevent all-`-inf` softmax NaNs. | Guard edge-priority bonus strictly to `t >= 1`, always unmask slot `0` (`u_null`) when `V_sub == 0`, and use a 128-bit (`uint64[2]`) `Allowed_Concept_Bitmask` + `slot_to_global_id[128]`. |
| **BUG-10** | **P2** | PDF pp. 9, 14–15 | Saved checkpoint size is stated as `~180–200 MB` without specifying exact fields, and Section 4 omits *Looping Deeper Without Growing the KV Cache* (Leng et al., `arXiv:2611.13378`, Nov 9, 2026). | Record exact checkpoint sizing: `175.5 MB` uncompressed (`master+m+v` FP32 + BF16 adapter weights = `14 B/param`; `225.6 MB` if gradients are included). Add `arXiv:2611.13378` to IEEE CAL Section 4 positioning. |

---

## Locked v2.0.4 128-Slot `M_DAG` Memory Map (Alt B)

| Slot Range | Count | Role | Producer / Layout |
|---|---|---|---|
| `0` | 1 | Null anchor `u_null` | Learnable vector (`768`-dim); active whenever `V_sub == 0` (OOD / NaN guard). |
| `1..15` | 15 | Static parent super-nodes | Pre-compressed `768`-dim Layer #11 vectors transferred in Phase 1 (1-Phase DMA). |
| `16..75` | 60 | Static child leaves (`15 x 4`) | Deterministic offset: parent slot `p ∈ [1..15]` owns child slots `16 + 4*(p-1).. 16 + 4*(p-1) + 3`. |
| `76..103` | 28 | Reserved expansion | Power-of-2 alignment + `R=3` Phase-3 / extra-hop expansion. |
| `104..127` | 24 | Working-session gists `S_active` | Layer #23 `RMSNorm_sess + W_comp_sess`; overflow merges two oldest sharing `parent_gid` or LRU-evicts into CPU LSH. |
| **Total** | **128** | **`192.5 KiB/req`** | `128 x 768 x 2 B = 192.0 KiB` payload + `0.5 KiB` metadata (`slot_to_global_id[128]` + `uint64[2]` bitmask). At `B=64`: `12.03 MiB` total. |
