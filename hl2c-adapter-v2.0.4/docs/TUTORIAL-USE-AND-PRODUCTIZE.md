# H-L2C-Adapter v2.0.4 Tutorial: How to Use Every File and Turn It Into a Real Product

This guide walks step by step from unzipping `hl2c-adapter-v2.0.4-release.zip` through local CPU/AVX2 verification, hardware Day-1 gates on Kaggle TPU v5e-8 or GPU (L4/A100/H100), Stage A/B training, Tesla T4 (`sm_75`) serving optimization, and the engineering steps required to harden this reference system into a real production product backed by persistent external memory (`N = 10^4-10^6` nodes) and `O(1)` KV+State memory (`67.8 MiB/req`).

> **Important Engineering Scope & Honesty Note (Read Before Deploying):**
> - **Verified locally (CPU + AVX2 + PyTorch 2.15):** All 7 Gate D / parity / AVX2 suites (`tests/test_gate_d_and_system.py`) and all 8 stress / real-path suites (`tests/test_stress_and_real_paths.py`) pass locally — covering exact `Qwen/Qwen3.5-2B` parameter accounting (`1,881,825,088` frozen + `12,535,077` trainable), verbatim HF safetensors key remapping (`strict=True`, `0.0` diff), mixed BF16-backbone + FP32-adapter Stage A/B backward passes, `UntiedInt8Linear` (`delta_nll=0.00065`), real MuSiQue-schema JSON Stage B loading + leakage filtering, `256`-token `O(1)` eviction with bit-exact sinks, `16` concurrent HTTP clients + `/v1/memory/upsert`, and compiled C++17 AVX2 LSH stress (`N=100,000` parents, `B=1` `p50=67.4 us`, `B=64` `p50=592.1 us`, with an `8.1 ms` `B=64` p99 tail spike observed under shared 4-vCPU OS contention).
> - **Not yet hardware-verified on the packaging host (must pass your Day-1 gates on target GPU/TPU):** Real `4.57 GB` `Qwen/Qwen3.5-2B` checkpoint runs (`--mode hf`), CUDA compilation/profiling of `cpp/t4_spinpoll_bridge.cu`, Triton `sm_75` Split-KV, FlashAttention-2, `fla` `chunk_gated_delta_rule` (including the A100 `fla#1598` guard), Marlin/Humming W4 kernels, Kaggle TPU v5e-8 JAX + `deltanet_tpu.chunk_gdn` parity (`< 1e-4`), and 100M–150M token benchmark convergence (Gates A/B/C).
> - **Remaining production hardening:** `scripts/export_and_serve.py` ships a thread-safe reference HTTP server (`ThreadingHTTPServer` with a serialized inference lock in FP16/FP32 PyTorch). Before serving external high-QPS multi-user traffic, see **Product Step 6 (Production Hardening Checklist)** below.

---

## Part 1: Quickstart (5-Minute Local Setup and Verification)

### Step 1.1: Unpack and install

```bash
unzip hl2c-adapter-v2.0.4-release.zip -d hl2c-adapter-v2.0.4
cd hl2c-adapter-v2.0.4

# Create a Python 3.11/3.12 virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install core dependencies + editable package
pip install --upgrade pip
pip install -e .

# Compile the C++17 AVX2 (VPSHUFB + VPSADBW + OpenMP) LSH engine
make build-avx2
```

### Step 1.2: Verify the entire stack locally on CPU (no GPU or HF download needed)

```bash
# 1. Run all 7 Gate D suites + all 8 real-path & stress suites (15 automated checks)
make test

# 2. Run both Day-1 synthetic verification entrypoints
make verify-day1

# 3. Run full end-to-end smoke pipeline: Stage A -> Stage B -> Corpus Index -> Export & HTTP API Server
make smoke-all
```

Expected verification checks:
- Exact full-scale parameter counts on `meta` device: `1,881,825,088` frozen text LM + `12,535,077` trainable adapter (`+917,512` optional Coda LoRA).
- Gate D(i): `R=1, M_DAG empty` bit-exact `max|Delta logits| == 0.0` before and after Stage B updates.
- Gate D(iv): `512 -> 1024` 4-tap cross-chunk carry-over `max|diff| < 1e-5` FP32.
- BUG-01 parity: Alt B 128-slot `M_DAG` matches Stage B 60-child training within `~3e-5` (eliminating the `3.78`-logit drift of legacy 64-slot zero-H2D).
- Compiled C++ AVX2 LSH: `Recall@15 >= 0.85` at `N = 10,000` distractors with `B=1` latency `<= 80 us` and `B=64 @ N=100,000` latency `<= 700 us`.

---

## Part 2: File-by-File Map (What Every File Does)

| Path | Role | When You Use It |
|---|---|---|
| `docs/hl2c-v204-bug-registry.md` | Full ledger of BUG-01 through BUG-10 audited from v2.0.3-FINAL + 128-slot `M_DAG` layout | Reference before modifying architecture or writing the IEEE CAL paper |
| `docs/TUTORIAL-USE-AND-PRODUCTIZE.md` | This end-to-end usage & productization handbook | Onboarding, training runs, and production deployment |
| `hl2c_adapter/config.py` | `Qwen35TextConfig`, `HL2CAdapterConfig`, exact param accounting, `tiny_24l()` preset | Adjust training caps (`t_keep_train`), loop counts (`R`), or optional Coda LoRA |
| `hl2c_adapter/backbone_pt.py` | Frozen `Qwen/Qwen3.5-2B` text-only PyTorch backbone (`visual.*` & `mtp.*` stripping, offline `in_proj_q`/`in_proj_kv` split, FP16 `in_proj_a/b`, single-SiLU `RMSNormGated`, width-4 FP32 `conv_state`, 3-tap carry-over read-only DeltaNet, Attention-Sink `N_sink=16` physical KV eviction) | Core model runtime for GPU training, evaluation, and PyTorch serving |
| `hl2c_adapter/subdag_memory.py` | Alt B 128-slot `SubDAGBuffer` (`192.5 KiB/req`), zero-LLM-FLOP 2-tier tree builder, `SpecTempSimHash256` (`InfoNCE * R_orth` fallback), `DFlashBoundaryFlushGuard` | Memory buffer management, external index construction, DFlash integration |
| `hl2c_adapter/adapter_pt.py` | Trainable `12.54M` adapter (`OrthoInjWorkspaceEntry`, 34-gate `PassGatedLoRALinear`, `CrossAttnDAG 4Q/2KV`, `RecurrenceGate`, `DualCompressor`, 4-Stage `SubDAGLoopModel`) | Forward/backward execution across all 4 `(R x M_DAG)` runtime states |
| `cpp/avx2_lsh_index.{hpp,cpp}` & `hl2c_adapter/runtime/lsh_bridge.py` | Compiled C++17 AVX2 (`VPSHUFB + VPSADBW`) adaptive 10/12-bit multi-index LSH scanner + OpenMP 1-Phase `15P+60C` pre-compressed gatherer | Fast host-RAM external memory retrieval (`N = 10^4-10^6`) |
| `cpp/t4_spinpoll_bridge.cu`, `hl2c_adapter/runtime/triton_splitkv_sm75.py`, `hl2c_adapter/runtime/t4_runner.py` | Tesla T4 (`sm_75`) out-of-GIL CUDA spin-poll bridge (2 Static CUDA Graphs + 1-Phase DMA), Split-KV Triton attention, BUG-04 quantization manifest, `M in {1,8,32,64}` microbenchmark | Tesla T4 / L4 low-latency inference and Gate A profiling |
| `hl2c_adapter/jax_tpu/qwen35_nnx.py` & `scripts/train_tpu_v5e8.py` | Standalone Flax NNX/JAX loader using `deltanet_tpu.chunk_gdn`, Pure DP=8 `pmap`, chunked 512-tok Top-64 Self-KD | `$0` Kaggle TPU v5e-8 primary training track |
| `hl2c_adapter/training/{losses,data,stage_a,stage_b}.py` | Chunked Top-64 Self-KD, smooth `L_ptr`, `k_beam` warmup, MuSiQue leakage filter, Stage A/B step functions | Shared training library invoked by the CLIs |
| `scripts/train_stage_a.py` & `scripts/train_stage_b.py` | Turnkey PyTorch GPU training CLIs (Stage A & Stage B) with checkpointing & HF Hub upload | 1x L4 / 1x A100 / 1x H100 training runs |
| `scripts/day1_tpu_v5e8_verify.py` & `scripts/day1_t4_lsh_quant_verify.py` | Week-1 Day-1 dual verification scripts | Gate D parity, quant alignment, and `N >= 10^4` Fail-Fast LSH checks |
| `scripts/build_external_corpus_index.py` | Offline corpus chunker, SpecTemp-SimHash256 fitter, and 768-dim pre-compressor | Preparing real domain knowledge corpora for serving |
| `scripts/export_and_serve.py` & `Dockerfile` | Exports `25.07 MB` FP16 adapter + `quant_manifest.json` and runs an OpenAI-compatible HTTP API server | Production packaging and deployment |
| `scripts/audit_hl2c_v203.py` & `scripts/estimate_platform_budget.py` | Reproducible v2.0.3 roofline audit and GPU budget estimator | Cost planning and IEEE CAL table generation |
| `tests/test_gate_d_and_system.py` & `tests/test_stress_and_real_paths.py` | 7 Gate D/parity/AVX2 suites + 8 real-path & stress suites (HF keys, BF16+FP32, INT8 head, MuSiQue JSON, 256-tok O(1) eviction, 16-client HTTP concurrency, 100K AVX2, static JAX/CUDA AST) | CI / pre-release regression & stress gate |

---

## Part 3: Full End-to-End Training Workflow (From Base Weights to Trained Adapter)

### Step 3.1: Download `Qwen/Qwen3.5-2B` and install hardware dependencies

Pin `transformers==5.23.0` strictly (version `5.24.0+` renames `past_key_values`/`cache_params` to `cache` and breaks older cache bridges).

```bash
# On GPU training host (1x L4 24GB, 1x A100 80GB, or 1x H100 80GB):
pip install -r requirements-gpu.txt
pip install flash-attn==2.8.3.post2 --no-build-isolation   # sm_80+ ONLY (do NOT install on T4 sm_75)
pip install flash-linear-attention

# Download Qwen/Qwen3.5-2B locally (model.safetensors + config.json + tokenizer)
huggingface-cli download Qwen/Qwen3.5-2B --local-dir ./models/Qwen3.5-2B
```

On **Kaggle TPU v5e-8 ($0 primary)** instead:
```bash
pip install -r requirements-tpu.txt
python scripts/train_tpu_v5e8.py --check-env
```

### Step 3.2: Run Day-1 Dual Verification Gates (Before Spending Training Hours)

```bash
# 1. Verify real safetensors loading (visual.* & mtp.* stripped -> 1,881,825,088 params),
#    512->1024 4-tap carry-over (<1e-5 FP32), and JAX<->PyTorch parity (<1e-4 on TPU):
python scripts/day1_tpu_v5e8_verify.py --mode hf \
    --config ./models/Qwen3.5-2B/config.json \
    --safetensors ./models/Qwen3.5-2B/model.safetensors-00001-of-00001.safetensors

# 2. Verify BUG-04 quantization manifest (36/36 in_proj_a/b FP16-locked),
#    M in {1,8,32,64} linear throughput, and N>=10,000 Fail-Fast LSH Recall@15 >= 0.85:
python scripts/day1_t4_lsh_quant_verify.py --n-distractors 10000
```

> **Fail-Fast Rule:** If real Layer #11 `SpecTemp-SimHash256` misses `Recall@15 >= 0.85` on `N >= 10,000` distractors due to query-document asymmetry, call `SpecTempSimHash256.fit_infonce_with_orth_rotation(...)` (~10 min on 1 GPU) before freezing `W_LSH`. The Haar-random `R_orth in O(256)` preserves `50%` bit balance and `<= 256` keys/bucket.

### Step 3.3: Prepare Stage A and Stage B Datasets

1. **Stage A (30M-50M tokens, anti-overfitting mix):** Prepare two JSONL files (`{"text": "..."}` per line):
   - `data/reasoning.jsonl` (70-80%: OpenR1-Math, GSM8K-CoT, coding traces)
   - `data/general.jsonl` (20-30%: FineWeb-Edu / general QA — mandatory to prevent math-trace overfitting and frozen-Coda drift).
2. **Stage B (70M-100M tokens, MuSiQue leakage guard):**
   - Pass `--musique-train-json` and `--musique-dev-test-seeds data/dev_test_singlehop_questions_v1.0.json` to `scripts/train_stage_b.py` so every dev/test single-hop seed ID and question string is automatically stripped before training.

### Step 3.4: Run Stage A (Loop + Shared-KV/State Alignment)

```bash
# GPU PyTorch path (1x L4 24GB / 1x H100 80GB / 1x A100 80GB):
python scripts/train_stage_a.py \
    --mode hf \
    --model-dir ./models/Qwen3.5-2B \
    --reasoning-jsonl data/reasoning.jsonl \
    --general-jsonl data/general.jsonl \
    --steps 2500 \
    --batch-size 2 \
    --seq-len 4096 \
    --chunk-size 512 \
    --lr 2e-4 \
    --general-ratio 0.25 \
    --save-every 250 \
    --out-dir checkpoints/stage_a
```

Inspect `checkpoints/stage_a/stage_a_summary.json`:
- Check `gate_b_drift.delta_ppl` on general text (WikiText / PG19).
- If `trigger_coda_lora_fallback` is `true`, re-run with `--enable-coda-lora` (adds `+917,512` Pass-Gated LoRA params on Coda layers `#20, #21` while keeping `pass_idx=0` DeltaNet/KV updates intact).

### Step 3.5: Run Stage B (Sub-DAG Compression + Eviction Recovery)

```bash
python scripts/train_stage_b.py \
    --mode hf \
    --model-dir ./models/Qwen3.5-2B \
    --stage-a-ckpt checkpoints/stage_a/adapter_stage_a_final.pt \
    --musique-train-json data/musique_train_v1.0.json \
    --musique-dev-test-seeds data/dev_test_singlehop_questions_v1.0.json \
    --steps 4000 \
    --batch-size 1 \
    --seq-len 8192 \
    --chunk-size 512 \
    --t-keep-train 1024 \
    --overflow-sim-slots 5 \
    --deltanet-reset-prob 0.5 \
    --lambda-kd 0.5 \
    --lambda-ptr 0.5 \
    --k-beam-warmup-steps 500 \
    --save-every 250 \
    --out-dir checkpoints/stage_b
```

Key v2.0.4 protections active automatically in Stage B:
- **BUG-05 fix:** `--t-keep-train 1024` physically evicts `>80%` of Full-Attention KV across 8K sequences while keeping contiguous `[sinks(16), recent(1008)]` buffers compatible with FlashAttention-2.
- **DeltaNet shortcut fix:** `--deltanet-reset-prob 0.5` decays/resets all 18 DeltaNet states at eviction boundaries so `CrossAttn_DAG` cannot cheat via short-range DeltaNet leakage.
- **Smooth `L_ptr`:** Uses valid-slot `ptr_logits` so child pointer gradients never hit `-inf` clamp cliffs before pass `t=0` converges.

---

## Part 4: Turning H-L2C-Adapter Into a Real Product (Step-by-Step)

This section translates the trained `12.54M`-parameter adapter (`25.07 MB` FP16) into a production service capable of serving **up to `B = 64` concurrent 128K-context sessions** on a single `15.00 GiB` Tesla T4 or `24 GiB` L4 GPU backed by a `10^4-10^6`-node persistent corporate/domain knowledge corpus.

### Product Step 1: Build Your Domain External Memory Corpus Index (Offline)

Prepare your product's knowledge base (support docs, codebase chunks, legal PDFs, customer history, or Wikidata/enterprise KG triples) as a JSONL file (`{"text": "..."}` per document):

```bash
python scripts/build_external_corpus_index.py \
    --mode jsonl \
    --input-jsonl data/product_knowledge.jsonl \
    --model-dir ./models/Qwen3.5-2B \
    --adapter-ckpt checkpoints/stage_b/adapter_stage_b_final.pt \
    --out-dir artifacts/product_corpus
```

What this produces in `artifacts/product_corpus/`:
- `corpus_index.npz`: 2-tier tree (`parents` + `4` child leaves per parent) **already pre-compressed once to `768`-dim FP16** (BUG-02 fix — `2.67x` smaller RAM and PCIe footprint, **0 GPU projection FLOPs at serving time**).
- `lsh_weights_fp16.pt` (`1.05 MB`): frozen `SpecTemp-SimHash256` projection fitted to your corpus's Layer #11 spectrum.
- `index_manifest.json` & `chunk_metadata.json`: node counts, verified self-retrieval latency, and human-readable previews.

**Sizing guide for your corpus:**
- `N = 10,000` parents (`40,000` chunks ≈ 20M tokens): `~75 MB` host RAM (pre-compressed 768-dim FP16), `~40 us` AVX2 scan at `B=1`.
- `N = 100,000` parents (`400,000` chunks ≈ 200M tokens): `~750 MB` host RAM, `~450 us` AVX2 scan + 1-Phase gather at `B=64`.
- `N = 1,000,000` parents (`4M` chunks ≈ 2B tokens): `~7.5 GB` host RAM (fits easily on any 32 GB server CPU).

### Product Step 2: Export Clean Serving Artifacts and Quantize the Frozen Backbone

```bash
python scripts/export_and_serve.py \
    --mode hf \
    --model-dir ./models/Qwen3.5-2B \
    --adapter-ckpt checkpoints/stage_b/adapter_stage_b_final.pt \
    --corpus-dir artifacts/product_corpus \
    --export-dir artifacts/production_release \
    --smoke-test
```

This writes `artifacts/production_release/`:
1. `adapter_v204_fp16.pt` (**`25.07 MB`**) — keep in FP16/BF16 (never W4-quantize `r=16` LoRA weights).
2. `lsh_weights_fp16.pt` (**`1.05 MB`**) — frozen Layer #11 LSH hash projection.
3. `quant_manifest.json` — exact per-layer quantization map enforcing **BUG-04**:
   - **W4 group-128** (Marlin W4A16 for low-batch `M=1,8` or Humming W4A8/W4A16 for high-batch `M=32,64` on T4/L4): offline-split `in_proj_q` (`2048x2048`), `in_proj_kv` (`4096x2048`), `in_proj_z`, `out_proj`, `q/k/v/o_proj`, MLP `gate/up/down`.
   - **FP16-locked**: all 36 `in_proj_a`/`in_proj_b` (`N=16`) SSM control projections, `embed_tokens`, and all adapter weights.
   - **INT8 untied (or FP16)**: `lm_head` selected after your Day-1 `Delta PPL` verification.
   - **FP32-locked**: `conv1d`, `A_log`, `dt_bias`, `RMSNorm`/`RMSNormGated`, and DeltaNet `recurrent_state` + width-4 `conv_state`.

### Product Step 3: Choose the Right Hardware Memory Tier (BUG-03 Policy)

| Deployment Scenario | Total Corpus Size (Pre-Compressed 768-dim FP16) | Recommended Memory Tier |
|---|---|---|
| Single-tenant / small doc store (`<= 128 MiB`, e.g., `B=64` self-session evicted pools at `23.25 MiB`) | `< 128 MiB` | **VRAM-Resident Fast Path:** keep static pool directly in GPU GDDR6 (`~15 us` read, zero PCIe DMA, monolithic CUDA graph). |
| Multi-tenant / enterprise knowledge base (`N = 10^4-10^6` nodes, `75 MB-7.5 GB`) served at `B = 16-64` on 1x T4 (`15.00 GiB`) or 1x L4 (`24 GiB`) | `128 MiB - 8 GiB` | **2-Tier CPU-PCIe-GPU Alt B Path:** host RAM + compiled C++17 AVX2 LSH + `cpp/t4_spinpoll_bridge.cu` 1-Phase `15P+60C` `cudaMemcpy2DAsync` into 128-slot `M_DAG[1..75]`. |

On a CUDA T4 (`sm_75`) production node, compile the CUDA out-of-GIL spin-poll bridge once:
```bash
make build-t4-cuda
```

### Product Step 4: Deploy the OpenAI-Compatible Serving API (Bare Metal or Docker)

**Option A — Run directly on a GPU/CPU host:**
```bash
python scripts/export_and_serve.py \
    --mode hf \
    --model-dir ./models/Qwen3.5-2B \
    --adapter-ckpt artifacts/production_release/adapter_v204_fp16.pt \
    --corpus-dir artifacts/product_corpus \
    --export-dir artifacts/production_release \
    --host 0.0.0.0 \
    --port 8000
```

**Option B — Build and deploy via Docker (`Dockerfile` included):**
```bash
docker build -t hl2c-adapter:v2.0.4 .
docker run --gpus all -p 8000:8000 \
    -v $(pwd)/models/Qwen3.5-2B:/data/model:ro \
    -v $(pwd)/artifacts:/data/artifacts:ro \
    hl2c-adapter:v2.0.4 \
    --mode hf --model-dir /data/model \
    --adapter-ckpt /data/artifacts/production_release/adapter_v204_fp16.pt \
    --corpus-dir /data/artifacts/product_corpus \
    --host 0.0.0.0 --port 8000
```

**Query the live API (OpenAI-compatible JSON):**
```bash
# Health check
curl http://localhost:8000/health

# Standard SubDAG-Loop request (R=2 + external memory)
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Summarize all Q3 supplier SLA breaches across our policy archive."}],
    "num_loops": 2,
    "use_external_memory": true,
    "max_tokens": 256
  }'

# Dynamically add new domain documents into the live AVX2 index without restart
curl -X POST http://localhost:8000/v1/memory/upsert \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      "Q4 Supplier Amendment: latency SLA tightened from 99.9% to 99.95%.",
      "Incident 2026-11: EU region failover verified under 12 seconds."
    ]
  }'

# Zero-overhead stock kill-switch (R=1, empty M_DAG -> bit-exact Qwen/Qwen3.5-2B!)
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Format this JSON cleanly."}],
    "num_loops": 1,
    "use_external_memory": false,
    "max_tokens": 128
  }'
```

### Product Step 5: Production Architecture Patterns & Operational Guardrails

1. **Dynamic Request Routing (`R=1` vs. `R=2`):**
   - Route simple formatting/classification/short-chat traffic to `num_loops=1, use_external_memory=false`. Because the 4-State Truth Table bypasses OrthoInj, LoRA, and CrossAttn_DAG completely (`max|Delta logits| == 0.0`), simple prompts pay **0% extra compute** and serve exact frozen `Qwen/Qwen3.5-2B`.
   - Route deep reasoning, multi-hop QA, and long-context (`> 4K` tokens) traffic to `num_loops=2, use_external_memory=true`.
2. **Multi-Tenant Adapter Hot-Swapping (25 MB per Tenant):**
   - Because the `1.882B` backbone is **100% frozen** and shared across all customers, each enterprise tenant needs only its own **`25.07 MB` `adapter_v204_fp16.pt`** and its own isolated `corpus_index.npz` in host RAM—enabling dozens of domain-specialized long-context products on a single `$0.70-$0.94/hr` L4 or T4 GPU.
3. **Instant Production Rollback & A/B Canarying:**
   - Setting `num_loops=1, use_external_memory=false` acts as a zero-restart, bit-exact kill switch back to stock `Qwen/Qwen3.5-2B` without reloading weights.
4. **Corpus Freshness & Nightly Compaction:**
   - New documents created during the day append to working-session slots (`104..127`) or a delta AVX2 shard; run `scripts/build_external_corpus_index.py` nightly to compact and re-check `Recall@15 >= 0.85` and `max_bucket_keys <= 256`.
5. **Production Monitoring SLIs to Alert On:**
   - **Latency:** `prefetch_us` (`<= 80 us` at `B=1`, `<= 700 us` at `B=64`), TTFT, and TPOT at 128K (`>= 1.45x` faster than Stock AR on T4).
   - **Memory:** Per-request `cache_bytes` must stay strictly flat (`<= 67.8 MiB` + `192.5 KiB` 128-slot `M_DAG`) regardless of sequence length `T`.
   - **Quality:** Periodic canary eval comparing `R=1` vs `R=2` general-text PPL (Gate B) and domain multi-hop Recall@15 (Gate C).
   - **Optional Speculative Decoding:** If enabling DFlash + NarrowSpec, enforce `DFlashBoundaryFlushGuard` (`M=1` flush on every `chunk_evict` / `session_close` boundary) to preserve 100% FP32 AR equivalence.

### Product Step 6: Production Hardening Checklist (Required Before External Multi-User Launch)

The packaged `scripts/export_and_serve.py` is a **zero-dependency reference server** suitable for local validation, internal demos, and single-tenant staging. Before exposing it to high-QPS external customers, complete these five production engineering items on your target GPU host:

1. **Pass All Target-Hardware Day-1 & Quality Gates:** Run `day1_tpu_v5e8_verify.py --mode hf`, `day1_t4_lsh_quant_verify.py`, and Gate B/C/A benchmarks on real `Qwen/Qwen3.5-2B` weights and verify `B=64` p99 AVX2 latency on dedicated (unshared) pinned CPU cores (`taskset` / `OMP_PROC_BIND=close`).
2. **Pack W4 Quantized Backbone Kernels:** Use `artifacts/production_release/quant_manifest.json` to pack the frozen `W4_group128` linear layers for Marlin (low-batch `M=1,8`) or Humming (`M=32,64`) while leaving all 36 `in_proj_a`/`in_proj_b` projections and the `25.07 MB` adapter in FP16.
3. **Replace Stdlib HTTP Server With Continuous-Batching CUDA Graphs:** `ThreadingHTTPServer` serializes GPU forward calls under a single `threading.Lock`. For `B=16-64` concurrent users on a Tesla T4/L4, integrate `T4SubDAGRunner` + the compiled `extern "C"` CUDA spin-poll bridge (`cpp/libhl2c_t4_bridge.so`) into a continuous-batching serving engine (e.g., FastAPI/Uvicorn + async micro-batcher or a custom vLLM/SGLang worker capturing the 2 static CUDA graphs).
4. **Add API Security & Multi-Tenant Isolation:** Put TLS termination, API-key/JWT authentication, per-tenant rate limiting, request timeouts, and input length limits in front of `/v1/chat/completions` and `/v1/memory/upsert`.
5. **Persist Live Upserts:** `/v1/memory/upsert` updates the in-memory `AVX2SubDAGIndex` dynamically; add a write-ahead log (WAL) or object-store snapshot job so live upserts survive container restarts before nightly compaction.
