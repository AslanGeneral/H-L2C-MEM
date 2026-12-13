# H-L2C-Adapter v2.0.4 (SubDAG-Loop Global Adapter)

Audit-patched implementation and training/serving reference codebase for **H-L2C-Adapter v2.0.4** over 100% frozen `Qwen/Qwen3.5-2B` (`1,881,825,088` frozen text-only params + `12,535,077` trainable adapter params = `0.67%`, `25.07 MB` FP16), addressing all 10 bugs and specification gaps identified in the audit of `H-L2C-Adapter v2.0.3-FINAL`.

**Start Here:**
- Step-by-step usage, hardware verification gates & productization guide: [`docs/TUTORIAL-USE-AND-PRODUCTIZE.md`](docs/TUTORIAL-USE-AND-PRODUCTIZE.md)
- Complete v2.0.3 -> v2.0.4 bug registry & 128-slot `M_DAG` memory map: [`docs/hl2c-v204-bug-registry.md`](docs/hl2c-v204-bug-registry.md)

## 60-Second Quickstart (Local CPU + AVX2 Verification)

```bash
pip install -e .
make build-avx2      # Compile C++17 AVX2 VPSHUFB+VPSADBW + OpenMP LSH engine
make test            # Run all 7 Gate D suites + all 8 stress & real-path suites (15 total)
make verify-day1     # Run Day-1 synthetic TPU and T4/LSH/INT8-head verifiers
make smoke-all       # Run Stage A -> Stage B -> Corpus Index -> Export & API server smoke test
```

## Verification Coverage & Unverified Hardware Scope

Be explicit about what has been verified locally vs. what still requires target GPU/TPU hardware:

| Area | Status | Evidence / Remaining Requirement |
|---|---|---|
| Exact `Qwen/Qwen3.5-2B` parameter accounting (`1,881,825,088` frozen + `12,535,077` trainable + `917,512` Coda LoRA) & HF safetensors key mapping (`visual.*`/`mtp.*` strip + offline `in_proj_qkv` split) | **Verified locally (CPU)** | Meta-device audit + bit-exact (`0.0`) strict state-dict load against verbatim keys from `Qwen/Qwen3.5-2B/model.safetensors.index.json` |
| Gate D(i)/(ii)/(iv)/(vi), BUG-01 Alt B 128-slot parity (`2.86e-5` vs `3.777` legacy drift), mixed BF16-backbone + FP32-adapter Stage A/B training, `UntiedInt8Linear` (`delta_nll=0.00065`), MuSiQue JSON + leakage filter + Stage 0 `h11` extraction | **Verified locally (CPU, `tiny_24l` 24L topology)** | All 7 Gate D suites + stress tests 1–4 pass on PyTorch 2.15 CPU |
| Long-context `O(1)` eviction (`256` tokens = `8x T_keep=32`, bit-exact sinks), 16 concurrent HTTP clients + `/v1/memory/upsert`, compiled C++17 AVX2 LSH (`N=10K/100K`, 500 `B=1` + 20 `B=64` queries) | **Verified locally (4-vCPU AVX2 CPU)** | Stress tests 5–7 pass; note `B=64` p99 tail spike (`~8.1 ms`) under shared 4-vCPU OS contention (`p50=592 us`) |
| Full `4.57 GB` `Qwen/Qwen3.5-2B` weights (`--mode hf`), CUDA FA2 / `fla` `chunk_gated_delta_rule` / `sm_75` Triton Split-KV / `cpp/t4_spinpoll_bridge.cu`, W4 Marlin/Humming kernels | **Implemented — NOT yet hardware-verified** | No GPU or `transformers==5.23.0` installed on build host; run `day1_tpu_v5e8_verify.py --mode hf`, `day1_t4_lsh_quant_verify.py`, and `make build-t4-cuda` on target GPU |
| Kaggle TPU v5e-8 JAX 24-layer forward, `deltanet_tpu.chunk_gdn`, Pure DP=8 training & JAX->PyTorch export | **Implemented (0 stubs, AST-verified) — NOT yet TPU-verified** | No JAX/TPU on build host; run Day-1 JAX<->PyTorch parity (`< 1e-4`) on Kaggle TPU v5e-8 (Python 3.12) before long training |
| Full 100M–150M token convergence (Gate B GSM8K/MATH-500/WikiText, Gate C MuSiQue/LongBench, Gate A 1x T4 128K wall-clock speedup) | **Requires training run** | Execute Week-1 through Week-4 schedule in `docs/TUTORIAL-USE-AND-PRODUCTIZE.md` |
| Multi-user high-QPS production serving hardening | **Reference HTTP server included** | `export_and_serve.py` uses Python stdlib `ThreadingHTTPServer` (serialized inference lock) and FP16/FP32 PyTorch; before external high-QPS production, integrate W4 quantized kernels, continuous-batching CUDA graphs, auth/rate limits, and persistent vector-store WAL/replication |

## Repository Layout

- `docs/TUTORIAL-USE-AND-PRODUCTIZE.md` — Step-by-step usage, hardware gates, and productization guide.
- `docs/hl2c-v204-bug-registry.md` — Audited registry of BUG-01 through BUG-10 and locked 128-slot `M_DAG` layout.
- `hl2c_adapter/` — Frozen PyTorch backbone with FA2/`fla`/`sm_75` dispatch & `UntiedInt8Linear` (`backbone_pt.py`), 128-slot Alt B memory buffer & `SpecTempSimHash256` (`subdag_memory.py`), mixed-precision-safe trainable adapter (`adapter_pt.py`), config (`config.py`), runtime (`runtime/`), full 24-layer JAX TPU v5e-8 stack (`jax_tpu/`), and Stage A/B training & real MuSiQue/JSONL data loaders (`training/`).
- `cpp/` — C++17 AVX2 LSH + 1-Phase `15P+60C` gatherer (`avx2_lsh_index.{hpp,cpp}`) and Tesla T4 `sm_75` out-of-GIL CUDA spin-poll bridge with `extern "C"` ABI exports (`t4_spinpoll_bridge.cu`).
- `scripts/` — CLI entrypoints:
  - `day1_tpu_v5e8_verify.py` & `day1_t4_lsh_quant_verify.py`
  - `train_stage_a.py`, `train_stage_b.py`, `train_tpu_v5e8.py`
  - `build_external_corpus_index.py`
  - `export_and_serve.py` (`25.07 MB` FP16 exporter + reference OpenAI-compatible HTTP API with `/v1/memory/upsert`)
  - `audit_hl2c_v203.py` & `estimate_platform_budget.py`
- `tests/` — `test_gate_d_and_system.py` (7 Gate D/parity/AVX2 suites) and `test_stress_and_real_paths.py` (8 real-path & stress suites).
- `pyproject.toml`, `requirements-gpu.txt`, `requirements-tpu.txt`, `Makefile`, `Dockerfile` — Packaging, pinned dependencies (`transformers==5.23.0`), and container build.
