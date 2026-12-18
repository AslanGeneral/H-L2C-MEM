# H-L2C v2.2 — User Guide & Adapter Attachment Manual

This guide explains how the **H-L2C v2.2** core runtime works, what every file in this repository does, and how to attach the pre-trained FP16 adapter ([`weights/adapter_v204_fp16.pt`](weights/adapter_v204_fp16.pt), `12,535,077` trainable parameters, `25.1 MB`) onto frozen `Qwen/Qwen3.5-2B` (`1,881,825,088` text parameters) for CPU verification and GPU inference.

> **Base Model Weights (`Qwen/Qwen3.5-2B`, ~4.5 GB)**: Base weights are **not** bundled in this repository so every file remains strictly under `26 MB` (no Git LFS required). When you run any GPU loader or CLI command without `--model-dir`, `resolve_model_dir()` automatically downloads `Qwen/Qwen3.5-2B` from Hugging Face into `hf_cache/Qwen3.5-2B/`.

---

## 1. How the H-L2C v2.2 Adapter System Works

### 1.1 Hybrid 3:1 Backbone Topology (`Qwen/Qwen3.5-2B`)
`Qwen/Qwen3.5-2B` has **24 interleaved Hybrid 3:1 layers**:
- **18 Gated DeltaNet layers** (linear recurrent layers): maintain constant-size recurrent states (`recurrent_state`) plus a width-4 FP32 causal convolution state (`conv_state`).
- **6 Full-Attention GQA layers** at indices `{3, 7, 11, 15, 19, 23}`: `num_attention_heads=8`, `num_key_value_heads=2`, `head_dim=256`, output gating (`attn_output_gate=True`), and partial RoPE (`partial_rotary_factor=0.25`, `rotary_dim=64`).

### 1.2 4-Stage `SubDAGLoopModel` Adapter Architecture
`SubDAGLoopModel` loads the unmodified `Qwen/Qwen3.5-2B` weights as a **100% frozen** trunk and attaches lightweight adapter branches across 4 stages:
1. **Stage 0 — Frozen Prelude (`Layers 0..11`)**: Runs once per forward call (`torch.no_grad()`), producing anchor representation `h11`.
2. **Stage 1 — Looped Core (`Layers 12..19`, `num_loops = R ∈ {1, 2}`)**:
   - **Pass `t = 0`**: Executes the exact frozen backbone layers and writes KV cache and DeltaNet states.
   - **Pass `t = 1`** (when `R = 2`): Applies `OrthoInjWorkspaceEntry` (orthogonal residual injection anchored to `h11`) and 34-gate `PassGatedLoRALinear` (`q_proj`, `o_proj`, `out_proj`, `gate_proj`, `up_proj`, `down_proj` — strictly leaving `k_proj`, `v_proj`, `in_proj_kv`, `in_proj_a`, and `in_proj_b` frozen) while keeping KV and DeltaNet states read-only. If a populated `SubDAGBuffer` (`M_DAG`) is passed, Layer `#19` post-mixer runs `CrossAttnDAG` (`4Q / 2KV`) + `RecurrenceGate`.
3. **Stage 2 — Frozen Coda (`Layers 20..23`) + RMSNorm**: Vertical decoder block after the core loop.
4. **Stage 3 — Native `lm_head`**: Tied word embeddings producing next-token logits.

### 1.3 Runtime Execution Modes
You can switch between exact stock behavior and H-L2C v2.2 compression on the exact same loaded model instance:
- **`stock_r1` (`num_loops=1`, empty `M_DAG`)**: Hardware kill-switch. Bypasses `OrthoInj`, all 34 `PassGatedLoRALinear` gates (`gamma_{t=0} = 0`), and `CrossAttnDAG`, yielding bit-exact parity (`max |Δlogits| = 0.0`) with stock `Qwen/Qwen3.5-2B`.
- **`hl2c_r2` (`num_loops=2`, `FastContiguousKIVICache`)**: Official H-L2C v2.2 mode. Enables 2-loop core refinement alongside strictly `O(1)` GPU KV memory (`n_sink=16` attention sinks + smooth `page_size=64` eviction + contiguous 5D asymmetric KIVI `INT8`/`INT4` pages + `128`-token unquantized residual tail + optional `fp16`/`bf16` DeltaNet recurrent-state storage).

---

## 2. File-by-File Map

| Path | Role | When Used |
| --- | --- | --- |
| `run_hl2c.py` | Standalone CLI entrypoint (`--tiny-cpu` smoke test and real `Qwen/Qwen3.5-2B` inference) | Quick verification and CLI testing |
| `weights/adapter_v204_fp16.pt` | Pre-trained FP16 adapter checkpoint (`12.54M` params, `25.1 MB`) | Attached in `hl2c_r2` mode |
| `hl2c_adapter/__init__.py` | Package init exporting `Qwen35TextConfig`, `HL2CAdapterConfig` | Imported by user/loader code |
| `hl2c_adapter/config.py` | `Qwen35TextConfig` (`from_hf_json`, `tiny_24l`), `HL2CAdapterConfig` | Model & adapter configuration |
| `hl2c_adapter/backbone_pt.py` | Frozen 24-layer `Qwen3_5TextBackbone`, `HybridKVCache`, HF safetensors loader (`load_from_hf_state_dict`) | Core model backbone and `R=1` cache |
| `hl2c_adapter/adapter_pt.py` | `SubDAGLoopModel`, `OrthoInjWorkspaceEntry`, `PassGatedLoRALinear`, `CrossAttnDAG`, `DualCompressor` | Core looped adapter wrapper |
| `hl2c_adapter/subdag_memory.py` | 128-slot `SubDAGBuffer`, `SpecTempSimHash256`, `build_two_tier_tree_zero_flops` | Hierarchical `M_DAG` memory buffer |
| `hl2c_adapter/lossless_page_router.py` | `EvictedPageStore`, `PageRecord`, `BM25Index`, `SubDAGLosslessPageRouter` | Tier-2 CPU page storage & lexical index |
| `hl2c_adapter/runtime/__init__.py` | Runtime package marker | Imported by `backbone_pt.py` |
| `hl2c_adapter/runtime/triton_splitkv_sm75.py` | Optional Triton Split-KV decode kernel for `sm_75` with automatic PyTorch SDPA fallback | Automatically invoked on Turing `seq_len=1` decode |
| `hl2c_v22/__init__.py` | Top-level v2.2 exports (`load_hl2c_v22`, `generate_hl2c_v22`, `FastContiguousKIVICache`, etc.) | Primary Python import surface |
| `hl2c_v22/loader.py` | Standalone `load_hl2c_v22()`, `generate_hl2c_v22()`, `resolve_model_dir()`, `resolve_adapter_ckpt()` | Attaching adapter & running O(1) generation |
| `hl2c_v22/kv_cache_v22.py` | Reference `KIVIHybridKVCache` (`INT8`/`INT4` per-channel Key / per-token Value, Pre-RoPE offload) | Reference implementation & `_pack_u4/_unpack_u4` |
| `hl2c_v22/kv_cache_v22_fast.py` | Production `FastContiguousKIVICache` (zero-loop 5D paged KIVI + DeltaNet half-precision state patch) | Official Tier-1 `O(1)` GPU inference cache |
| `hl2c_v22/subdag_v22.py` | `SubDAGv22Router`, `CenterRadiusParentIndex`, `PLSSConcisePostprocessor` | Tier-2 Sub-DAG routing & entity canonicalization |
| `hl2c_v22/turing_sm75_patch.py` | Chunked WY DeltaNet (`C=64` FP32), Turing/Ampere SDPA probing, FP16 DeltaNet clamp telemetry, `batched_greedy_generate_exact` | Hardware compatibility & batched exact decode |
| `requirements.txt` | Minimal runtime dependencies (`torch`, `transformers>=5.0.0`, `safetensors`, `huggingface_hub`, `numpy`) | Environment installation |
| `pyproject.toml` | Setuptools package config for `pip install -e .` | Editable installation |
| `README.md` / `GUIDE.md` / `.gitignore` | Quickstart, full manual, and Git ignore rules | Documentation & GitHub hygiene |

---

## 3. Installation & Hardware Compatibility

### 3.1 Python Environment Setup
Requires Python `>=3.10`.

```bash
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

# Optional: editable install so `hl2c_adapter` and `hl2c_v22` import from any working directory
pip install --no-deps -e .
```

If downloading `Qwen/Qwen3.5-2B` from Hugging Face on a cloud instance, optionally export `HF_TOKEN` to avoid Hub rate limits:

```bash
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxx
```

### 3.2 Hardware Compatibility Matrix

| Hardware Class | Examples | Auto Precision | Recommended `--chunk-size` | Notes |
| --- | --- | --- | :---: | --- |
| **CPU Only** | Any x86_64 / ARM64 laptop or CI runner | `float32` | `64` | Run `python3 run_hl2c.py --tiny-cpu` (~3s, zero GPU, no model download) |
| **Turing 15–16 GB (`sm_75`)** | NVIDIA Tesla T4, RTX 2080 Ti | **Native `float16`** (`EFFICIENT_ATTENTION`) | **`128`** | `load_hl2c_v22()` guards against PyTorch 2.11's emulated BF16 check (`capability[0] >= 8`). Use `chunk_size=128` to avoid ~5.2 GiB prefill activation spikes on 15–16 GB VRAM |
| **Ampere / Ada 24 GB (`sm_80–89`)** | NVIDIA L4, RTX 3090, RTX 4090, A10G | **Native `bfloat16`** | `512` (or `128` at high batch) | Full native BF16 tensor cores |
| **Datacenter 80 GB (`sm_80 / sm_90`)** | NVIDIA A100 80GB, H100 80GB | **Native `bfloat16`** | `512` | Supports FlashAttention-2 / `flash-linear-attention` if installed |

---

## 4. Step-by-Step: Attaching the Adapter & Testing

### 4.1 Step 1 — Zero-GPU CPU Smoke Test
Before touching a GPU or downloading `Qwen/Qwen3.5-2B`, verify the entire attachment pipeline locally on CPU using `Qwen35TextConfig.tiny_24l()` (exact 24-layer 3:1 topology at tiny width):

```bash
python3 run_hl2c.py --tiny-cpu
```

You can also test 4-bit KIVI packing and FP16 DeltaNet state storage on CPU:

```bash
python3 run_hl2c.py --tiny-cpu --kv-bits 4 --deltanet-dtype fp16
```

Expected output format:

```text
[TuringSDPA] {'device': 'cpu', 'is_sm75': False, ... 'active_sdpa_backend': 'CPU_SDPA'}
[TINY-CPU PASS] backend=CPU_SDPA
  R=1 logits shape=(1, 96, 256) | cache={...}
  R=2 logits shape=(1, 96, 256) | evicted=... | cache={...}
```

This confirms that `SubDAGLoopModel`, `apply_turing_sm75_patches`, `HybridKVCache` (`R=1`), `FastContiguousKIVICache` (`R=2`), and `evict_full_kv_if_needed` all execute cleanly with finite logits.

### 4.2 Step 2 — CLI Inference Testing on `Qwen/Qwen3.5-2B` (GPU)

Run **official H-L2C v2.2** (`R=2`, KIVI-INT8, `T_keep=1024`, `chunk_size=128`):

```bash
python3 run_hl2c.py \
  --mode hl2c_r2 \
  --t-keep 1024 \
  --kv-bits 8 \
  --deltanet-dtype fp32 \
  --chunk-size 128 \
  --max-new-tokens 128 \
  --prompt "Explain why O(1) KV caching matters for long-context serving."
```

Run **ultra-low-VRAM configuration** (KIVI-INT4 + half-precision DeltaNet state; use `fp16` on T4 `sm_75`, or `bf16` on L4/RTX/A100/H100 `sm_80+`):

```bash
python3 run_hl2c.py \
  --mode hl2c_r2 \
  --t-keep 1024 \
  --kv-bits 4 \
  --deltanet-dtype fp16 \
  --chunk-size 128 \
  --chat-template \
  --prompt "Summarize how Hybrid 3:1 Gated DeltaNet and Full-Attention caches differ."
```

Compare against the **stock `Qwen/Qwen3.5-2B` kill-switch (`R=1`)**:

```bash
python3 run_hl2c.py \
  --mode stock_r1 \
  --max-new-tokens 128 \
  --prompt "Explain why O(1) KV caching matters for long-context serving."
```

Useful optional flags:
- `--model-dir /path/to/local/Qwen3.5-2B`: load offline weights without hitting Hugging Face Hub.
- `--adapter-ckpt /path/to/custom_adapter.pt`: attach a custom checkpoint instead of `weights/adapter_v204_fp16.pt`.
- `--chat-template`: wrap `--prompt` with `tokenizer.apply_chat_template(...)`.

### 4.3 Step 3 — Attaching the Adapter in Your Python Code (High-Level API)

`hl2c_v22` provides `load_hl2c_v22()` and `generate_hl2c_v22()` for direct integration:

```python
from hl2c_v22 import generate_hl2c_v22, load_hl2c_v22

# 1. Load Qwen/Qwen3.5-2B (downloads once into hf_cache/ if absent), attach weights/adapter_v204_fp16.pt,
#    select native float16 (sm_75) or bfloat16 (sm_80+), and apply WY DeltaNet + SDPA patches.
model, tokenizer, info = load_hl2c_v22(
    model_id="Qwen/Qwen3.5-2B",
    model_dir=None,        # or "/path/to/local/Qwen3.5-2B"
    adapter_ckpt=None,     # defaults to weights/adapter_v204_fp16.pt
    load_adapter=True,
    apply_patches=True,
)
print("Device / dtype:", info["device"], info["dtype"])
print("SDPA backend  :", info["turing_info"]["active_sdpa_backend"])
print("Loaded params :", info["load_stats"])

# 2. Generate with H-L2C v2.2 (R=2, FastContiguousKIVICache)
res = generate_hl2c_v22(
    model,
    tokenizer,
    "Explain the difference between Gated DeltaNet and Full-Attention layers.",
    mode="hl2c_r2",
    t_keep=1024,
    kv_bits=8,             # 4, 8, or 16
    deltanet_dtype="fp32", # "fp32", "fp16", or "bf16"
    chunk_size=128,        # use 128 on 15-16 GB GPUs
    max_new_tokens=128,
    use_chat_template=True,
)
print(res["text"])
print(f"Elapsed: {res['elapsed_s']:.2f}s | Generated: {res['generated_tokens']} tok")
print("Cache bytes:", res["cache_summary"])
```

### 4.4 Step 4 — Manual Low-Level Attachment & Custom Generation Loop

If you are integrating `SubDAGLoopModel` and `FastContiguousKIVICache` directly into an existing inference engine or custom serving loop, follow this exact sequence:

```python
from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache
from hl2c_v22.loader import resolve_adapter_ckpt, resolve_model_dir
from hl2c_v22.turing_sm75_patch import apply_turing_sm75_patches

# 1. Resolve paths
model_dir = resolve_model_dir("Qwen/Qwen3.5-2B")
adapter_ckpt = resolve_adapter_ckpt()

# 2. Build skeleton (frozen backbone + trainable adapter modules)
tc = Qwen35TextConfig.from_hf_json(model_dir / "config.json")
ac = HL2CAdapterConfig(mdag_slots=128, enable_coda_lora=False)
model = SubDAGLoopModel(tc, ac)

# 3. Load Qwen/Qwen3.5-2B safetensors (automatically strips visual.* and mtp.*, splits in_proj_qkv)
state = {}
for sf in sorted(model_dir.glob("*.safetensors")):
    state.update(load_file(str(sf)))
load_stats = model.backbone.load_from_hf_state_dict(state, strict=True)

# 4. Select hardware-safe dtype (never allow PyTorch 2.11 emulated BF16 on Turing sm_75)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
has_native_bf16 = (
    dev.type == "cuda"
    and torch.cuda.get_device_capability(dev)[0] >= 8
    and torch.cuda.is_bf16_supported()
)
dtype = torch.bfloat16 if has_native_bf16 else (torch.float16 if dev.type == "cuda" else torch.float32)
model = model.to(device=dev, dtype=dtype).eval()

# 5. Attach pre-trained FP16 adapter weights
ckpt = torch.load(adapter_ckpt, map_location=dev, weights_only=False)
sd = ckpt.get("adapter_state_dict", ckpt)
sd_cast = {
    k: (v.to(device=dev, dtype=dtype) if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
    for k, v in sd.items()
}
model.load_state_dict(sd_cast, strict=False)

# 6. Apply WY chunked DeltaNet + SDPA + half-precision DeltaNet telemetry patches
turing_info = apply_turing_sm75_patches(model.backbone)
tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

# 7. Instantiate O(1) FastContiguousKIVICache and run chunked prefill + greedy decode
t_keep = 1024
page_size = 64
chunk_size = 128

cache = FastContiguousKIVICache(
    model.text_cfg,
    n_sink=16,
    t_keep=t_keep,
    page_size=page_size,
    kv_bits=8,
    residual_len=128,
    deltanet_state_dtype="fp32",
)

prompt_ids = tokenizer.encode("Explain Hybrid 3:1 memory hierarchy.", return_tensors="pt").to(dev)
with torch.no_grad():
    seq_len = int(prompt_ids.shape[1])
    out = None
    for s in range(0, seq_len, chunk_size):
        c_ids = prompt_ids[:, s : min(s + chunk_size, seq_len)]
        out = model(c_ids, cache=cache, num_loops=2, compute_logits=(s + chunk_size >= seq_len))
        cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)

    eos_id = getattr(tokenizer, "eos_token_id", None)
    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen_ids = []
    for _ in range(64):
        tid = int(next_tok.item())
        if eos_id is not None and tid == eos_id:
            break
        gen_ids.append(tid)
        out = model(next_tok, cache=cache, num_loops=2, compute_logits=True)
        cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

print(tokenizer.decode(gen_ids, skip_special_tokens=True))
print(cache.clone_state_summary())
```

> **Important Contract**: `FastContiguousKIVICache` does **not** trigger eviction automatically inside `model.forward()`. Always call `cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)` after **every prefill chunk** and **every decode step** to enforce strict `O(1)` memory residency.

### 4.5 Step 5 — Verifying `R=1` Kill-Switch Parity & Exact Batched Decode

**Check `R=1` Kill-Switch vs `R=2` on the same loaded model:**

```python
from hl2c_adapter.backbone_pt import HybridKVCache
from hl2c_v22 import FastContiguousKIVICache

ids = tokenizer.encode("2 + 2 =", return_tensors="pt").to(dev)
with torch.no_grad():
    out_r1 = model(ids, cache=HybridKVCache(model.text_cfg, n_sink=16, t_keep=16384), num_loops=1)
    out_r2 = model(ids, cache=FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=1024), num_loops=2)

print("R=1 top token:", tokenizer.decode([int(out_r1.logits[0, -1].argmax())]))
print("R=2 top token:", tokenizer.decode([int(out_r2.logits[0, -1].argmax())]))
```

**Run token-identical batched greedy decoding (`batched_greedy_generate_exact`):**
Prefills each prompt individually at `B=1` (preventing left-padding corruption of Gated DeltaNet recurrent states and KIVI pages), then executes lockstep batched decode guaranteed token-identical to `B=1`:

```python
from hl2c_v22 import FastContiguousKIVICache, batched_greedy_generate_exact

prompts = [
    "Explain why attention sinks stabilize evicted KV caches.",
    "Summarize the role of Gated DeltaNet in Qwen3.5-2B.",
]
prompt_ids_list = [tokenizer.encode(p, return_tensors="pt").to(dev) for p in prompts]

outputs = batched_greedy_generate_exact(
    model,
    tokenizer,
    prompt_ids_list,
    cache_factory=lambda _idx, _pids: FastContiguousKIVICache(
        model.text_cfg,
        n_sink=16,
        t_keep=1024,
        page_size=64,
        kv_bits=8,
        residual_len=128,
        deltanet_state_dtype="fp32",
    ),
    num_loops=2,
    t_keep=1024,
    page_size=64,
    max_new_tokens=64,
    batch_size=2,
)
for i, item in enumerate(outputs):
    print(f"[{i}] tokens={item['gen_tokens']} tpot_ms={item['tpot_ms_amortized']} -> {item['text']}")
```

---

## 5. Tier-2 Sub-DAG Page Routing (`SubDAGv22Router`)

When serving multi-document or long-context factual QA under a strict `T_keep = 1024` HBM cap, you can pair `FastContiguousKIVICache` with Tier-2 CPU page routing (`SubDAGv22Router`) so only the relevant `K <= 6` passages are selectively rematerialized through all 24 layers:

1. **Index text chunks in `EvictedPageStore`** (`hl2c_adapter.lossless_page_router`):
   ```python
   from hl2c_adapter.lossless_page_router import EvictedPageStore
   from hl2c_adapter.subdag_memory import SubDAGBuffer, build_two_tier_tree_zero_flops
   from hl2c_v22 import SubDAGv22Router
   from hl2c_v22.subdag_v22 import PLSSConcisePostprocessor

   store = EvictedPageStore()
   for idx, (parent_gid, child_gid, text) in enumerate(my_chunks):
       toks = tokenizer.encode(text, add_special_tokens=False)
       store.add_page(child_gid=child_gid, parent_gid=parent_gid, text=text, token_ids=toks, doc_order=idx)
   store.finalize_index()
   ```
2. **Pre-compress chunks via Prelude Layer `#11` and populate `SubDAGBuffer`**:
   - Encode chunks with `model.forward_prelude(chunk_ids)` -> pool `h11.mean(dim=1)` -> project to `d_dag = 768` with `model.compressor.compress_static(h11_pooled)`.
   - Group into parent/child hierarchy using `build_two_tier_tree_zero_flops(chunk_vecs_768, chunk_h11_raw, model.lsh)` (or `CenterRadiusParentIndex` from `hl2c_v22` for fast single-GEMV bounding-box parent retrieval `[c_P, r_P] @ [q, |q|]`), then load up to 15 parents + 60 children into `SubDAGBuffer` via `subdag_buf.load_static_subgraph_1phase(...)`.
3. **Route and selectively rematerialize inside `T_keep=1024`**:
   ```python
   router = SubDAGv22Router(model, tokenizer, store)
   routing = router.route_pages_v22(
       question_text="Which director helmed the film referenced in document B?",
       subdag_buf=subdag_buf,
       mode="hybrid_2hop_v22",
       top_k_total=6,
       t_keep=1024,
   )
   bounded_ids, chosen_pages, _ = router.build_concise_bounded_prompt(
       routing.selected_child_gids,
       question_text="Which director helmed the film referenced in document B?",
       t_keep=1024,
   )
   # Run bounded_ids through all 24 layers (`model(bounded_ids, num_loops=2, ...)`)
   ```
   - `SubDAGv22Router` automatically performs **Ghost-Free Early-Exit at Layer `#19`** (skipping Coda layers `20..23` and `lm_head` during routing) and **Question-First Hop-2 packing** (preventing question truncation at `max_length=512`).
   - Optionally use `PLSSConcisePostprocessor` (`register_pages(chosen_pages)` + `splice_and_clean(raw_pred)`) to resolve `<PTR_ID_k>` entity tokens and strip verbose boilerplate.

---

## 6. Troubleshooting & Common Pitfalls

| Symptom | Cause | Fix |
| --- | --- | --- |
| **CUDA OOM on 15–16 GB GPU (T4 / 4060 Ti)** during prefill | Large prefill `chunk_size=512` spikes activation buffers | Set `--chunk-size 128`, `--kv-bits 4`, or `--deltanet-dtype fp16` |
| **Very slow prefill on Tesla T4 (`sm_75`)** | Missing WY chunked DeltaNet / SDPA patches, or PyTorch 2.11 BF16 emulation | Always load via `load_hl2c_v22()` or call `apply_turing_sm75_patches(model.backbone)` and keep native `float16` on `sm_75` |
| **VRAM keeps growing during long generation** | Forgot explicit eviction step | Call `cache.evict_full_kv_if_needed(w_chunk=64, t_keep_override=t_keep)` after every prefill chunk and decode step |
| **Hugging Face Hub rate limit / download failure** | Unauthenticated `snapshot_download` | Set `export HF_TOKEN=...` or download `Qwen/Qwen3.5-2B` separately and pass `--model-dir /path/to/Qwen3.5-2B` |
| **Attribute / config errors loading `Qwen/Qwen3.5-2B`** | Outdated `transformers` version | Upgrade to `transformers>=5.0.0` (`pip install -r requirements.txt`) |
