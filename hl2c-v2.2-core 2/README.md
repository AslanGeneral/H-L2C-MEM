# H-L2C v2.2 — Core Runtime & Qwen3.5-2B Adapter

Minimal, production-ready core package for running **H-L2C v2.2** (`O(1)` KIVI KV cache, Sub-DAG Tier-2 router, Turing/Ampere/Ada kernels, and pre-trained `adapter_v204_fp16.pt` weights) on top of frozen `Qwen/Qwen3.5-2B` (Hybrid 3:1: 18 Gated DeltaNet + 6 Full-Attention layers).

Base model weights (`Qwen/Qwen3.5-2B`, ~4.5 GB) are **not** bundled here and are downloaded automatically from Hugging Face into `hf_cache/Qwen3.5-2B` on first GPU run (or loaded from `--model-dir`). Every file in this repository is strictly under 26 MB (no Git LFS required).

---

## Repository Layout

```text
hl2c-v2.2-core/
├── hl2c_adapter/                  # Core Hybrid 3:1 Qwen3.5 backbone + SubDAGLoopModel adapter
│   ├── __init__.py
│   ├── config.py
│   ├── backbone_pt.py
│   ├── adapter_pt.py
│   ├── subdag_memory.py
│   ├── lossless_page_router.py
│   └── runtime/
│       ├── __init__.py
│       └── triton_splitkv_sm75.py
├── hl2c_v22/                      # H-L2C v2.2 runtime: FastContiguousKIVI, Sub-DAG v2.2, Turing patch
│   ├── __init__.py
│   ├── loader.py                  # Standalone load_hl2c_v22() + generate_hl2c_v22()
│   ├── kv_cache_v22.py
│   ├── kv_cache_v22_fast.py
│   ├── subdag_v22.py
│   └── turing_sm75_patch.py
├── weights/
│   └── adapter_v204_fp16.pt       # Pre-trained FP16 H-L2C adapter weights (25.1 MB)
├── run_hl2c.py                    # Standalone CLI entrypoint (--tiny-cpu / real Qwen3.5-2B)
├── requirements.txt
├── pyproject.toml
├── .gitignore
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
# Optional editable install so `hl2c_adapter` and `hl2c_v22` import from anywhere:
pip install --no-deps -e .
```

---

## Quickstart

### 1. CPU smoke test (no base model download)
```bash
python3 run_hl2c.py --tiny-cpu
```

### 2. Inference on `Qwen/Qwen3.5-2B` (GPU)
```bash
# Official H-L2C v2.2 (R=2, FastContiguousKIVICache INT8, O(1) T_keep=1024)
python3 run_hl2c.py \
  --mode hl2c_r2 --t-keep 1024 --kv-bits 8 --deltanet-dtype fp32 --chunk-size 128 \
  --prompt "Explain why O(1) KV caching matters for long-context serving."

# Stock Qwen3.5-2B kill-switch (R=1, exact backbone behavior)
python3 run_hl2c.py --mode stock_r1 --prompt "Explain Hybrid 3:1 attention."
```

### 3. Minimal Python API
```python
from hl2c_v22 import generate_hl2c_v22, load_hl2c_v22

model, tokenizer, info = load_hl2c_v22()  # auto-downloads Qwen/Qwen3.5-2B & attaches weights/adapter_v204_fp16.pt
res = generate_hl2c_v22(
    model,
    tokenizer,
    "Summarize the difference between Gated DeltaNet and Full-Attention layers.",
    mode="hl2c_r2",
    t_keep=1024,
    kv_bits=8,
    deltanet_dtype="fp32",
    chunk_size=128,
    max_new_tokens=128,
)
print(res["text"])
print(res["cache_summary"])
```

---

## Hardware Precision & Chunk-Size Notes

- **Tesla T4 (`sm_75`, 15–16 GB VRAM)**: `load_hl2c_v22()` automatically guards against PyTorch 2.11's emulated BF16 check (`compute_capability[0] >= 8`) and uses native **`float16`** with `EFFICIENT_ATTENTION`. Keep `--chunk-size 128` for bounded activation VRAM on 15–16 GB GPUs.
- **Ampere / Ada / Hopper (`sm_80+`, 24–80 GB VRAM — L4, RTX 3090/4090, A100, H100)**: Automatically uses native **`bfloat16`**; `--chunk-size 512` (or `128` at large batch) works well.
- **Note on `FastContiguousKIVICache`**: Eviction is explicit via `cache.evict_full_kv_if_needed(w_chunk=64, t_keep_override=t_keep)` after each prefill chunk and decode step (`generate_hl2c_v22` and `run_hl2c.py` handle this automatically).

---

## Push to GitHub

```bash
cd hl2c-v2.2-core
git init
git add .
git commit -m "H-L2C v2.2 core runtime and Qwen3.5-2B adapter"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```
