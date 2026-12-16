# Guide: Attaching the H-L2C v2.2 Adapter to Qwen/Qwen3.5-2B, Pushing to GitHub & Running on Kaggle T4 x2
 
---
 
## Part 1: Attaching the H-L2C v2.2 Adapter to `Qwen/Qwen3.5-2B` in Your Python Code
 
### 1.1 How is the architecture attached?
`Qwen/Qwen3.5-2B` consists of **24 Hybrid 3:1 layers**:
- **18 Gated DeltaNet layers** (fixed-size recurrent state: `recurrent_state` + 4-tap FP32 `conv_state`).
- **6 Full-Attention layers** at indices `{3, 7, 11, 15, 19, 23}` (`num_heads=8`, `num_kv_heads=2`, `head_dim=256`, output gate and Partial RoPE `rotary_dim=64`).
 
The `SubDAGLoopModel` class loads all of the original `Qwen/Qwen3.5-2B` safetensors weights as they are (the base weights are not modified), then attaches the adapter weights `adapter_v204_fp16.pt` (`25.1 MB`) to the Pass-Gated LoRA loop branches, OrthoInj and the Sub-DAG gist compressor:
- `num_loops=1` (**Kill-Switch**): Skips all adapter branches, giving output that is bit-exact (`0.0` error) with the original `Qwen/Qwen3.5-2B`.
- `num_loops=2` (**H-L2C v2.2**): Activates the second-order inference loop together with the fixed `O(1)` memory `FastContiguousKIVICache` (`T_keep=1024`, KIVI INT8/INT4, optional FP32/FP16/BF16 compression of the DeltaNet state).
 
### 1.2 Minimal code to attach it to your project
 
```python
from pathlib import Path
import sys
import torch
 
# 1. Point to the extracted repo directory
REPO_ROOT = Path("/path/to/hl2c-v2.2-github-release")
sys.path.insert(0, str(REPO_ROOT / "hl2c-v2.2"))
sys.path.insert(0, str(REPO_ROOT / "hl2c-adapter-v2.0.4"))
sys.path.insert(0, str(REPO_ROOT / "hl2c-v2.2" / "kaggle"))
 
from scripts.evaluate_full_suite import load_model_and_tokenizer
from worker_t4_cal import _resolve_model_dir, _resolve_adapter_ckpt
from hl2c_v22.turing_sm75_patch import apply_turing_sm75_patches
from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache
 
# 2. Load Qwen/Qwen3.5-2B (downloaded from Hugging Face if not available locally) & attach adapter_v204_fp16.pt
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_dir = _resolve_model_dir(REPO_ROOT, "Qwen/Qwen3.5-2B")
adapter_ckpt = _resolve_adapter_ckpt(REPO_ROOT)
 
model, tokenizer, load_stats = load_model_and_tokenizer(model_dir, adapter_ckpt=adapter_ckpt, device=dev)
 
# 3. Enable WY DeltaNet acceleration + safe SDPA (auto-selects native FP16 on T4 sm_75, BF16 on sm_80+)
turing_info = apply_turing_sm75_patches(model.backbone)
print("Ready:", next(model.parameters()).dtype, turing_info["active_sdpa_backend"])
 
# 4. Create the O(1) FastContiguousKIVICache and run prefill in chunks (use chunk_size=128 on a 15GB T4)
cache = FastContiguousKIVICache(
    model.text_cfg,
    n_sink=16,
    t_keep=1024,
    page_size=64,
    kv_bits=8,                    # 8 = KIVI-INT8, 4 = KIVI-INT4, 16 = FP16/BF16 without quantization
    residual_len=128,
    deltanet_state_dtype="fp32",  # change to "fp16" (T4) or "bf16" (L4/A100/H100) to save another 9 MiB/req
)
 
prompt_ids = tokenizer.encode("Explain Hybrid 3:1 attention in one paragraph.", return_tensors="pt").to(dev)
chunk_size = 128
with torch.no_grad():
    for s in range(0, prompt_ids.shape[1], chunk_size):
        c_ids = prompt_ids[:, s : min(s + chunk_size, prompt_ids.shape[1])]
        out = model(c_ids, cache=cache, num_loops=2, compute_logits=(s + chunk_size >= prompt_ids.shape[1]))
        cache.evict_full_kv_if_needed(w_chunk=64, t_keep_override=1024)
    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    print("First generated token:", tokenizer.decode([int(next_tok.item())]))
```
 
> **Important note**: `FastContiguousKIVICache` does **not** trigger eviction automatically inside `forward()`. Always call `cache.evict_full_kv_if_needed(w_chunk=64, t_keep_override=1024)` after every prefill chunk and every decode step to guarantee the `O(1)` memory bound.
 
---
 
## Part 2: Running the SOTA Competitors (`SnapKV`, `H2O`, `Quest`, `ArkVale`) on `Qwen/Qwen3.5-2B`
 
There is no need to modify weights or install external repos. Just call `apply_baseline_kv_hooks(model.backbone)` (it hooks exactly the 6 Full-Attention layers and leaves the 18 DeltaNet layers untouched):
 
```python
from hl2c_v22.baselines_kv import apply_baseline_kv_hooks, greedy_generate_baseline
 
apply_baseline_kv_hooks(model.backbone)
for mode in ("snapkv", "h2o", "quest", "arkvale"):
    gen_ids, meta = greedy_generate_baseline(
        model, prompt_ids, mode=mode, max_new_tokens=32, t_keep=1024, page_size=64, chunk_size=128
    )
    print(mode, meta, tokenizer.decode(gen_ids, skip_special_tokens=True))
```
 
Or run the batch benchmark for all 4 competitors (Systems + RULER-Core + MuSiQue Dev):
```bash
# Quick ~2-minute smoke test (1 GPU >= 15 GB)
python3 hl2c-v2.2/kaggle/run_sota_baselines_t4.py \
  --work-dir . --out-dir ./sota_smoke --tasks systems,ruler,musique --smoke
 
# Full run in parallel on 2 GPUs (e.g. Kaggle T4 x2, ~35-45 minutes)
CUDA_VISIBLE_DEVICES=0 python3 hl2c-v2.2/kaggle/run_sota_baselines_t4.py \
  --work-dir . --out-dir ./sota_baselines_t4 --tasks systems,ruler &
CUDA_VISIBLE_DEVICES=1 python3 hl2c-v2.2/kaggle/run_sota_baselines_t4.py \
  --work-dir . --out-dir ./sota_baselines_t4 --tasks musique &
wait
```
 
---
 
## Part 3: Pushing This Package to GitHub
 
1. Extract `hl2c-v2.2-github-release.zip` on your local machine.
2. Quickly check that no file exceeds GitHub's `100 MB` limit (the largest files are `eval_musique_dev.json` at 30.4 MB and `adapter_v204_fp16.pt` at 25.1 MB; both can be pushed directly with a normal `git push`, **no** Git LFS needed):
   ```bash
   cd hl2c-v2.2-github-release
   find . -type f -size +50M   # expected: no results
   ```
3. Initialize the repo and push it to GitHub:
   ```bash
   git init
   git add .
   git commit -m "Release H-L2C v2.2 core system, Qwen3.5-2B adapter, baselines, and T4/L4 benchmarks"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
 
---
 
## Part 4: Uploading to Kaggle and Running on `GPU T4 x2`
 
### Option A: Via the Kaggle web interface (no Kaggle CLI setup needed)
1. Go to **Datasets -> New Dataset** (or open an existing Dataset -> **New Version**) and upload `hl2c-v2.2-github-release.zip` directly (or build a compact bundle with `python3 kaggle_notebook/build_kaggle_bundle.py`).
2. Create a new Notebook (or import `kaggle_notebook/hl2c_v22_t4x2_cal_runner.ipynb`) and attach the Dataset you just uploaded under **Add Input**.
3. Configure the **Settings** panel on the right:
   - **Accelerator**: `GPU T4 x2`
   - **Internet**: `On` (to download `Qwen/Qwen3.5-2B` from Hugging Face; optionally add a Kaggle Secret `HF_TOKEN` to avoid download rate limits)
   - **Persistence**: `Files only`
4. It is recommended to click **Save Version -> Save & Run All (Commit)** rather than keeping a Draft Session open in the browser: Kaggle will run reliably in the background, you won't lose the session, and all JSON/Markdown results are saved automatically to the **Output** tab for download.
 
### Option B: Via the Kaggle CLI (if your machine already has `~/.kaggle/kaggle.json`)
```bash
python3 kaggle_notebook/build_kaggle_bundle.py
bash kaggle_notebook/push_to_kaggle.sh
```
 
