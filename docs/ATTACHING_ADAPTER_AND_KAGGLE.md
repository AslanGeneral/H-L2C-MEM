# Hướng Dẫn Gắn H-L2C v2.2 Adapter vào Qwen/Qwen3.5-2B, Đẩy GitHub & Chạy Kaggle T4 x2

---

## Phần 1: Gắn Adapter H-L2C v2.2 vào `Qwen/Qwen3.5-2B` trong code Python của bạn

### 1.1 Kiến trúc được gắn như thế nào?
`Qwen/Qwen3.5-2B` gồm **24 tầng Hybrid 3:1**:
- **18 tầng Gated DeltaNet** (trạng thái hồi quy cố định `recurrent_state` + `conv_state` 4-tap FP32).
- **6 tầng Full-Attention** tại chỉ số `{3, 7, 11, 15, 19, 23}` (`num_heads=8`, `num_kv_heads=2`, `head_dim=256`, output gate và Partial RoPE `rotary_dim=64`).

Lớp `SubDAGLoopModel` nạp nguyên bản toàn bộ trọng số safetensors của `Qwen/Qwen3.5-2B` (không chỉnh sửa trọng số nền), rồi gắn trọng số adapter `adapter_v204_fp16.pt` (`25.1 MB`) vào các nhánh vòng lặp Pass-Gated LoRA, OrthoInj và Sub-DAG gist compressor:
- `num_loops=1` (**Kill-Switch**): Bỏ qua toàn bộ nhánh adapter, cho đầu ra khớp bit-exact (`0.0` sai số) với `Qwen/Qwen3.5-2B` gốc.
- `num_loops=2` (**H-L2C v2.2**): Kích hoạt vòng lặp suy luận bậc 2 cùng bộ nhớ `FastContiguousKIVICache` cố định `O(1)` (`T_keep=1024`, KIVI INT8/INT4, tùy chọn nén DeltaNet state FP32/FP16/BF16).

### 1.2 Đoạn code tối thiểu để gắn vào dự án của bạn

```python
from pathlib import Path
import sys
import torch

# 1. Trỏ tới thư mục giải nén repo
REPO_ROOT = Path("/path/to/hl2c-v2.2-github-release")
sys.path.insert(0, str(REPO_ROOT / "hl2c-v2.2"))
sys.path.insert(0, str(REPO_ROOT / "hl2c-adapter-v2.0.4"))
sys.path.insert(0, str(REPO_ROOT / "hl2c-v2.2" / "kaggle"))

from scripts.evaluate_full_suite import load_model_and_tokenizer
from worker_t4_cal import _resolve_model_dir, _resolve_adapter_ckpt
from hl2c_v22.turing_sm75_patch import apply_turing_sm75_patches
from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache

# 2. Tải Qwen/Qwen3.5-2B (tự tải từ Hugging Face nếu chưa có cục bộ) & gắn adapter_v204_fp16.pt
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_dir = _resolve_model_dir(REPO_ROOT, "Qwen/Qwen3.5-2B")
adapter_ckpt = _resolve_adapter_ckpt(REPO_ROOT)

model, tokenizer, load_stats = load_model_and_tokenizer(model_dir, adapter_ckpt=adapter_ckpt, device=dev)

# 3. Kích hoạt tăng tốc WY DeltaNet + SDPA an toàn (tự chọn FP16 gốc trên T4 sm_75, BF16 trên sm_80+)
turing_info = apply_turing_sm75_patches(model.backbone)
print("Ready:", next(model.parameters()).dtype, turing_info["active_sdpa_backend"])

# 4. Tạo O(1) FastContiguousKIVICache và chạy prefill theo chunk (dùng chunk_size=128 trên T4 15GB)
cache = FastContiguousKIVICache(
    model.text_cfg,
    n_sink=16,
    t_keep=1024,
    page_size=64,
    kv_bits=8,                    # 8 = KIVI-INT8, 4 = KIVI-INT4, 16 = FP16/BF16 không lượng tử
    residual_len=128,
    deltanet_state_dtype="fp32",  # đổi thành "fp16" (T4) hoặc "bf16" (L4/A100/H100) để tiết kiệm thêm 9 MiB/req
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

> **Lưu ý quan trọng**: `FastContiguousKIVICache` **không** tự động gọi eviction bên trong `forward()`. Luôn gọi `cache.evict_full_kv_if_needed(w_chunk=64, t_keep_override=1024)` sau mỗi chunk prefill và mỗi bước decode để đảm bảo giới hạn bộ nhớ `O(1)`.

---

## Phần 2: Chạy Đối Thủ SOTA (`SnapKV`, `H2O`, `Quest`, `ArkVale`) trên `Qwen/Qwen3.5-2B`

Không cần chỉnh sửa trọng số hay cài repo bên ngoài. Chỉ cần gọi `apply_baseline_kv_hooks(model.backbone)` (tự hook đúng 6 tầng Full-Attention và giữ nguyên 18 tầng DeltaNet):

```python
from hl2c_v22.baselines_kv import apply_baseline_kv_hooks, greedy_generate_baseline

apply_baseline_kv_hooks(model.backbone)
for mode in ("snapkv", "h2o", "quest", "arkvale"):
    gen_ids, meta = greedy_generate_baseline(
        model, prompt_ids, mode=mode, max_new_tokens=32, t_keep=1024, page_size=64, chunk_size=128
    )
    print(mode, meta, tokenizer.decode(gen_ids, skip_special_tokens=True))
```

Hoặc chạy benchmark hàng loạt cho cả 4 đối thủ (Systems + RULER-Core + MuSiQue Dev):
```bash
# Chạy thử nhanh ~2 phút (1 GPU >= 15 GB)
python3 hl2c-v2.2/kaggle/run_sota_baselines_t4.py \
  --work-dir . --out-dir ./sota_smoke --tasks systems,ruler,musique --smoke

# Chạy đầy đủ song song trên 2 GPU (ví dụ Kaggle T4 x2, ~35-45 phút)
CUDA_VISIBLE_DEVICES=0 python3 hl2c-v2.2/kaggle/run_sota_baselines_t4.py \
  --work-dir . --out-dir ./sota_baselines_t4 --tasks systems,ruler &
CUDA_VISIBLE_DEVICES=1 python3 hl2c-v2.2/kaggle/run_sota_baselines_t4.py \
  --work-dir . --out-dir ./sota_baselines_t4 --tasks musique &
wait
```

---

## Phần 3: Đưa Gói Này Lên GitHub

1. Giải nén file `hl2c-v2.2-github-release.zip` về máy cục bộ.
2. Kiểm tra nhanh không có file nào vượt quá giới hạn `100 MB` của GitHub (file lớn nhất là `eval_musique_dev.json` 30.4 MB và `adapter_v204_fp16.pt` 25.1 MB — đều đẩy thẳng bằng `git push` bình thường, **không** cần Git LFS):
   ```bash
   cd hl2c-v2.2-github-release
   find . -type f -size +50M   # kỳ vọng không có kết quả nào
   ```
3. Khởi tạo repo và đẩy lên GitHub:
   ```bash
   git init
   git add .
   git commit -m "Release H-L2C v2.2 core system, Qwen3.5-2B adapter, baselines, and T4/L4 benchmarks"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```

---

## Phần 4: Đưa Lên Kaggle và Chạy trên `GPU T4 x2`

### Cách A: Qua giao diện Web Kaggle (không cần cấu hình Kaggle CLI)
1. Vào **Datasets -> New Dataset** (hoặc mở Dataset hiện có -> **New Version**), tải lên trực tiếp file `hl2c-v2.2-github-release.zip` (hoặc build gói gọn bằng `python3 kaggle_notebook/build_kaggle_bundle.py`).
2. Tạo Notebook mới (hoặc import file `kaggle_notebook/hl2c_v22_t4x2_cal_runner.ipynb`) và gắn Dataset vừa tải lên ở mục **Add Input**.
3. Cấu hình **Settings** bên phải:
   - **Accelerator**: `GPU T4 x2`
   - **Internet**: `On` (để tải `Qwen/Qwen3.5-2B` từ Hugging Face; tùy chọn thêm Kaggle Secret `HF_TOKEN` để tránh giới hạn tốc độ tải)
   - **Persistence**: `Files only`
4. Khuyến nghị bấm **Save Version -> Save & Run All (Commit)** thay vì treo trình duyệt ở Draft Session: Kaggle sẽ chạy nền ổn định, không bị mất phiên và tự lưu toàn bộ JSON/Markdown kết quả vào tab **Output** để tải về.

### Cách B: Qua Kaggle CLI (nếu máy bạn đã có `~/.kaggle/kaggle.json`)
```bash
python3 kaggle_notebook/build_kaggle_bundle.py
bash kaggle_notebook/push_to_kaggle.sh
```
