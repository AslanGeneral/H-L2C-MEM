# Hướng Dẫn Chi Tiết Toàn Bộ File, Chức Năng & Yêu Cầu Phần Cứng (H-L2C v2.2)

Tài liệu này giúp người dùng mới, người kiểm thử (tester) và phản biện viên hiểu chính xác **mỗi file trong gói phát hành làm nhiệm vụ gì**, **chạy bằng lệnh nào**, và **yêu cầu phần cứng cụ thể nào** (`CPU`, `Tesla T4 15GB`, `L4 / RTX 3090 / 4090 24GB`, hay `A100 / H100 80GB`).

> **Ghi chú dung lượng cho GitHub**: Toàn bộ file trong gói này đều nhỏ hơn `31 MB` (không vi phạm giới hạn `100 MB/file` của GitHub). Riêng trọng số nền `Qwen/Qwen3.5-2B` (~4.5 GB) **không** đóng gói vào repo mà sẽ tự động tải từ Hugging Face `Qwen/Qwen3.5-2B` khi chạy các script GPU. Trọng số adapter đã huấn luyện (`adapter_v204_fp16.pt`, `25.1 MB`) và chỉ mục External Corpus (`corpus_index.npz`, `18.7 MB`) **đã có sẵn đầy đủ** trong gói.

---

## 1. Bảng Tổng Hợp Nhanh Toàn Bộ Script Kiểm Thử & Benchmark Theo Phần Cứng

| Đường dẫn Script | Loại | Phần cứng yêu cầu | Thời gian chạy | Chức năng chính |
| --- | --- | --- | :---: | --- |
| `hl2c-v2.2/tests/run_all_tests.py` | Unit Test tổng hợp | **CPU-Only** (mọi máy tính / CI) | ~25 giây | Chạy trọn gói 6 bộ kiểm thử CPU của H-L2C v2.2 + SnapKV/H2O/Quest/ArkVale + kiểm tra toàn vẹn file trọng số & JSON. |
| `examples/attach_adapter_to_qwen35.py --tiny-cpu` | Smoke Test gắn Adapter | **CPU-Only** (không tải model) | ~3 giây | Kiểm thử luồng gắn `SubDAGLoopModel`, patch Turing SDPA, KIVI-INT8 `R=2` và đối thủ `Quest` trên mô hình thu nhỏ `tiny_24l`. |
| `hl2c-v2.2/tests/test_v22_cpu.py` | Unit Test | **CPU-Only** | ~5 giây | Kiểm tra nén KIVI INT8/INT4, trang `page_size=64`, Pre-RoPE, Fair SDPA, Early-Exit Layer #19 và khớp nối 12,065 đoạn Ext-3K. |
| `hl2c-v2.2/tests/test_v22_fast_cpu.py` | Unit Test | **CPU-Only** | ~4 giây | Kiểm tra tính tương đương tuyệt đối của `FastContiguousKIVICache` (loại bỏ vòng lặp Python), BF16/FP16 DeltaNet và hook đóng băng DeltaNet. |
| `hl2c-v2.2/tests/test_forensic_invariants.py` | Unit Test Toán học | **CPU-Only** | ~4 giây | Kiểm chứng định lý BBox Admissibility trên 3,017 parent thực tế, tỉ lệ SNR outlier KIVI và công thức retention. |
| `hl2c-v2.2/tests/test_turing_sm75_cpu.py` | Unit Test Turing | **CPU-Only** | ~5 giây | Kiểm tra kernel WY Chunked Gated DeltaNet (`diff < 1e-4`), giải mã theo lô token-identical (`BatchedExactCache`), bộ đếm clamp FP16 và bộ sinh RULER-Core. |
| `hl2c-v2.2/tests/test_baselines_kv_cpu.py` | Unit Test Đối thủ | **CPU-Only** | ~4 giây | Kiểm tra **SnapKV, H2O, Quest, ArkVale** trên 6 tầng Full-Attention: không làm lệch H-L2C (`diff = 0.0`), nén đúng `T_keep`, và `Quest == ArkVale` token giống hệt nhau. |
| `hl2c-adapter-v2.0.4/tests/test_v204_bugfixes.py` | Unit Test Adapter | **CPU-Only** | ~5 giây | Kiểm tra các hợp đồng cốt lõi của `hl2c_adapter` (RoPE một phần, tách Q/gate xen kẽ, trạng thái Conv1D 4-tap FP32, kill-switch `R=1` sai số `0.0`). |
| `examples/attach_adapter_to_qwen35.py` *(không cờ `--tiny-cpu`)* | Inference Demo | **GPU >= 8 GB VRAM** (T4 15GB, RTX 3060/3090/4090, L4, A100, H100) | ~10–30 giây | Tải `Qwen/Qwen3.5-2B`, gắn `adapter_v204_fp16.pt` và chạy sinh văn bản thực tế cho `stock_r1`, `hl2c_r2`, `snapkv`, `h2o`, `quest`, hoặc `arkvale`. |
| `hl2c-v2.2/kaggle/run_sota_baselines_t4.py` | Benchmark Đối thủ SOTA | **GPU >= 15 GB VRAM** (khuyến nghị **Kaggle T4 x2** chạy song song 2 GPU, hoặc **L4 / RTX 3090 / 4090 24GB**) | ~2 phút (`--smoke`) hoặc ~35–45 phút (full trên T4 x2) | Chạy đối đầu trực tiếp **SnapKV, H2O, Quest, ArkVale** trên 3 hạng mục: Systems (4K + 16K OOM cliff), RULER-Core (4K–16K) và MuSiQue Dev (`n=100`). |
| `hl2c-v2.2/kaggle/run_t4x2_cal_master.py` | Full Suite IEEE CAL (2 GPU) | **2x Tesla T4 (`sm_75`, 15 GiB/GPU)** trên Kaggle (hoặc bất kỳ máy 2 GPU >= 15 GB) | Tối đa 10.5 giờ | Bộ benchmark đầy đủ nhất (Blocks 0–6: Systems, WikiText-2, GSM8K, MATH-500, MuSiQue 9 nhánh, RULER 4K–32K, AIME) chạy song song 2 GPU và tự xuất báo cáo Markdown. |
| `hl2c-v2.2/kaggle/worker_t4_cal.py` | Worker Đánh giá (1 GPU) | **1x GPU >= 15 GB VRAM** (T4 `sm_75` FP16, L4/3090/4090 `sm_80+` BF16, A100/H100) | 15 phút – 5 giờ tùy `--role` | Script lõi thực thi từng block (`--role gpu0`, `--role gpu1`, `--role all`), hỗ trợ cả FP16 gốc trên Turing lẫn BF16 trên Ampere/Ada/Hopper. |
| `hl2c-v2.2/scripts/run_l4_ieee_cal_suite.py` | Full Suite 1 GPU 24GB | **NVIDIA L4 / RTX 3090 / 4090 (24 GB VRAM, `sm_80+`)** | ~2 giờ (trên L4) | Tái lập toàn bộ kết quả 24 GB BF16 đã ghi trong `results/l4_sm89/`. |
| `hl2c-adapter-v2.0.4/scripts/export_and_serve.py` | OpenAI HTTP API Server | **GPU >= 12 GB VRAM** (T4, L4, RTX 3090/4090, A100, H100) | Chạy dịch vụ liên tục | Mở máy chủ API tương thích OpenAI (`/v1/chat/completions`, `/v1/memory/upsert`) kèm cơ chế WAL bền vững. |
| `hl2c-adapter-v2.0.4/scripts/train_stage_a.py` & `train_stage_b.py` | Huấn luyện lại Adapter | **GPU >= 40–80 GB VRAM** (A100 80GB / H100 80GB) | Vài giờ | Chỉ cần dùng nếu muốn huấn luyện lại trọng số adapter từ đầu (người dùng thông thường chỉ cần dùng sẵn `adapter_v204_fp16.pt`). |

---

## 2. Chức Năng Chi Tiết Từng Thư Mục & Từng File

### A. Thư mục gốc (Repo Root)
- `README.md`: Trang chủ GitHub, tóm tắt kiến trúc Hybrid 3:1, bảng kết quả chuẩn hóa theo từng GPU và lệnh chạy nhanh.
- `FILE_GUIDE.md`: Chính tài liệu này — bản đồ chức năng từng file và yêu cầu phần cứng cho người kiểm thử.
- `requirements.txt`: Danh sách thư viện Python tối thiểu (`torch`, `transformers>=5.0.0`, `safetensors`, `datasets`, `huggingface_hub`, `numpy`, `tqdm`, `matplotlib`, `scipy`).
- `.gitignore`: Loại bỏ cache Python, trọng số nền HF tải về cục bộ và file tạm khi đẩy lên GitHub.
- `docs/ATTACHING_ADAPTER_AND_KAGGLE.md`: Hướng dẫn từng bước cách gắn adapter vào `Qwen/Qwen3.5-2B`, cách chuyển chế độ `R=1`/`R=2`/đối thủ SOTA, và cách đóng gói đẩy lên Kaggle chạy `GPU T4 x2`.

### B. Thư mục `examples/` (Điểm bắt đầu nhanh cho người tích hợp)
- `examples/attach_adapter_to_qwen35.py`: Ví dụ mẫu ngắn gọn, đọc hiểu ngay cách nạp `Qwen/Qwen3.5-2B`, gắn trọng số `adapter_v204_fp16.pt`, bật patch Turing/Ampere (`apply_turing_sm75_patches`), bật hook đối thủ (`apply_baseline_kv_hooks`), và chạy sinh văn bản ở 6 chế độ (`stock_r1`, `hl2c_r2`, `snapkv`, `h2o`, `quest`, `arkvale`). Có sẵn cờ `--tiny-cpu` để test không cần GPU.

### C. Thư mục `hl2c-v2.2/hl2c_v22/` (Hệ thống cốt lõi v2.2)
- `__init__.py`: Khai báo gói Python `hl2c_v22`.
- `kv_cache_v22.py`: Cài đặt tham chiếu chuẩn toán học của `KIVIHybridKVCache` (lượng tử hóa theo kênh cho `K` và theo token cho `V`, giữ `n_sink` + cửa sổ dư `residual_len` ở độ chính xác gốc, trang `page_size=64`).
- `kv_cache_v22_fast.py`: Cài đặt tối ưu hóa `FastContiguousKIVICache` dùng cho suy luận thực tế trên GPU — gom toàn bộ trang lượng tử vào buffer liên tục (xóa vòng lặp Python theo từng trang), hỗ trợ `kv_bits ∈ {4, 8, 16}` và tùy chọn nén state 18 tầng Gated DeltaNet (`deltanet_state_dtype ∈ {"fp32", "fp16", "bf16"}`).
- `subdag_v22.py`: Bộ định tuyến trang lossless Tier-2 (`SubDAGv22Router`), chỉ mục cha tâm-bán kính (`CenterRadiusParentIndex`), bộ hậu xử lý cắt nối zero-copy (`PLSSConcisePostprocessor`), và bộ nạp kho tri thức Ext-3K đã căn chỉnh 12,065 đoạn (`load_aligned_ext3k_store`).
- `turing_sm75_patch.py`: Lớp tương thích và tăng tốc cho GPU Turing (`Tesla T4 sm_75`) và Ampere+/Ada (`sm_80+`):
  1. `torch_chunk_gated_delta_rule_turing`: Cài đặt WY song song theo chunk (`C=64`) bằng FP32 thay cho vòng lặp Python từng token (tăng tốc prefill ~10–15x trên T4 khi không có `flash-linear-attention`).
  2. `apply_turing_sdpa_patch`: Tự động dò backend SDPA tối ưu (`EFFICIENT_ATTENTION` hỗ trợ mask bool/additive trên `sm_75`, `FLASH_ATTENTION` trên `sm_80+`).
  3. `apply_turing_deltanet_state_patch`: Hỗ trợ lưu state DeltaNet ở FP16 kèm kẹp an toàn `[-65000, 65000]` và bộ đếm telemetry (`fp16_clamp_events`, `nonfinite_events`).
  4. `BatchedExactCache` & `batched_greedy_generate_exact`: Giải mã nhiều chuỗi song song cho kết quả giống từng token với `B=1`.
- `baselines_kv.py`: Cài đặt chuẩn cho 4 đối thủ SOTA tương thích 100% kiến trúc **Hybrid 3:1** của `Qwen3.5-2B` (chỉ hook vào đúng 6 tầng Full-Attention `{3, 7, 11, 15, 19, 23}`, không chạm 18 tầng DeltaNet và không làm ảnh hưởng `FastContiguousKIVICache`):
  - `SnapKVHybridKVCache`: Nén 1 lần sau prefill dựa trên cửa sổ quan sát `w_obs=32` + pooling 1D `kernel=7`.
  - `H2OHybridKVCache`: Tích lũy tổng xác suất attention nhân quả theo từng khối query (`block=32`) để giữ heavy-hitters + recent.
  - `QuestArkValeHybridKVCache`: Tóm tắt bounding-box `(k_min, k_max)` theo trang `page_size=64` và chọn top-`K` trang lúc decode; bật `offload_to_cpu=False` cho **Quest** (`O(N)` HBM GPU) và `offload_to_cpu=True` cho **ArkVale** (`O(1)` HBM GPU + đẩy trang lạnh ra pinned CPU RAM qua PCIe H2D DMA).

### D. Thư mục `hl2c-v2.2/tests/` (Toàn bộ bộ kiểm thử — chạy 100% trên CPU)
- `run_all_tests.py`: Điểm vào 1 lệnh chạy trọn 6 bộ test dưới đây.
- `test_v22_cpu.py`, `test_v22_fast_cpu.py`, `test_forensic_invariants.py`, `test_turing_sm75_cpu.py`, `test_baselines_kv_cpu.py`: Chi tiết như Bảng Mục 1.

### E. Thư mục `hl2c-v2.2/kaggle/` & `hl2c-v2.2/scripts/` (Các trình benchmark GPU & vẽ hình)
- `kaggle/worker_t4_cal.py`: Trình thực thi chuẩn hóa cho các block đánh giá GPU (`Block 0` FP16 Gate, `Block 1` Systems & Multi-Batch 16K OOM cliff, `Block 2` WikiText-2, `Block 3` GSM8K + MATH-500, `Block 4` MuSiQue 9 nhánh nhân quả + McNemar/Wilson CI, `Block 5` RULER-Core 4K–32K, `Block 6` AIME). Đã vá lỗi BF16-emulation của PyTorch 2.11 trên Turing `sm_75`.
- `kaggle/run_t4x2_cal_master.py`: Bộ điều phối 2 tiến trình song song trên Kaggle `GPU T4 x2` (`CUDA_VISIBLE_DEVICES=0` chạy `gpu0`, `CUDA_VISIBLE_DEVICES=1` chạy `gpu1`), tự theo dõi ngân sách thời gian (`--max-hours 10.5`) và tổng hợp báo cáo.
- `kaggle/run_sota_baselines_t4.py`: Trình benchmark độc lập cho **SnapKV, H2O, Quest, ArkVale** trên cùng tập prompt MuSiQue / RULER-Core / 16K OOM cliff với `worker_t4_cal.py`.
- `kaggle/ruler_core_synth.py`: Bộ sinh chuẩn hóa 4 tác vụ RULER-Core (`NIAH_MK`, `VT`, `CWE`, `QA_MultiDoc`) và hàm chấm điểm.
- `kaggle/kaggle_t4_cal_suite.py`: Kiểm tra nhanh cấu trúc gói đầu vào (`--cpu-smoke`) và chạy suite gọn trên 1 GPU.
- `kaggle/generate_cal_report.py`: Chuyển các file JSON kết quả thành báo cáo Markdown có bảng tổng hợp.
- `scripts/run_l4_ieee_cal_suite.py`: Trình chạy trọn bộ trên 1 GPU 24 GB (`NVIDIA L4` / `RTX 3090/4090`).
- `scripts/plot_l4_ieee_cal_figures.py` & `scripts/record_and_plot_t4_sm75_results.py`: Script vẽ các biểu đồ SVG/PNG chuẩn xuất bản từ JSON kết quả.

### F. Thư mục `hl2c-adapter-v2.0.4/` (Lõi Backbone Qwen3.5, Adapter Weights & Tập dữ liệu đánh giá)
- `hl2c_adapter/config.py`: Định nghĩa cấu hình `Qwen35TextConfig` (hỗ trợ cả `tiny_24l()` cho CPU test và đọc `config.json` thật của `Qwen/Qwen3.5-2B`) và `HL2CAdapterConfig`.
- `hl2c_adapter/backbone_pt.py`: Cài đặt PyTorch thuần cho toàn bộ 24 tầng `Qwen/Qwen3.5-2B` (18 tầng `Qwen3_5GatedDeltaNet` + 6 tầng `Qwen3_5FullAttention` + `HybridKVCache`), hỗ trợ tải trực tiếp safetensors Hugging Face (`load_from_hf_state_dict(strict=True)`) và đã vá lỗi `is_bf16_supported()` trên Turing `sm_75`.
- `hl2c_adapter/adapter_pt.py`: Kiến trúc `SubDAGLoopModel` (vòng lặp đệ quy `R=1`/`R=2`, Pass-Gated LoRA, OrthoInj, bộ nén gist `M_DAG`, kill-switch `R=1` sai số `0.0`).
- `hl2c_adapter/subdag_memory.py` & `lossless_page_router.py`: Bộ đệm Sub-DAG đa mức (`SubDAGBuffer`) và router lossless v2.1.
- `hl2c_adapter/runtime/`:
  - `lsh_bridge.py`: Cầu nối chỉ mục AVX2 LSH cho tìm kiếm CPU tốc độ micro-giây.
  - `t4_runner.py`: Bộ chạy prefetch 1-phase/2-phase cho hạ tầng T4.
  - `triton_splitkv_sm75.py`: Kernel Split-KV Triton tùy chọn cho giải mã `M=1` trên `sm_75` (tự động rơi về PyTorch SDPA nếu không có Triton).
- `hl2c_adapter/training/`: Mã nguồn huấn luyện 2 giai đoạn (`stage_a.py`, `stage_b.py`, `losses.py`, `data.py`).
- `cpp/`: Mã nguồn C++/CUDA gốc (`avx2_lsh_index.cpp/.hpp`, `t4_spinpoll_bridge.cu`) kèm `Makefile` để biên dịch tùy chọn trên Linux x86_64/CUDA (không bắt buộc để chạy Python thuần).
- `artifacts/production_release/`:
  - `adapter_v204_fp16.pt` (**25.1 MB**): Trọng số H-L2C Adapter đã huấn luyện hoàn chỉnh (Stage A + Stage B v3), dùng trực tiếp để gắn vào `Qwen/Qwen3.5-2B`.
  - `lsh_weights_fp16.pt` (**1.05 MB**): Trọng số chiếu LSH cho truy xuất External Corpus.
  - `quant_manifest.json` & `release_manifest.json`: Bảng kê thông số lượng tử hóa và phát hành.
- `artifacts/production_corpus/`:
  - `corpus_index.npz` (**18.7 MB**) & `chunk_metadata.json` (**2.5 MB**): Chỉ mục External Corpus gồm 3,017 tài liệu cha / 12,065 đoạn Wikipedia cho thí nghiệm Ext-3K.
- `data/`: Tập kiểm thử chuẩn đi kèm sẵn để tái lập ngay lập tức (`eval_gsm8k_test.json`, `eval_math500.json`, `eval_musique_dev.json`, `val_wikitext2_test.jsonl`, `external_corpus_knowledge.jsonl`).
- `scripts/evaluate_full_suite.py`: Cung cấp hàm chuẩn `load_model_and_tokenizer()` (đã vá lỗi BF16 Turing `sm_75`), bộ chấm điểm `_qa_em_f1` và script đánh giá đầy đủ.
- `tests/`: Bộ kiểm thử đơn vị CPU cho tầng `hl2c_adapter` (`test_v204_bugfixes.py`, `test_v21_lossless_router.py`, `test_gate_d_and_system.py`, `test_stress_and_real_paths.py`).

### G. Thư mục `kaggle_notebook/` (Đẩy & Chạy Trên Kaggle)
- `hl2c_v22_t4x2_cal_runner.ipynb`: Notebook Kaggle dựng sẵn (đã sửa lỗi đường dẫn giải nén `/kaggle/input/datasets/...` và có sẵn ô chạy cả H-L2C v2.2 lẫn đối thủ SnapKV/H2O/Quest/ArkVale).
- `build_kaggle_bundle.py`: Script tự động đóng gói lại file dataset zip gọn cho Kaggle sau khi bạn chỉnh sửa mã nguồn.
- `push_to_kaggle.sh`: Script CLI 1 dòng đẩy Dataset version mới và Notebook lên tài khoản Kaggle.

### H. Thư mục `results/` (Số Liệu & Biểu Đồ Tham Chiếu Đã Xác Thực)
- `results/t4_sm75/`: Báo cáo Markdown (`hl2c_v22_t4_sm75_live_report.md`), dữ liệu gốc JSON (`hl2c_v22_t4_sm75_live_results.json`) và hình vẽ 3 khung (`hl2c_v22_t4_sm75_systems_cliff.png/.svg`) đo trên **Kaggle Tesla T4 vật lý (`sm_75`, 14.9 GiB, Native FP16)**.
- `results/l4_sm89/`: Báo cáo Markdown (`hl2c_v22_l4_cal_report.md`), dữ liệu tổng JSON (`hl2c_v22_l4_cal_master_results.json`) và 2 hình vẽ (`hl2c_v22_l4_systems_microarch.png/.svg`, `hl2c_v22_l4_causal_reasoning_ruler.png/.svg`) đo trên **NVIDIA L4 (`sm_89`, 24 GB, BF16)**.

---

## 3. Lưu Ý Quan Trọng Về Phần Cứng Khi Kiểm Thử

1. **Bẫy PyTorch 2.11 trên Tesla T4 (`sm_75`) đã được vá sẵn**: Trên PyTorch 2.11, `torch.cuda.is_bf16_supported()` mặc định trả về `True` do `including_emulation=True`, khiến T4 chạy BF16 giả lập rất chậm. Toàn bộ mã trong gói này đã được khóa bằng `compute_capability[0] >= 8 and torch.cuda.is_bf16_supported()` để ép chạy **`torch.float16` gốc + `EFFICIENT_ATTENTION`** trên Turing `sm_75`.
2. **Dùng `--chunk-size 128` trên GPU 15–16 GB (Tesla T4 / RTX 4060 Ti 16GB) khi chạy batch lớn (`B >= 32`)**: Ở chế độ `R=2`, bước prefill `chunk_size=512` tạo bộ đệm kích hoạt tạm ~260 MiB/request dẫn tới OOM tại `B=48` trên T4 14.9 GiB. Hạ xuống `--chunk-size 128` (tương đương toán học 100%) cắt ngay **5.23 GiB Peak VRAM** tại `B=32` và mở khóa `B=48` ở `282.06 tok/s` (`8.05 GiB` Peak VRAM).
3. **Không trộn bảng tốc độ giữa các GPU khác nhau**: Luôn giữ tách bạch kết quả hệ thống đo trên `Tesla T4 (sm_75)` với kết quả đo trên `NVIDIA L4 (sm_89)` hoặc `A100/H100`.
