import asyncio
import json
import math

try:
    import qualia
except ImportError:
    qualia = None

# ==============================================================================
# Independent Quantitative Audit of H-L2C-Adapter v2.0.3-FINAL
# Verified against Qwen/Qwen3.5-2B config.json, google/gemma-4-E2B config.json,
# modeling_qwen3_5.py (transformers==5.23.0), and Tesla T4 (TU104) hardware specs
# ==============================================================================

# --- 1. Qwen/Qwen3.5-2B Verified Config Parameters ---
D = 2048
D_FF = 6144
V = 248320
L_TOTAL = 24
L_DN = 18
L_FA = 6
N_Q = 8
N_KV = 2
D_H = 256
# Linear attention (Gated DeltaNet)
LIN_H_K = 16
LIN_D_K = 128
LIN_H_V = 16
LIN_D_V = 128
LIN_CONV_K = 4
KEY_DIM = LIN_H_K * LIN_D_K       # 2048
VAL_DIM = LIN_H_V * LIN_D_V       # 2048
CONV_DIM = 2 * KEY_DIM + VAL_DIM  # 6144

# --- Exact Backbone Parameter Count ---
embed_params = V * D  # tied with lm_head (only stored once in text LM)
final_norm_params = D

# Per Full Attention layer (#3, #7, #11, #15, #19, #23)
fa_q_proj = D * (N_Q * D_H * 2)  # 2048 * 4096 (interleaved query + output gate)
fa_k_proj = D * (N_KV * D_H)     # 2048 * 512
fa_v_proj = D * (N_KV * D_H)     # 2048 * 512
fa_o_proj = (N_Q * D_H) * D      # 2048 * 2048
fa_qk_norm = D_H + D_H           # q_norm(256) + k_norm(256)
fa_mlp = 3 * D * D_FF            # gate, up, down
fa_norms = 2 * D                 # input_layernorm + post_attention_layernorm
fa_layer_params = fa_q_proj + fa_k_proj + fa_v_proj + fa_o_proj + fa_qk_norm + fa_mlp + fa_norms

# Per Gated DeltaNet layer (18 layers)
dn_in_qkv = D * CONV_DIM         # 2048 * 6144
dn_in_z = D * VAL_DIM            # 2048 * 2048
dn_in_a = D * LIN_H_V            # 2048 * 16
dn_in_b = D * LIN_H_V            # 2048 * 16
dn_conv1d = CONV_DIM * LIN_CONV_K # 6144 * 4 (depthwise, bias=False)
dn_A_log = LIN_H_V               # 16
dn_dt_bias = LIN_H_V             # 16
dn_norm = LIN_D_V                # Qwen3_5RMSNormGated(head_v_dim=128)
dn_out_proj = VAL_DIM * D        # 2048 * 2048
dn_mlp = 3 * D * D_FF
dn_norms = 2 * D
dn_layer_params = (
    dn_in_qkv + dn_in_z + dn_in_a + dn_in_b + dn_conv1d
    + dn_A_log + dn_dt_bias + dn_norm + dn_out_proj + dn_mlp + dn_norms
)

text_non_embed_params = L_FA * fa_layer_params + L_DN * dn_layer_params
text_total_params = embed_params + text_non_embed_params + final_norm_params

# Check Core [12..19] (6 DN + 2 FA) and Core body [12..18] (6 DN + 1 FA)
core8_params = 6 * dn_layer_params + 2 * fa_layer_params
core7_params = 6 * dn_layer_params + 1 * fa_layer_params

# --- 2. Adapter Parameter Accounting (Table 2) ---
r_entry = 128
r_lora = 16
d_dag = 768

p_orthoinj = (r_entry * D + D * r_entry) + D + (2 * D) + 1  # 530,433
# Pass-Gated LoRA: 2 FA (#15, #19: q_proj[2048->4096], o_proj, gate, up, down)
p_lora_fa_one = (
    r_lora * (D + 4096)
    + r_lora * (D + D)
    + 3 * r_lora * (D + D_FF)
)  # 557,056
# 6 DN (out_proj, gate, up, down)
p_lora_dn_one = (
    r_lora * (D + D)
    + 3 * r_lora * (D + D_FF)
)  # 458,752
p_lora_gates = 2 * 5 + 6 * 4  # 34
p_lora_total = 2 * p_lora_fa_one + 6 * p_lora_dn_one + p_lora_gates  # 3,866,658

# CrossAttn_DAG (4Q/2KV, d_h=256) + RecurrenceGate
p_crossattn = (
    D * (4 * 256)            # W_Q: 2048 x 1024
    + (4 * 256) * D          # W_O: 1024 x 2048
    + 2 * (d_dag * (2 * 256))# W_K, W_V: 768 x 512 each
    + D                      # RMSNorm(2048)
    + 256 + 256              # q_norm(256), k_norm(256)
    + (1 * (2 * D) + 1)      # W_g (1 x 4096) + b_g (1)
)  # 4,987,393

# Dual Compression (#11 & #23)
p_dual_comp = 2 * (D + D * d_dag) + d_dag + 1  # 3,150,593

p_adapter_total = p_orthoinj + p_lora_total + p_crossattn + p_dual_comp
p_lsh_frozen = D * 256  # 524,288
p_coda_lora_opt = 2 * (p_lora_dn_one + 4)  # #20, #21 are DeltaNet layers -> 917,512

adapter_fp16_mb = p_adapter_total * 2 / 1e6
adapter_adamw_fp32_gb = p_adapter_total * 16 / 1e9  # master(4)+m(4)+v(4)+grad(4) = 16 B/param
adapter_ckpt_exact_mb = p_adapter_total * (4 + 4 + 4 + 2) / 1e6  # master+m+v+bf16 (no grad saved)
adapter_ckpt_with_grad_mb = p_adapter_total * (16 + 2) / 1e6

# --- 3. KV-Cache + Recurrent State & 1x T4 VRAM Accounting (Table 3) ---
MiB = 1024 ** 2
GiB = 1024 ** 3
KiB = 1024

# Qwen3.5-2B Full Attn KV per token per layer (BF16/FP16): 2 (K,V) * 2 heads * 256 dim * 2 B = 2048 B = 2 KiB
fa_kv_per_tok_layer = 2 * N_KV * D_H * 2  # 2048 B
# Qwen3.5-2B DeltaNet state per layer (FP32): S (16*128*128*4) + conv_state (6144*4*4)
dn_S_bytes = LIN_H_V * LIN_D_K * LIN_D_V * 4        # 1,048,576 B = 1.00 MiB
dn_conv_bytes = CONV_DIM * LIN_CONV_K * 4           # 98,304 B = 0.09375 MiB
dn_state_per_layer = dn_S_bytes + dn_conv_bytes     # 1,146,880 B = 1.09375 MiB
dn_18_mib = (18 * dn_state_per_layer) / MiB         # 19.6875 MiB
dn_18_mb = (18 * dn_state_per_layer) / 1e6          # 20.64384 MB

# M_DAG (64 x 768 BF16 + 0.5 KiB metadata)
mdag_64_bytes = 64 * d_dag * 2 + 512                # 98,816 B = 96.5 KiB
mdag_64_mib = mdag_64_bytes / MiB                   # 0.094238 MiB

T_32K = 32768
T_128K = 131072
T_KEEP = 4096

stock_32k_mib = (6 * T_32K * fa_kv_per_tok_layer) / MiB + dn_18_mib
stock_128k_mib = (6 * T_128K * fa_kv_per_tok_layer) / MiB + dn_18_mib
naive_32k_mib = (8 * T_32K * fa_kv_per_tok_layer) / MiB + (24 * dn_state_per_layer) / MiB
naive_128k_mib = (8 * T_128K * fa_kv_per_tok_layer) / MiB + (24 * dn_state_per_layer) / MiB
subdag_fixed_mib = (6 * T_KEEP * fa_kv_per_tok_layer) / MiB + mdag_64_mib + dn_18_mib

# google/gemma-4-E2B (verified from config.json)
# 35 layers, 20 kv_shared -> 15 kv-owning layers: 12 sliding (window=512, head_dim=256, n_kv=1, K!=V) + 3 global (head_dim=512, n_kv=1, K!=V)
gemma_sliding_mib = (12 * 512 * 1 * 256 * 2 * 2) / MiB  # 6.0 MiB
gemma_global_per_tok = 3 * 1 * 512 * 2 * 2              # 6144 B = 6 KiB/tok
gemma_32k_mib = gemma_sliding_mib + (T_32K * gemma_global_per_tok) / MiB
gemma_128k_mib = gemma_sliding_mib + (T_128K * gemma_global_per_tok) / MiB

# Tesla T4 VRAM accounting (nvidia-smi: 15,360 MiB = 15.00 GiB, NOT 15.36 GiB!)
t4_actual_mib = 15360.0
t4_actual_gib = t4_actual_mib / 1024.0   # 15.00 GiB
t4_spec_claimed_gib = 15.36
t4_spec_overstatement_mib = (t4_spec_claimed_gib - t4_actual_gib) * 1024.0  # 368.64 MiB

# Static weights in VRAM (W4 transformer + untied INT8 lm_head + FP16 embed_tokens + FP16 adapter + LSH)
bpw_w4 = 4.125 / 8.0  # 0.515625 B/param
w4_non_embed_mb = text_non_embed_params * bpw_w4 / 1e6
int8_lm_head_mb = embed_params * 1.0 / 1e6
fp16_lm_head_mb = embed_params * 2.0 / 1e6
fp16_embed_mb = embed_params * 2.0 / 1e6
lsh_bf16_mb = p_lsh_frozen * 2.0 / 1e6
total_weights_vram_mb = w4_non_embed_mb + int8_lm_head_mb + fp16_embed_mb + adapter_fp16_mb + lsh_bf16_mb
total_weights_vram_mib = total_weights_vram_mb * 1e6 / MiB
workspace_overhead_mib = 1024.0  # conservative 1.0 GiB CUDA context + PyTorch + cuBLAS/Triton workspace
t4_free_kv_mib = t4_actual_mib - total_weights_vram_mib - workspace_overhead_mib

bmax_stock_128k = int(t4_free_kv_mib // stock_128k_mib)
bmax_naive_128k = int(t4_free_kv_mib // naive_128k_mib)
bmax_subdag_128k = int(t4_free_kv_mib // subdag_fixed_mib)
subdag_b64_kv_gib = (64 * subdag_fixed_mib) / 1024.0
t4_remaining_after_b64_mib = t4_free_kv_mib - (64 * subdag_fixed_mib)

# Evicted chunk pool size at T=128K (W_chunk=512, T_keep=4096)
evicted_chunks_per_req = (T_128K - T_KEEP) // 512  # 248 chunks (62 parents)
raw_pool_per_req_kib = evicted_chunks_per_req * D * 2 / KiB       # 992 KiB
comp_pool_per_req_kib = evicted_chunks_per_req * d_dag * 2 / KiB  # 372 KiB
raw_pool_b64_mib = (64 * raw_pool_per_req_kib) / 1024.0           # 62.0 MiB
comp_pool_b64_mib = (64 * comp_pool_per_req_kib) / 1024.0         # 23.25 MiB

# --- 4. Calibrated DRAM Roofline Audit (Proof 3 / Table 4) ---
stock_weights_read_mb = w4_non_embed_mb + int8_lm_head_mb           # 1216.65 MB
core8_weights_read_mb = core8_params * bpw_w4 / 1e6                 # 236.03 MB
# Offline-split t>=1 slicing: 6 DN skip (in_proj_kv + in_proj_a + in_proj_b), 2 FA skip (k_proj + v_proj)
sliced_dn6_params = 6 * (D * (KEY_DIM + VAL_DIM) + dn_in_a + dn_in_b)  # 50,724,864
sliced_fa2_params = 2 * (fa_k_proj + fa_v_proj)                        # 4,194,304
sliced_total_w4_mb = (sliced_dn6_params + sliced_fa2_params) * bpw_w4 / 1e6  # 28.318 MB

# Realistic unquantizable small projections (in_proj_a, in_proj_b have N=16 < Marlin tile 64; conv1d, norms)
unquant_dn_params_per_layer = dn_in_a + dn_in_b + dn_conv1d + dn_A_log + dn_dt_bias + dn_norm + dn_norms
unquant_fa_params_per_layer = fa_qk_norm + fa_norms
unquant_all24_params = 18 * unquant_dn_params_per_layer + 6 * unquant_fa_params_per_layer
extra_fp16_unquant_24l_mb = unquant_all24_params * (2.0 - bpw_w4) / 1e6
# Specifically in_proj_a/b kept at FP16 on 6 Core DN layers:
in_ab_dn6_params = 6 * (dn_in_a + dn_in_b)  # 393,216
sliced_total_ab_fp16_mb = sliced_total_w4_mb + in_ab_dn6_params * (2.0 - bpw_w4) / 1e6  # 28.902 MB

subdag_base_weights_mb = stock_weights_read_mb + core8_weights_read_mb - sliced_total_w4_mb

# Steady-state FP16 adapter reads (R=2, M_DAG populated)
adapter_steady_read_mb = (p_orthoinj + p_lora_total + 2 * p_crossattn) * 2 / 1e6  # 28.744 MB
# KV traffic (decimal MB = bytes / 1e6, matching Table 4 convention!)
kv_6_32k_mb = 6 * T_32K * fa_kv_per_tok_layer / 1e6         # 402.65 MB
kv_8_32k_mb = 8 * T_32K * fa_kv_per_tok_layer / 1e6         # 536.87 MB
kv_6_128k_mb = 6 * T_128K * fa_kv_per_tok_layer / 1e6       # 1610.61 MB
kv_8_128k_mb = 8 * T_128K * fa_kv_per_tok_layer / 1e6       # 2147.48 MB
kv_8_4k_2mdag_mb = (8 * T_KEEP * fa_kv_per_tok_layer + 2 * mdag_64_bytes) / 1e6  # 67.306 MB

# DeltaNet DRAM R+W traffic (decimal MB)
dn_stock_rw_mb = 2 * 18 * dn_state_per_layer / 1e6          # 41.288 MB
dn_naive_rw_mb = 2 * 24 * dn_state_per_layer / 1e6          # 55.050 MB
dn_subdag_rw_mb = (2 * 18 + 6) * dn_state_per_layer / 1e6   # 48.169 MB

dram_stock_32k = stock_weights_read_mb + kv_6_32k_mb + dn_stock_rw_mb
dram_naive_32k = stock_weights_read_mb + core8_weights_read_mb + kv_8_32k_mb + dn_naive_rw_mb
dram_subdag_32k = subdag_base_weights_mb + adapter_steady_read_mb + kv_8_4k_2mdag_mb + dn_subdag_rw_mb

dram_stock_128k = stock_weights_read_mb + kv_6_128k_mb + dn_stock_rw_mb
dram_naive_128k = stock_weights_read_mb + core8_weights_read_mb + kv_8_128k_mb + dn_naive_rw_mb
dram_subdag_128k = dram_subdag_32k

roofline_128k_vs_stock_int8 = dram_stock_128k / dram_subdag_128k
roofline_128k_vs_naive_int8 = dram_naive_128k / dram_subdag_128k
roofline_32k_delta_pct = (dram_subdag_32k / dram_stock_32k - 1.0) * 100.0

# Sensitivity: FP16 lm_head (+508.56 MB)
delta_fp16_lm_head = fp16_lm_head_mb - int8_lm_head_mb
roofline_128k_vs_stock_fp16head = (dram_stock_128k + delta_fp16_lm_head) / (dram_subdag_128k + delta_fp16_lm_head)
# Sensitivity: if Phase 2 ran every token with raw 2048-dim + W_comp_static (3.15 MB) on GPU
w_comp_static_mb = (D * d_dag + D) * 2 / 1e6  # 3.150 MB
roofline_128k_with_wcomp_every_tok = dram_stock_128k / (dram_subdag_128k + w_comp_static_mb)

# --- 5. Proof 4: Two-Phase PCIe 3.0 Prefetch & Pre-Compressed 768-dim Comparison ---
core7_weights_w4_mb = core7_params * bpw_w4 / 1e6  # 208.90 MB
sliced_core7_w4_mb = (sliced_dn6_params + (fa_k_proj + fa_v_proj)) * bpw_w4 / 1e6  # 27.236 MB
adapter_core7_fp16_mb = (p_orthoinj + 6 * p_lora_dn_one + p_lora_fa_one + (6*4 + 5)) * 2 / 1e6  # 7.680 MB
fa1_4k_mb = T_KEEP * fa_kv_per_tok_layer / 1e6     # 8.389 MB
dn6_rw_mb = 2 * 6 * dn_state_per_layer / 1e6       # 13.763 MB
dn6_r_mb = 6 * dn_state_per_layer / 1e6            # 6.881 MB

win_b1_t0_mb = core7_weights_w4_mb + fa1_4k_mb + dn6_rw_mb                  # 231.05 MB
win_b1_t1_mb = (core7_weights_w4_mb - sliced_core7_w4_mb) + adapter_core7_fp16_mb + fa1_4k_mb + dn6_r_mb  # 204.61 MB
win_b64_t0_mb = core7_weights_w4_mb + 64 * (fa1_4k_mb + dn6_rw_mb)          # 1626.58 MB
win_b64_t1_mb = (core7_weights_w4_mb - sliced_core7_w4_mb) + adapter_core7_fp16_mb + 64 * (fa1_4k_mb + dn6_r_mb)  # 1166.62 MB

# Check GEMM compute intensity for Core #12..#18 at B=64
core7_gemm_gflops_b64 = 2 * 64 * core7_params / 1e9
core7_ai_b64 = (core7_gemm_gflops_b64 * 1e9) / (core7_weights_w4_mb * 1e6)

# Raw 2048-dim Two-Phase transfer vs Pre-Compressed 768-dim Two-Phase vs 1-Phase 75-node (15P+60C)
pcie_bw_kib_us = 11.4
raw_p1_b1_kib = 15 * D * 2 / KiB + 0.5          # 60.5 KiB
raw_p2_b1_kib = 16 * D * 2 / KiB                # 64.0 KiB
raw_p1_b64_mib = 64 * raw_p1_b1_kib / 1024.0    # 3.781 MiB
raw_p2_b64_mib = 64 * raw_p2_b1_kib / 1024.0    # 4.000 MiB
raw_p1_b64_dma_us = (64 * raw_p1_b1_kib) / pcie_bw_kib_us   # 339.6 us
raw_p2_b64_dma_us = (64 * raw_p2_b1_kib) / pcie_bw_kib_us   # 359.3 us
# Phase 2 W_comp_static GEMM at B=64: [1024, 2048] x [2048, 768]
p2_gemm_gflops_b64 = 2 * (64 * 16) * D * d_dag / 1e9        # 3.221 GFLOPs
p2_gemm_bytes_b64 = (1024 * D + D * d_dag + 1024 * d_dag) * 2 / 1e6  # 8.913 MB
p2_gemm_ai_b64 = (p2_gemm_gflops_b64 * 1e9) / (p2_gemm_bytes_b64 * 1e6)  # 361.4 FLOPs/B

# Pre-compressed 768-dim (done ONCE at index-build / eviction time using frozen W_comp_static)
comp_p1_b1_kib = 15 * d_dag * 2 / KiB + 0.5     # 23.0 KiB
comp_p2_b1_kib = 16 * d_dag * 2 / KiB           # 24.0 KiB
comp_p1_b64_mib = 64 * comp_p1_b1_kib / 1024.0  # 1.4375 MiB
comp_p2_b64_mib = 64 * comp_p2_b1_kib / 1024.0  # 1.500 MiB
comp_p1_b64_dma_us = (64 * comp_p1_b1_kib) / pcie_bw_kib_us  # 129.1 us
comp_p2_b64_dma_us = (64 * comp_p2_b1_kib) / pcie_bw_kib_us  # 134.7 us

# 1-Phase Pre-Compressed 75-node (15 parents + all 60 children) in 128-slot M_DAG (192.5 KiB/req)
comp_1ph75_b1_kib = 75 * d_dag * 2 / KiB + 0.5  # 113.0 KiB (smaller than 124.5 KiB raw 2-phase!)
comp_1ph75_b64_mib = 64 * comp_1ph75_b1_kib / 1024.0  # 7.0625 MiB
comp_1ph75_b64_dma_us = (64 * comp_1ph75_b1_kib) / pcie_bw_kib_us  # 634.4 us (still ~10x hidden!)
mdag_128_kib = 128 * d_dag * 2 / KiB + 0.5      # 192.5 KiB
mdag_128_b64_mib = 64 * mdag_128_kib / 1024.0   # 12.03 MiB

# --- 6. Charikar 256-bit SimHash Bound & TPU v5e-8 ICI Check ---
sigma_256 = 0.5 / math.sqrt(256)          # 0.03125
delta_theta_1sigma_deg = sigma_256 * 180  # 5.625 deg
delta_theta_95ci_deg = 1.96 * delta_theta_1sigma_deg  # 11.025 deg

# TPU v5e-8 training memory & ICI
full_logits_8k_2x_gb = 2 * 8192 * V * 4 / 1e9  # 16.274 GB
chunk_512_logits_fp32_mb = 512 * V * 4 / 1e6   # 508.56 MB
grad_allreduce_fp32_mb = p_adapter_total * 4 / 1e6  # 50.14 MB
# Ring all-reduce traffic per chip = 2*(P-1)/P * M = 1.75 * 50.14 = 87.75 MB
# TPU v5e ICI bandwidth is 400 GB/s bidirectional (200 GB/s unidirectional per chip across 4 links = 50 GB/s/link, 2D torus)
ici_ring_time_400_ms = (2 * (8 - 1) / 8 * grad_allreduce_fp32_mb) / (400 * 1e3) * 1e3  # 0.219 ms
ici_ring_time_200_ms = (2 * (8 - 1) / 8 * grad_allreduce_fp32_mb) / (200 * 1e3) * 1e3  # 0.439 ms

# Print full diagnostic summary
print("=== 1. BACKBONE & ADAPTER PARAMETER AUDIT ===")
print(f"Qwen3.5-2B Text LM exact params: {text_total_params:,} (spec: 1,881,825,088, diff: {text_total_params - 1881825088})")
print(f"  embed_tokens: {embed_params:,} | non-embed 24L: {text_non_embed_params:,} | norm: {final_norm_params:,}")
print(f"  FA layer: {fa_layer_params:,} (x6={6*fa_layer_params:,}) | DN layer: {dn_layer_params:,} (x18={18*dn_layer_params:,})")
print(f"Adapter total trainable params: {p_adapter_total:,} (spec: 12,535,077, diff: {p_adapter_total - 12535077})")
print(f"  OrthoInj={p_orthoinj:,}, LoRA={p_lora_total:,}, CrossAttn={p_crossattn:,}, DualComp={p_dual_comp:,}")
print(f"  Optional Coda LoRA (#20,#21): {p_coda_lora_opt:,} (spec: 917,512)")
print(f"  Adapter % of Text LM: {100*p_adapter_total/text_total_params:.4f}% (spec: 0.67%)")
print(f"  FP16/BF16 size: {adapter_fp16_mb:.2f} MB | AdamW FP32 (16B/p): {adapter_adamw_fp32_gb:.3f} GB")
print(f"  Saved ckpt (master+m+v+bf16=14B/p): {adapter_ckpt_exact_mb:.1f} MB | (w/ grads 18B/p): {adapter_ckpt_with_grad_mb:.1f} MB")

print("\n=== 2. KV+STATE & T4 VRAM AUDIT ===")
print(f"Stock 32K/128K: {stock_32k_mib:.2f} / {stock_128k_mib:.2f} MiB (spec: 403.7 / 1,555.7)")
print(f"Naive R=2 32K/128K: {naive_32k_mib:.2f} / {naive_128k_mib:.2f} MiB (spec: 538.3 / 2,074.3)")
print(f"Gemma 4 E2B 32K/128K: {gemma_32k_mib:.2f} / {gemma_128k_mib:.2f} MiB (spec: 198.0 / 774.0)")
print(f"SubDAG-Loop fixed: {subdag_fixed_mib:.2f} MiB (spec: 67.8); reduction @128K: {(1 - subdag_fixed_mib/stock_128k_mib)*100:.2f}% (spec: 95.6%)")
print(f"T4 actual usable VRAM: {t4_actual_mib:.0f} MiB = {t4_actual_gib:.2f} GiB (SPEC ERROR: claims 15.36 GiB, overstating by {t4_spec_overstatement_mib:.2f} MiB!)")
print(f"Static weights VRAM: {total_weights_vram_mb:.1f} MB ({total_weights_vram_mib:.1f} MiB); free for KV+State (after 1 GiB ws): {t4_free_kv_mib:.1f} MiB ({t4_free_kv_mib/1024:.2f} GiB)")
print(f"B_max @ 128K: Stock={bmax_stock_128k}, Naive={bmax_naive_128k}, SubDAG={bmax_subdag_128k} (B=64 uses {subdag_b64_kv_gib:.2f} GiB, leaving {t4_remaining_after_b64_mib/1024:.2f} GiB FREE!)")
print(f"B=64 evicted pools @128K: raw 2048-dim = {raw_pool_b64_mib:.2f} MiB ({100*raw_pool_b64_mib/t4_remaining_after_b64_mib:.2f}% of remaining VRAM); comp 768-dim = {comp_pool_b64_mib:.2f} MiB ({100*comp_pool_b64_mib/t4_remaining_after_b64_mib:.2f}% of remaining VRAM)")

print("\n=== 3. CALIBRATED DRAM ROOFLINE AUDIT (B=1) ===")
print(f"Stock weights (W4 + INT8 head): {stock_weights_read_mb:.2f} MB (spec: 1,216.7)")
print(f"Core 8L weights (W4): {core8_weights_read_mb:.2f} MB (spec: 236.0)")
print(f"t>=1 slicing (all W4): -{sliced_total_w4_mb:.2f} MB (spec: -28.32) | (if in_proj_a/b FP16): -{sliced_total_ab_fp16_mb:.2f} MB (spec: -28.90)")
print(f"Extra traffic if unquantizable small ops (in_proj_a/b N=16, conv1d, norms) stay FP16 across 24L: +{extra_fp16_unquant_24l_mb:.2f} MB")
print(f"Steady-state FP16 adapter reads: {adapter_steady_read_mb:.2f} MB (spec: 28.74)")
print(f"DRAM/tok @ 32K: Stock={dram_stock_32k:.1f} (1660.6), Naive={dram_naive_32k:.1f} (2044.6), SubDAG={dram_subdag_32k:.1f} (1568.6), delta={roofline_32k_delta_pct:.2f}% (-5.5%)")
print(f"DRAM/tok @ 128K: Stock={dram_stock_128k:.1f} (2868.6), Naive={dram_naive_128k:.1f} (3655.2), SubDAG={dram_subdag_128k:.1f} (1568.6)")
print(f"Roofline @ 128K (INT8 head): {roofline_128k_vs_stock_int8:.3f}x vs Stock (spec: 1.829x), {roofline_128k_vs_naive_int8:.3f}x vs Naive (spec: 2.330x)")
print(f"Roofline @ 128K (FP16 head): {roofline_128k_vs_stock_fp16head:.3f}x vs Stock (spec: 1.626x)")

print("\n=== 4. TWO-PHASE PCIe 3.0 PREFETCH & PRE-COMPRESSED ALTERNATIVE ===")
print(f"Core #12..#18 windows: B=1 t0={win_b1_t0_mb:.1f} MB (231.1), t1={win_b1_t1_mb:.1f} MB (204.6) | B=64 t0={win_b64_t0_mb:.1f} MB (1626.5), t1={win_b64_t1_mb:.1f} MB (1166.6)")
print(f"Core #12..#18 linear AI @ B=64: {core7_ai_b64:.1f} FLOPs/B ({core7_gemm_gflops_b64:.2f} GFLOPs / {core7_weights_w4_mb:.1f} MB; T4 FP16 ridge = 203 FLOPs/B)")
print(f"v2.0.3 Raw 2048-dim 2-Phase: B=1 ({raw_p1_b1_kib:.1f}+{raw_p2_b1_kib:.1f}={raw_p1_b1_kib+raw_p2_b1_kib:.1f} KiB) | B=64 DMA ({raw_p1_b64_dma_us:.1f}+{raw_p2_b64_dma_us:.1f} us) + P2 GEMM ({p2_gemm_gflops_b64:.2f} GFLOPs, AI={p2_gemm_ai_b64:.1f})")
print(f"Pre-Comp 768-dim 2-Phase:    B=1 ({comp_p1_b1_kib:.1f}+{comp_p2_b1_kib:.1f}={comp_p1_b1_kib+comp_p2_b1_kib:.1f} KiB) | B=64 DMA ({comp_p1_b64_dma_us:.1f}+{comp_p2_b64_dma_us:.1f} us) + 0 GPU GEMM!")
print(f"Pre-Comp 768-dim 1-Phase (15P+60C in 128-slot M_DAG={mdag_128_kib:.1f} KiB): B=1 {comp_1ph75_b1_kib:.1f} KiB | B=64 {comp_1ph75_b64_mib:.2f} MiB ({comp_1ph75_b64_dma_us:.1f} us) + 0 GPU GEMM + fixes steady-state child mismatch!")

print("\n=== 5. SIMHASH & TPU v5e-8 CHECKS ===")
print(f"SimHash256: sigma={sigma_256:.5f}, 1sigma=+/-{delta_theta_1sigma_deg:.3f} deg, 95% CI=+/-{delta_theta_95ci_deg:.3f} deg")
print(f"Logits: 2x8K FP32={full_logits_8k_2x_gb:.2f} GB (spec: 16.27); 512-tok FP32={chunk_512_logits_fp32_mb:.2f} MB (spec: 508.6)")
print(f"TPU v5e-8 ICI ring all-reduce (50.14 MB FP32): {ici_ring_time_400_ms:.3f} ms @ 400 GB/s | {ici_ring_time_200_ms:.3f} ms @ 200 GB/s (spec: 0.22-0.44 ms)")


async def record_audit_tables():
    if qualia is None:
        print("\n(Skipping Qualia table recording outside Qualia runtime.)")
        return
    # Table 1: Numerical verification of spec claims vs independent recomputation
    verify_rows = [
        {
            "metric": "Qwen3.5-2B text LM frozen params",
            "spec_value": 1881825088.0,
            "verified_value": float(text_total_params),
            "unit": "params",
            "status": "exact_match",
            "note": "Exact match to config.json after stripping visual.* and mtp.*",
        },
        {
            "metric": "Trainable adapter params",
            "spec_value": 12535077.0,
            "verified_value": float(p_adapter_total),
            "unit": "params",
            "status": "exact_match",
            "note": "OrthoInj(530433)+LoRA(3866658)+CrossAttn(4987393)+DualComp(3150593)",
        },
        {
            "metric": "Optional Coda LoRA params (#20,#21)",
            "spec_value": 917512.0,
            "verified_value": float(p_coda_lora_opt),
            "unit": "params",
            "status": "exact_match",
            "note": "2 DeltaNet layers x (458752 LoRA + 4 gates)",
        },
        {
            "metric": "Qwen3.5-2B Stock KV+State @ 128K",
            "spec_value": 1555.7,
            "verified_value": round(stock_128k_mib, 2),
            "unit": "MiB",
            "status": "exact_match",
            "note": "6 Full Attn (1536.0 MiB) + 18 DeltaNet w/ width-4 conv (19.69 MiB)",
        },
        {
            "metric": "Gemma 4 E2B KV cache @ 128K",
            "spec_value": 774.0,
            "verified_value": round(gemma_128k_mib, 2),
            "unit": "MiB",
            "status": "exact_match",
            "note": "Verified from google/gemma-4-E2B config.json: 12 sliding (6 MiB) + 3 global (768 MiB)",
        },
        {
            "metric": "SubDAG-Loop v2.0.3 KV+State fixed",
            "spec_value": 67.8,
            "verified_value": round(subdag_fixed_mib, 2),
            "unit": "MiB",
            "status": "exact_match",
            "note": "48.0 MiB (4K KV) + 0.094 MiB (M_DAG) + 19.69 MiB (18 DeltaNet); -95.64% vs Stock @128K",
        },
        {
            "metric": "Tesla T4 usable VRAM capacity",
            "spec_value": 15.36,
            "verified_value": round(t4_actual_gib, 2),
            "unit": "GiB",
            "status": "discrepancy",
            "note": "T4 nvidia-smi reports 15360 MiB = 15.00 GiB, NOT 15.36 GiB (+368.6 MiB unit-conversion error)",
        },
        {
            "metric": "DRAM/tok Stock AR @ 128K (INT8 lm_head)",
            "spec_value": 2868.6,
            "verified_value": round(dram_stock_128k, 1),
            "unit": "MB",
            "status": "exact_match",
            "note": "1216.7 MB weights + 1610.6 MB KV + 41.3 MB DeltaNet R+W",
        },
        {
            "metric": "DRAM/tok SubDAG-Loop v2.0.3 @ 128K",
            "spec_value": 1568.6,
            "verified_value": round(dram_subdag_128k, 1),
            "unit": "MB",
            "status": "exact_match",
            "note": "Assumes in_proj_a/b (N=16) W4 quantized; keeping in_proj_a/b+conv+norms FP16 adds +2.49 MB",
        },
        {
            "metric": "Roofline speedup @ 128K vs Stock (INT8 lm_head)",
            "spec_value": 1.829,
            "verified_value": round(roofline_128k_vs_stock_int8, 3),
            "unit": "x",
            "status": "exact_match",
            "note": "Drops to 1.626x if lm_head stays FP16; at 32K traffic drops -5.54% only",
        },
        {
            "metric": "Roofline speedup @ 128K vs Naive Looped",
            "spec_value": 2.330,
            "verified_value": round(roofline_128k_vs_naive_int8, 3),
            "unit": "x",
            "status": "exact_match",
            "note": "3655.2 MB / 1568.6 MB",
        },
        {
            "metric": "B=64 @128K evicted pool (2048-dim raw) vs remaining T4 VRAM",
            "spec_value": 62.0,
            "verified_value": round(raw_pool_b64_mib, 2),
            "unit": "MiB",
            "status": "design_paradox",
            "note": "62.0 MiB raw (23.25 MiB pre-compressed 768-dim) is only 0.81% (0.30%) of ~7.4 GiB remaining T4 VRAM",
        },
    ]
    tbl_verify = qualia.table(
        "hl2c-v203-numerical-audit",
        title="H-L2C-Adapter v2.0.3 numerical verification audit",
        replace_own=True,
    )
    r1 = await tbl_verify.write(
        verify_rows,
        row_ids=[f"audit-{i:02d}" for i in range(len(verify_rows))],
    )
    print("\nRecorded hl2c-v203-numerical-audit:", r1)

    # Table 2: Prefetch architecture design alternatives comparison
    prefetch_rows = [
        {
            "design": "v2.0.3 Spec: Raw 2048-dim 2-Phase (64-slot M_DAG)",
            "mdag_kib_per_req": round(mdag_64_bytes / KiB, 1),
            "b1_pcie_kib": round(raw_p1_b1_kib + raw_p2_b1_kib, 1),
            "b64_pcie_mib": round(raw_p1_b64_mib + raw_p2_b64_mib, 2),
            "b64_dma_us": round(raw_p1_b64_dma_us + raw_p2_b64_dma_us, 1),
            "gpu_proj_gflops_b64": round(p2_gemm_gflops_b64 * (31 / 16), 2),
            "steady_state_leaf_parity": "BROKEN (only 16/60 children in slots 16..31 during 99% monolithic graph)",
        },
        {
            "design": "Alt A: Pre-Compressed 768-dim 2-Phase (64-slot M_DAG)",
            "mdag_kib_per_req": round(mdag_64_bytes / KiB, 1),
            "b1_pcie_kib": round(comp_p1_b1_kib + comp_p2_b1_kib, 1),
            "b64_pcie_mib": round(comp_p1_b64_mib + comp_p2_b64_mib, 2),
            "b64_dma_us": round(comp_p1_b64_dma_us + comp_p2_b64_dma_us, 1),
            "gpu_proj_gflops_b64": 0.0,
            "steady_state_leaf_parity": "BROKEN unless Phase 2 runs every token (breaks monolithic CUDA graph)",
        },
        {
            "design": "Alt B (Recommended): Pre-Compressed 768-dim 1-Phase 15P+60C (128-slot M_DAG)",
            "mdag_kib_per_req": round(mdag_128_kib, 1),
            "b1_pcie_kib": round(comp_1ph75_b1_kib, 1),
            "b64_pcie_mib": round(comp_1ph75_b64_mib, 2),
            "b64_dma_us": round(comp_1ph75_b64_dma_us, 1),
            "gpu_proj_gflops_b64": 0.0,
            "steady_state_leaf_parity": "EXACT (all 60 children resident; preserves 99% monolithic graph & zero mid-loop sync)",
        },
    ]
    tbl_prefetch = qualia.table(
        "hl2c-v203-prefetch-alternatives",
        title="Sub-DAG prefetch architecture comparison (B=1 and B=64)",
        replace_own=True,
    )
    r2 = await tbl_prefetch.write(
        prefetch_rows,
        row_ids=["spec-raw-2ph", "alt-comp-2ph", "alt-comp-1ph-128slot"],
    )
    print("Recorded hl2c-v203-prefetch-alternatives:", r2)


if __name__ == "__main__":
    try:
        asyncio.run(record_audit_tables())
    except RuntimeError:
        print("\n(Skipping Qualia table recording outside Qualia runtime.)")
