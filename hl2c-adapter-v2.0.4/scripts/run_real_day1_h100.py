"""Real-Hardware Day-1 Verification on NVIDIA H100 80GB with Qwen/Qwen3.5-2B Weights."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.backbone_pt import HybridKVCache, _HAS_FLA, measure_untied_int8_lm_head_delta_ppl
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_adapter.runtime.t4_runner import benchmark_linear_shapes_t4, build_v204_quantization_plan
from scripts.day1_t4_lsh_quant_verify import run_fail_fast_lsh_validation
from scripts.day1_tpu_v5e8_verify import verify_4tap_cross_chunk_parity


async def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    mdir = repo / "models" / "Qwen3.5-2B"
    ddir = repo / "data"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tc = Qwen35TextConfig.from_hf_json(mdir / "config.json")
    ac = HL2CAdapterConfig(mdag_slots=128)
    model = SubDAGLoopModel(tc, ac)
    sf = sorted(mdir.glob("*.safetensors"))[0]
    load_stats = model.backbone.load_from_hf_state_dict(load_file(str(sf)), strict=True)
    tok = AutoTokenizer.from_pretrained(str(mdir))

    # 1. Exact Gate D(iv) 512 -> 1024 4-tap carry-over on REAL Qwen3.5-2B Layer #12 in FP32 on GPU!
    dn_layer = model.backbone.layers[12].linear_attn.to(dev, dtype=torch.float32).eval()
    t_dn = 1024
    torch.manual_seed(42)
    x0 = torch.randn(1, t_dn, tc.hidden_size, device=dev, dtype=torch.float32) * 0.1
    x1 = torch.randn(1, t_dn, tc.hidden_size, device=dev, dtype=torch.float32) * 0.1
    c_ch = HybridKVCache(tc)
    with torch.no_grad():
        _ = dn_layer(x0[:, :512], c_ch, pass_idx=0, record_pass0_snapshot=True)
        y1_a = dn_layer(x1[:, :512], c_ch, pass_idx=1)
        _ = dn_layer(x0[:, 512:], c_ch, pass_idx=0, record_pass0_snapshot=True)
        y1_b = dn_layer(x1[:, 512:], c_ch, pass_idx=1)
    y1_ch = torch.cat([y1_a, y1_b], dim=1)

    c_dec = HybridKVCache(tc)
    y1_dec_list = []
    with torch.no_grad():
        for t in range(t_dn):
            _ = dn_layer(x0[:, t : t + 1], c_dec, pass_idx=0, record_pass0_snapshot=False)
            y1_dec_list.append(dn_layer(x1[:, t : t + 1], c_dec, pass_idx=1))
    y1_dec = torch.cat(y1_dec_list, dim=1)
    diff_dn = (y1_ch - y1_dec).abs()
    dn_max_all = float(diff_dn.max().item())
    dn_max_bdy = float(diff_dn[:, 512:516].max().item())
    dn_layer.cpu()

    # 2. Move full real Qwen3.5-2B to H100 BF16 & verify Gate D(i) + real UntiedInt8Linear lm_head on WikiText-2 test!
    model = model.to(device=dev, dtype=torch.bfloat16).eval()
    wt2_docs = [json.loads(l)["text"] for l in (ddir / "val_wikitext2_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = tok.encode("\n\n".join(wt2_docs[:8]), truncation=True, max_length=1025, return_tensors="pt").to(dev)
    with torch.no_grad():
        out_r1 = model(ids[:, :-1], num_loops=1, subdag_buffer=None)
        int8_res = measure_untied_int8_lm_head_delta_ppl(out_r1.h23, ids[:, 1:], model.backbone.lm_head)

    # 3. BUG-04 Quantization manifest + GPU cuBLAS M in {1, 8, 32, 64} linear microbenchmark + 10K AVX2 LSH check
    plan = build_v204_quantization_plan(model, use_untied_int8_lm_head=True)
    ab_locked = sum(1 for e in plan if ("in_proj_a" in e.module_name or "in_proj_b" in e.module_name) and e.precision == "FP16_locked")
    w4_count = sum(1 for e in plan if e.precision == "W4_group128")
    gpu_bench = benchmark_linear_shapes_t4(batch_sizes=(1, 8, 32, 64), warmup=10, iters=50)
    lsh_10k = run_fail_fast_lsh_validation(n_parents=10000, hidden_size=256, n_queries=100)

    report = {
        "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "has_fla": _HAS_FLA,
        "load_stats": load_stats,
        "trainable_params": model.count_trainable_parameters(),
        "real_4tap_512_1024_max_diff": round(dn_max_all, 6),
        "real_4tap_boundary_j012_max_diff": round(dn_max_bdy, 6),
        "real_int8_lm_head_wt2": int8_res,
        "bug04_ab_fp16_locked": ab_locked,
        "bug04_w4_group128_layers": w4_count,
        "lsh_10k_check": lsh_10k,
        "gpu_cublas_bench": gpu_bench,
    }
    out_path = repo / "artifacts" / "day1_h100_verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "gpu_cublas_bench"}, indent=2))
    print(f"GPU cuBLAS sample (M=1..64, 2048x4096): {[r for r in gpu_bench if r['K']==2048 and r['N']==4096]}")

    try:
        import qualia  # type: ignore[import-not-found]
        tbl = qualia.table("hl2c-day1-h100-gates", title="Real Qwen3.5-2B Day-1 H100 verification gates", replace_own=True)
        row = {
            "gpu_name": report["gpu_name"],
            "has_fla": bool(_HAS_FLA),
            "frozen_params": int(load_stats["loaded_unique_params"]),
            "stripped_visual_params": int(load_stats["stripped_visual_params"]),
            "stripped_mtp_params": int(load_stats["stripped_mtp_params"]),
            "trainable_params": int(report["trainable_params"]),
            "four_tap_512_1024_max_diff": float(dn_max_all),
            "four_tap_boundary_max_diff": float(dn_max_bdy),
            "int8_wt2_ppl_fp": float(int8_res["ppl_fp"]),
            "int8_wt2_ppl_int8": float(int8_res["ppl_int8"]),
            "int8_wt2_delta_ppl": float(int8_res["delta_ppl"]),
            "int8_wt2_rel_ppl_drift": float(int8_res["rel_ppl_drift"]),
            "ab_fp16_locked": int(ab_locked),
            "w4_layers": int(w4_count),
            "lsh_10k_recall15_multi": float(lsh_10k["recall15_multi_index_avx2"]),
            "lsh_10k_b1_us": float(lsh_10k["latency_b1_1phase_us"]),
            "lsh_10k_b64_us": float(lsh_10k["latency_b64_1phase_us"]),
        }
        rec = await tbl.write([row], row_ids=["h100-day1-real-qwen35-2b"])
        print("Recorded Day-1 H100 gates to Qualia:", rec)
    except Exception as exc:
        print(f"Skipping Qualia table write: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
