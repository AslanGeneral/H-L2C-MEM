"""Week 1 Day-1 Verification Script #1: Kaggle TPU v5e-8 (Flax NNX/JAX + deltanet-tpu) & Gate D.

Usage:
  # On Kaggle TPU v5e-8 with HuggingFace Qwen/Qwen3.5-2B:
  python scripts/day1_tpu_v5e8_verify.py --mode hf --safetensors /path/to/model.safetensors --config /path/to/config.json

  # Local CPU Gate D synthetic smoke (exact 24-layer topology):
  python scripts/day1_tpu_v5e8_verify.py --mode synthetic
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.backbone_pt import HybridKVCache
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_adapter.jax_tpu.qwen35_nnx import _HAS_DELTANET_TPU, _HAS_JAX, jax_deltanet_layer_pass


def verify_4tap_cross_chunk_parity(
    model: SubDAGLoopModel,
    chunk_size: int = 16,
    total_len: int = 32,
    deltanet_boundary_chunk: int = 512,
) -> dict:
    """Gate D(iv): Verify exact FP32 train-decode equivalence at t=1 across chunk boundaries.

    Checks BOTH:
    1. Exact single DeltaNet layer t=1 4-tap carry-over across deltanet_boundary_chunk -> 2*chunk (< 1e-5 FP32).
    2. Full 32-effective-layer end-to-end chunked vs. M=1 autoregressive decode parity (< 1e-4 FP32).
    """
    model.eval()
    bsz = 1

    # 1. Exact Gate D(iv): Single Core DeltaNet layer (#12) across 512 -> 1024 boundary in FP32
    dn = model.backbone.layers[model.adapter_cfg.core_start].linear_attn
    assert dn is not None
    t_dn = 2 * deltanet_boundary_chunk
    x0 = torch.randn(bsz, t_dn, model.text_cfg.hidden_size)
    x1 = torch.randn(bsz, t_dn, model.text_cfg.hidden_size)

    c_ch = HybridKVCache(model.text_cfg)
    with torch.no_grad():
        _ = dn(x0[:, :deltanet_boundary_chunk], c_ch, pass_idx=0, record_pass0_snapshot=True)
        y1_ch_0 = dn(x1[:, :deltanet_boundary_chunk], c_ch, pass_idx=1)
        _ = dn(x0[:, deltanet_boundary_chunk:], c_ch, pass_idx=0, record_pass0_snapshot=True)
        y1_ch_1 = dn(x1[:, deltanet_boundary_chunk:], c_ch, pass_idx=1)
    y1_ch = torch.cat([y1_ch_0, y1_ch_1], dim=1)

    c_dec = HybridKVCache(model.text_cfg)
    y1_dec_list = []
    with torch.no_grad():
        for t in range(t_dn):
            _ = dn(x0[:, t : t + 1], c_dec, pass_idx=0, record_pass0_snapshot=False)
            y1_dec_list.append(dn(x1[:, t : t + 1], c_dec, pass_idx=1))
    y1_dec = torch.cat(y1_dec_list, dim=1)
    diff_dn = (y1_ch - y1_dec).abs()
    dn_max_all = float(diff_dn.max().item())
    dn_max_boundary = float(diff_dn[:, deltanet_boundary_chunk : deltanet_boundary_chunk + 4].max().item())

    # 2. Full 32-effective-layer end-to-end chunk vs. M=1 decode parity
    ids = torch.randint(0, model.text_cfg.vocab_size, (bsz, total_len))
    with torch.no_grad():
        for m in model.lora_modules.values():
            for lora in m.values():
                lora.lora_b.normal_(std=0.02)
        model.orthoinj.b_in.normal_(std=0.02)

    cache_chunk = HybridKVCache(model.text_cfg, n_sink=model.adapter_cfg.n_sink, t_keep=total_len + 16)
    chunk_logits = []
    with torch.no_grad():
        for start in range(0, total_len, chunk_size):
            end = min(start + chunk_size, total_len)
            pos = torch.arange(start, end).unsqueeze(0)
            out = model(ids[:, start:end], position_ids=pos, cache=cache_chunk, subdag_buffer=None, num_loops=2)
            chunk_logits.append(out.logits)
    logits_chunk = torch.cat(chunk_logits, dim=1)

    cache_dec = HybridKVCache(model.text_cfg, n_sink=model.adapter_cfg.n_sink, t_keep=total_len + 16)
    dec_logits = []
    with torch.no_grad():
        for t in range(total_len):
            pos = torch.tensor([[t]], dtype=torch.long)
            out = model(ids[:, t : t + 1], position_ids=pos, cache=cache_dec, subdag_buffer=None, num_loops=2)
            dec_logits.append(out.logits)
    logits_dec = torch.cat(dec_logits, dim=1)

    diff_e2e = (logits_chunk - logits_dec).abs()
    return {
        "deltanet_512_1024_max_abs_diff": dn_max_all,
        "deltanet_boundary_j012_max_abs_diff": dn_max_boundary,
        "e2e_32L_max_abs_diff": float(diff_e2e.max().item()),
        "passed_lt_1e5": bool(dn_max_all < 1e-5 and float(diff_e2e.max().item()) < 1e-4),
    }


def verify_jax_deltanet_parity(model: SubDAGLoopModel) -> dict:
    """Gate D(iii): Verify JAX standalone DeltaNet layer against PyTorch reference (< 1e-4)."""
    if not _HAS_JAX:
        return {"status": "skipped_no_jax", "has_jax": False, "has_deltanet_tpu": _HAS_DELTANET_TPU}

    import jax.numpy as jnp

    layer = model.backbone.layers[12].linear_attn
    assert layer is not None
    bsz, seq_len = 1, 16
    x_pt = torch.randn(bsz, seq_len, model.text_cfg.hidden_size)
    cache_pt = HybridKVCache(model.text_cfg)
    with torch.no_grad():
        y0_pt = layer(x_pt, cache_pt, pass_idx=0, record_pass0_snapshot=True)
        x1_pt = torch.randn(bsz, seq_len, model.text_cfg.hidden_size)
        y1_pt = layer(x1_pt, cache_pt, pass_idx=1)

    layer_w = {
        "in_proj_q.weight": jnp.asarray(layer.in_proj_q.weight.detach().numpy()),
        "in_proj_kv.weight": jnp.asarray(layer.in_proj_kv.weight.detach().numpy()),
        "in_proj_z.weight": jnp.asarray(layer.in_proj_z.weight.detach().numpy()),
        "in_proj_a.weight": jnp.asarray(layer.in_proj_a.weight.detach().numpy()),
        "in_proj_b.weight": jnp.asarray(layer.in_proj_b.weight.detach().numpy()),
        "conv1d.weight": jnp.asarray(layer.conv1d.weight.detach().numpy()),
        "A_log": jnp.asarray(layer.A_log.detach().numpy()),
        "dt_bias": jnp.asarray(layer.dt_bias.detach().numpy()),
        "norm.weight": jnp.asarray(layer.norm.weight.detach().numpy()),
        "out_proj.weight": jnp.asarray(layer.out_proj.weight.detach().numpy()),
    }
    conv0 = jnp.zeros((bsz, model.text_cfg.linear_conv_dim, 4), dtype=jnp.float32)
    s0 = jnp.zeros((bsz, model.text_cfg.linear_num_value_heads, model.text_cfg.linear_key_head_dim, model.text_cfg.linear_value_head_dim), dtype=jnp.float32)
    y0_jax, conv1, s1, snap = jax_deltanet_layer_pass(jnp.asarray(x_pt.numpy()), layer_w, conv0, s0, model.text_cfg, pass_idx=0)
    y1_jax, _, _, _ = jax_deltanet_layer_pass(jnp.asarray(x1_pt.numpy()), layer_w, conv1, s1, model.text_cfg, pass_idx=1, pass0_snap=snap)

    err0 = float(torch.from_numpy(y0_jax.__array__().copy()).sub(y0_pt).abs().max().item())
    err1 = float(torch.from_numpy(y1_jax.__array__().copy()).sub(y1_pt).abs().max().item())
    return {
        "status": "executed",
        "has_deltanet_tpu": _HAS_DELTANET_TPU,
        "max_abs_diff_t0": err0,
        "max_abs_diff_t1": err1,
        "passed_lt_1e4": bool(max(err0, err1) < 1e-4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="H-L2C-Adapter v2.0.4 Day-1 TPU v5e-8 & Gate D Verifier")
    parser.add_argument("--mode", choices=["synthetic", "hf"], default="synthetic")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--safetensors", type=str, default=None)
    args = parser.parse_args()

    if args.mode == "synthetic":
        tc = Qwen35TextConfig.tiny_24l()
        ac = HL2CAdapterConfig.tiny_24l()
        model = SubDAGLoopModel(tc, ac)
        chunk_res = verify_4tap_cross_chunk_parity(model, chunk_size=16, total_len=32)
        jax_res = verify_jax_deltanet_parity(model)
        report = {
            "mode": "synthetic_24L",
            "four_tap_boundary_parity": chunk_res,
            "jax_parity": jax_res,
        }
        print(json.dumps(report, indent=2))
        assert chunk_res["passed_lt_1e5"], f"4-tap boundary parity failed: {chunk_res}"
    else:
        assert args.config and args.safetensors, "--config and --safetensors are required in --mode hf"
        from safetensors.torch import load_file

        tc = Qwen35TextConfig.from_hf_json(args.config)
        ac = HL2CAdapterConfig()
        model = SubDAGLoopModel(tc, ac)
        load_stats = model.backbone.load_from_hf_state_dict(load_file(args.safetensors), strict=True)
        chunk_res = verify_4tap_cross_chunk_parity(model, chunk_size=512, total_len=1024)
        jax_res = verify_jax_deltanet_parity(model)
        print(json.dumps({"load_stats": load_stats, "four_tap_512_1024": chunk_res, "jax_parity": jax_res}, indent=2))


if __name__ == "__main__":
    main()
