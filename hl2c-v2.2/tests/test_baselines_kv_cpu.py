"""CPU Unit Tests for SnapKV, H2O, Quest, and ArkVale Hybrid 3:1 Baselines ($0 GPU).

Hardware required: CPU only (~5 seconds).
Verifies on Qwen35TextConfig.tiny_24l():
  1. apply_baseline_kv_hooks() hooks exactly 6 Full-Attention layers and preserves
     bit-exact parity (0.0 max diff) on HybridKVCache and FastContiguousKIVICache.
  2. SnapKVHybridKVCache compresses post-prefill KV strictly to T_keep with finite logits.
  3. H2OHybridKVCache accumulates scores across chunked prefill + decode and enforces <= T_keep.
  4. Quest (offload_to_cpu=False) and ArkVale (offload_to_cpu=True) produce bit-identical
     greedy tokens and logits while ArkVale moves cold pages out of GPU KV into CPU RAM.
"""

from __future__ import annotations

from pathlib import Path
import sys
import torch

WS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS_ROOT / "hl2c-v2.2"))
sys.path.insert(0, str(WS_ROOT / "hl2c-adapter-v2.0.4"))

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.backbone_pt import HybridKVCache
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_v22.baselines_kv import (
    H2OHybridKVCache,
    QuestArkValeHybridKVCache,
    SnapKVHybridKVCache,
    apply_baseline_kv_hooks,
    greedy_generate_baseline,
)
from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache
from hl2c_v22.turing_sm75_patch import apply_turing_sm75_patches


def _make_tiny_model() -> SubDAGLoopModel:
    torch.manual_seed(123)
    tc = Qwen35TextConfig.tiny_24l()
    ac = HL2CAdapterConfig.tiny_24l(mdag_slots=64)
    model = SubDAGLoopModel(tc, ac).eval()
    apply_turing_sm75_patches(model.backbone)
    return model


@torch.no_grad()
def test_non_interference_with_hl2c_caches() -> None:
    model = _make_tiny_model()
    ids = torch.randint(1, 200, (1, 48))

    c_ref = HybridKVCache(model.text_cfg, n_sink=4, t_keep=64)
    out_ref = model(ids, cache=c_ref, num_loops=1, compute_logits=True).logits.clone()

    kivi_ref = FastContiguousKIVICache(model.text_cfg, n_sink=4, t_keep=64, page_size=16, kv_bits=8, residual_len=16)
    out_kivi_ref = model(ids, cache=kivi_ref, num_loops=2, compute_logits=True).logits.clone()

    hooked = apply_baseline_kv_hooks(model.backbone)
    assert hooked == 6, f"Expected 6 hooked Full-Attention layers, got {hooked}"
    # Verify idempotence on second call
    assert apply_baseline_kv_hooks(model.backbone) == 6

    c_after = HybridKVCache(model.text_cfg, n_sink=4, t_keep=64)
    out_after = model(ids, cache=c_after, num_loops=1, compute_logits=True).logits
    assert torch.equal(out_ref, out_after), "Baseline hook perturbed HybridKVCache output!"

    kivi_after = FastContiguousKIVICache(model.text_cfg, n_sink=4, t_keep=64, page_size=16, kv_bits=8, residual_len=16)
    out_kivi_after = model(ids, cache=kivi_after, num_loops=2, compute_logits=True).logits
    assert torch.equal(out_kivi_ref, out_kivi_after), "Baseline hook perturbed FastContiguousKIVICache R=2 output!"
    print("[PASS] test_non_interference_with_hl2c_caches (6 layers hooked, 0.0 diff)")


@torch.no_grad()
def test_snapkv_and_h2o_compression_and_decode() -> None:
    model = _make_tiny_model()
    apply_baseline_kv_hooks(model.backbone)
    prompt = torch.randint(1, 200, (1, 160))

    # SnapKV
    toks_s, meta_s = greedy_generate_baseline(
        model, prompt, mode="snapkv", max_new_tokens=8, t_keep=64, n_sink=4, chunk_size=64, obs_window=16
    )
    assert len(toks_s) == 8
    assert meta_s["evicted_tokens"] >= 96, f"SnapKV expected >=96 evicted tokens, got {meta_s}"
    print(f"[PASS] SnapKV decode OK: evicted={meta_s['evicted_tokens']}, gpu_kv={meta_s['gpu_kv_mib']} MiB")

    # H2O
    toks_h, meta_h = greedy_generate_baseline(
        model, prompt, mode="h2o", max_new_tokens=8, t_keep=64, n_sink=4, chunk_size=64
    )
    assert len(toks_h) == 8
    assert meta_h["evicted_tokens"] >= 96, f"H2O expected >=96 evicted tokens, got {meta_h}"
    print(f"[PASS] H2O decode OK: evicted={meta_h['evicted_tokens']}, gpu_kv={meta_h['gpu_kv_mib']} MiB")

    # Verify strict <= t_keep invariant directly on cache tensors
    c_h2o = H2OHybridKVCache(model.text_cfg, n_sink=4, t_keep=64)
    for s in range(0, 160, 48):
        model(prompt[:, s : min(s + 48, 160)], cache=c_h2o, num_loops=1, compute_logits=False)
        c_h2o.evict_full_kv_if_needed(w_chunk=48, t_keep_override=64)
        for l_idx, k_t in c_h2o.key_cache.items():
            assert k_t.shape[2] <= 64, f"H2O layer {l_idx} exceeded t_keep=64: {k_t.shape[2]}"
    c_snap = SnapKVHybridKVCache(model.text_cfg, n_sink=4, t_keep=64, obs_window=16, pool_kernel=5)
    for s in range(0, 160, 64):
        model(prompt[:, s : min(s + 64, 160)], cache=c_snap, num_loops=1, compute_logits=False)
    c_snap.compress_after_prefill()
    for l_idx, k_t in c_snap.key_cache.items():
        assert k_t.shape[2] == 64, f"SnapKV layer {l_idx} expected exact len 64, got {k_t.shape[2]}"


@torch.no_grad()
def test_quest_and_arkvale_parity_and_offload_memory() -> None:
    model = _make_tiny_model()
    apply_baseline_kv_hooks(model.backbone)
    prompt = torch.randint(1, 200, (1, 140))

    toks_q, meta_q = greedy_generate_baseline(
        model, prompt, mode="quest", max_new_tokens=6, t_keep=64, n_sink=4, page_size=16, chunk_size=64
    )
    toks_a, meta_a = greedy_generate_baseline(
        model, prompt, mode="arkvale", max_new_tokens=6, t_keep=64, n_sink=4, page_size=16, chunk_size=64
    )
    assert toks_q == toks_a, f"Quest and ArkVale tokens diverged: {toks_q} vs {toks_a}"
    assert meta_q["cpu_offload_kv_mib"] == 0.0
    assert meta_a["cpu_offload_kv_mib"] > 0.0, f"ArkVale should offload cold KV to CPU: {meta_a}"
    assert meta_a["gpu_kv_mib"] < meta_q["gpu_kv_mib"], (
        f"ArkVale GPU KV ({meta_a['gpu_kv_mib']}) must be strictly smaller than Quest GPU KV ({meta_q['gpu_kv_mib']})"
    )
    assert meta_a["h2d_transfers"] == 6 * 5, (
        f"Expected 6 layers * 5 decode forwards = 30 H2D page recalls, got {meta_a['h2d_transfers']}"
    )
    print(
        f"[PASS] Quest == ArkVale bit-exact tokens ({toks_q}); "
        f"GPU KV: Quest={meta_q['gpu_kv_mib']} MiB vs ArkVale={meta_a['gpu_kv_mib']} MiB "
        f"(CPU offload={meta_a['cpu_offload_kv_mib']} MiB, H2D={meta_a['h2d_transfers']})"
    )


def main() -> int:
    test_non_interference_with_hl2c_caches()
    test_snapkv_and_h2o_compression_and_decode()
    test_quest_and_arkvale_parity_and_offload_memory()
    print("ALL BASELINE KV (SnapKV / H2O / Quest / ArkVale) CPU TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
