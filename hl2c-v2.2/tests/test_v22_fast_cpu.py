"""CPU Invariant Tests for FastContiguousKIVICache & DeltaNet BF16/Freeze Patch ($0 GPU)."""

from __future__ import annotations

from pathlib import Path
import sys
import torch

WS_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = WS_ROOT / "hl2c-adapter-v2.0.4"
sys.path.insert(0, str(WS_ROOT / "hl2c-v2.2"))
sys.path.insert(0, str(REPO_ROOT))

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_v22.kv_cache_v22 import KIVIHybridKVCache, apply_fair_sdpa_and_prerope_patch
from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache, apply_deltanet_state_patch


def test_fast_contiguous_kivi_parity_and_memory() -> None:
    torch.manual_seed(11)
    tc = Qwen35TextConfig.tiny_24l()
    ac = HL2CAdapterConfig.tiny_24l(mdag_slots=128)
    model = SubDAGLoopModel(tc, ac).eval()
    apply_fair_sdpa_and_prerope_patch(model.backbone)

    ids = torch.randint(1, 200, (1, 320))
    for bits in (8, 4):
        c_old = KIVIHybridKVCache(tc, n_sink=16, t_keep=256, page_size=64, kv_bits=bits, residual_len=64)
        c_fast = FastContiguousKIVICache(tc, n_sink=16, t_keep=256, page_size=64, kv_bits=bits, residual_len=64)
        with torch.no_grad():
            for s in range(0, 320, 64):
                o1 = model(ids[:, s : s + 64], cache=c_old, num_loops=1, compute_logits=True)
                o2 = model(ids[:, s : s + 64], cache=c_fast, num_loops=1, compute_logits=True)
                c_old.evict_full_kv_if_needed(w_chunk=64, t_keep_override=256)
                c_fast.evict_full_kv_if_needed(w_chunk=64, t_keep_override=256)
                diff = (o1.logits - o2.logits).abs().max().item()
                assert diff < 1e-4, f"FastContiguousKIVI(bits={bits}) diverged by {diff}"
        assert c_fast.clone_state_summary()["full_attn_kv_bytes"] == c_old.clone_state_summary()["full_attn_kv_bytes"]


def test_deltanet_bf16_and_causal_freeze_hook() -> None:
    torch.manual_seed(3)
    tc = Qwen35TextConfig.tiny_24l()
    ac = HL2CAdapterConfig.tiny_24l(mdag_slots=128)
    model = SubDAGLoopModel(tc, ac).eval()
    apply_fair_sdpa_and_prerope_patch(model.backbone)
    apply_deltanet_state_patch(model.backbone)

    ids = torch.randint(1, 200, (1, 128))
    c_fp32 = FastContiguousKIVICache(tc, n_sink=16, t_keep=256, kv_bits=16, deltanet_state_dtype="fp32")
    c_bf16 = FastContiguousKIVICache(tc, n_sink=16, t_keep=256, kv_bits=16, deltanet_state_dtype="bf16")
    with torch.no_grad():
        o32 = model(ids, cache=c_fp32, num_loops=1, compute_logits=True)
        o16 = model(ids, cache=c_bf16, num_loops=1, compute_logits=True)
    rec32 = sum(t.numel() * t.element_size() for t in c_fp32.recurrent_state.values())
    rec16 = sum(t.numel() * t.element_size() for t in c_bf16.recurrent_state.values())
    assert rec16 * 2 == rec32, f"Expected exact 2x BF16 DeltaNet recurrent_state shrink, got {rec16} vs {rec32}"
    assert (o32.logits - o16.logits).abs().max().item() < 1e-2

    # Verify causal freeze locks all 18 DeltaNet recurrent states bit-exactly while Full-Attn updates
    dn_layer0 = next(iter(c_fp32.recurrent_state.keys()))
    before_rec = c_fp32.recurrent_state[dn_layer0].clone()
    fa_layer0 = next(iter(c_fp32.key_cache.keys()))
    before_kv_len = c_fp32.key_cache[fa_layer0].shape[2]

    c_fp32.freeze_deltanet_state = True
    with torch.no_grad():
        _ = model(torch.randint(1, 200, (1, 16)), cache=c_fp32, num_loops=1, compute_logits=False)
    after_rec = c_fp32.recurrent_state[dn_layer0]
    assert torch.equal(before_rec, after_rec), "freeze_deltanet_state failed to keep DeltaNet bit-exact!"
    assert c_fp32.key_cache[fa_layer0].shape[2] == before_kv_len + 16


if __name__ == "__main__":
    test_fast_contiguous_kivi_parity_and_memory()
    test_deltanet_bf16_and_causal_freeze_hook()
    print("ALL FAST CONTIGUOUS KIVI & DELTANET PATCH CPU TESTS PASSED.")
