"""CPU Unit & Invariant Test Suite for H-L2C v2.2 KV-Cache & Sub-DAG Upgrades ($0 GPU)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

WS_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = WS_ROOT / "hl2c-adapter-v2.0.4"
sys.path.insert(0, str(WS_ROOT / "hl2c-v2.2"))
sys.path.insert(0, str(REPO_ROOT))

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.backbone_pt import HybridKVCache
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_adapter.subdag_memory import SubDAGBuffer
from hl2c_v22.kv_cache_v22 import (
    KIVIHybridKVCache,
    apply_fair_sdpa_and_prerope_patch,
    kivi_dequantize_kv,
    kivi_quantize_kv,
)
from hl2c_v22.subdag_v22 import (
    CenterRadiusParentIndex,
    PLSSConcisePostprocessor,
    SubDAGv22Router,
    load_aligned_ext3k_store,
)


def test_kivi_int8_int4_quantization_and_memory() -> None:
    torch.manual_seed(42)
    k = torch.randn(1, 2, 128, 256, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 128, 256, dtype=torch.bfloat16)
    raw_bytes = k.numel() * 2 + v.numel() * 2

    b8 = kivi_quantize_kv(k, v, bits=8)
    k8, v8 = kivi_dequantize_kv(b8, torch.bfloat16)
    assert b8.nbytes() < raw_bytes * 0.55, f"INT8 compression too weak: {b8.nbytes()} vs {raw_bytes}"
    assert (k.float() - k8.float()).abs().mean().item() < 0.02

    b4 = kivi_quantize_kv(k, v, bits=4)
    k4, v4 = kivi_dequantize_kv(b4, torch.bfloat16)
    assert b4.nbytes() < raw_bytes * 0.30, f"INT4 compression too weak: {b4.nbytes()} vs {raw_bytes}"
    assert (k.float() - k4.float()).abs().mean().item() < 0.15


def test_smooth_eviction_and_prerope_offload() -> None:
    tc = Qwen35TextConfig.tiny_24l()
    ac = HL2CAdapterConfig.tiny_24l(mdag_slots=128)
    model = SubDAGLoopModel(tc, ac).eval()
    apply_fair_sdpa_and_prerope_patch(model.backbone)

    # 1. Verify smooth page_size=64 eviction vs 512 cliff on KIVI INT8 cache
    cache_i8 = KIVIHybridKVCache(tc, n_sink=16, t_keep=256, page_size=64, kv_bits=8, residual_len=64)
    ids = torch.randint(1, 200, (1, 320))
    for s in range(0, 320, 64):
        _ = model(ids[:, s : s + 64], cache=cache_i8, num_loops=1, compute_logits=False)
        cache_i8.evict_full_kv_if_needed(w_chunk=64, t_keep_override=256)
    fa0 = [i for i, t in enumerate(tc.layer_types) if t == "full_attention"][0]
    assert cache_i8.active_kv_len(fa0) == 256, f"Expected exact 256 active len, got {cache_i8.active_kv_len(fa0)}"
    # Single decode token past cap evicts only 64 tokens (not 512!)
    _ = model(torch.randint(1, 200, (1, 1)), cache=cache_i8, num_loops=1, compute_logits=True)
    ev = cache_i8.evict_full_kv_if_needed(w_chunk=64, t_keep_override=256)
    assert ev == 64 and cache_i8.active_kv_len(fa0) == 193, f"Expected ev=64 len=193, got ev={ev} len={cache_i8.active_kv_len(fa0)}"
    st = cache_i8.clone_state_summary()
    assert st["full_attn_kv_quant_bytes"] > 0

    # 2. Verify Pre-RoPE CPU page offload & zero-reprefill page recall
    cache_pr = KIVIHybridKVCache(tc, n_sink=16, t_keep=192, page_size=64, kv_bits=16, enable_prerope_offload=True)
    for s in range(0, 320, 64):
        _ = model(ids[:, s : s + 64], cache=cache_pr, num_loops=1, compute_logits=False)
        cache_pr.evict_full_kv_if_needed(w_chunk=64, t_keep_override=192)
    assert len(cache_pr.offloaded_pages[fa0]) >= 2, "Expected >=2 CPU-offloaded Pre-RoPE pages"
    out_dec = model(torch.randint(1, 200, (1, 1)), cache=cache_pr, num_loops=1, compute_logits=True)
    assert torch.isfinite(out_dec.logits).all(), "Non-finite logits during Pre-RoPE page swap-in!"


def test_fair_sdpa_numerical_parity_vs_original() -> None:
    torch.manual_seed(0)
    tc = Qwen35TextConfig.tiny_24l()
    ac = HL2CAdapterConfig.tiny_24l(mdag_slots=128)
    m_orig = SubDAGLoopModel(tc, ac).eval()
    m_fair = SubDAGLoopModel(tc, ac).eval()
    m_fair.load_state_dict(m_orig.state_dict())
    apply_fair_sdpa_and_prerope_patch(m_fair.backbone)

    ids = torch.randint(1, 200, (1, 192))
    c1 = HybridKVCache(tc, n_sink=16, t_keep=1024)
    c2 = HybridKVCache(tc, n_sink=16, t_keep=1024)
    with torch.no_grad():
        for s in range(0, 192, 64):
            o1 = m_orig(ids[:, s : s + 64], cache=c1, num_loops=1, compute_logits=True)
            o2 = m_fair(ids[:, s : s + 64], cache=c2, num_loops=1, compute_logits=True)
            diff = (o1.logits - o2.logits).abs().max().item()
            assert diff < 1e-5, f"Fair SDPA diverged from original by {diff}"


def test_early_exit_layer19_exact_ptr_parity() -> None:
    torch.manual_seed(7)
    tc = Qwen35TextConfig.tiny_24l()
    ac = HL2CAdapterConfig.tiny_24l(mdag_slots=128)
    model = SubDAGLoopModel(tc, ac).eval()

    buf = SubDAGBuffer(ac, batch_size=1, device=torch.device("cpu"), dtype=torch.float32)
    p_vecs = torch.randn(4, ac.d_dag)
    c_vecs = torch.randn(4, ac.max_children_per_parent, ac.d_dag)
    p_gids = [10, 20, 30, 40]
    c_gids = [[11, 12, 13, 14], [21, 22, 23, 24], [31, 32, 33, 34], [41, 42, 43, 44]]
    buf.load_static_subgraph_1phase(0, p_vecs, p_gids, c_vecs, c_gids)

    q_ids = torch.randint(1, 200, (1, 24))
    # Full model forward (runs Coda 20..23)
    with torch.no_grad():
        full_out = model(q_ids, cache=HybridKVCache(tc, n_sink=16, t_keep=256), subdag_buffer=buf, num_loops=2, compute_logits=False)
    ref_p = full_out.cross_attn_outputs[0].ptr_logits[0, -1, 1:5].float()
    ref_p_logp = torch.log_softmax(ref_p, dim=-1)

    class _DummyTok:
        def encode(self, s, **kw):
            return list(range(1, 12))

    from hl2c_adapter.lossless_page_router import EvictedPageStore
    rtr = SubDAGv22Router(model, _DummyTok(), EvictedPageStore())
    p_scores, c_scores, null_mass = rtr._early_exit_score_mdag_slots(q_ids, buf, t_keep=256)
    for i, pg in enumerate(p_gids):
        assert abs(p_scores[pg] - float(ref_p_logp[i].item())) < 1e-5, f"Early-exit ptr mismatch at {pg}"
    assert len(c_scores) == 16 and 0.0 <= null_mass <= 1.0


def test_aligned_ext3k_and_center_radius_index() -> None:
    arr, store, pref = load_aligned_ext3k_store(
        REPO_ROOT / "artifacts" / "production_corpus",
        REPO_ROOT / "data" / "external_corpus_knowledge.jsonl",
    )
    assert len(store.pages) == 12065, f"Expected exact 12,065 aligned chunks, got {len(store.pages)}"
    cr_idx = CenterRadiusParentIndex(arr["child_vecs"], arr["child_gids"], arr["parent_gids"])
    q = torch.from_numpy(arr["child_vecs"][100, 2].astype(np.float32))
    top15 = [pg for pg, _ in cr_idx.top_k_parents(q, k=15)]
    assert int(arr["parent_gids"][100]) in top15, "Center-Radius BBox missed exact child's parent!"

    plss = PLSSConcisePostprocessor()
    plss.register_pages([store.get_page(int(arr["child_gids"][0, 0]))])
    cleaned = plss.splice_and_clean("The answer is: Bombardier Inc.\nExtra line")
    assert cleaned == "Bombardier Inc."


if __name__ == "__main__":
    test_kivi_int8_int4_quantization_and_memory()
    test_smooth_eviction_and_prerope_offload()
    test_fair_sdpa_numerical_parity_vs_original()
    test_early_exit_layer19_exact_ptr_parity()
    test_aligned_ext3k_and_center_radius_index()
    print("ALL 5 H-L2C v2.2 CPU INVARIANT TESTS PASSED.")
