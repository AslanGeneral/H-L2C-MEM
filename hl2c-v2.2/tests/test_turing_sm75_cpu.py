"""CPU Verification Tests for Turing sm_75 Patch, Batched Exact Decode, and RULER-Core ($0 GPU)."""

from __future__ import annotations

from pathlib import Path
import sys
import torch

WS_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = WS_ROOT / "hl2c-adapter-v2.0.4"
KAGGLE_DIR = WS_ROOT / "hl2c-v2.2" / "kaggle"
sys.path.insert(0, str(WS_ROOT / "hl2c-v2.2"))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(KAGGLE_DIR))

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.backbone_pt import HybridKVCache, _gated_delta_rule_reference, l2norm
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache
from hl2c_v22.turing_sm75_patch import (
    apply_turing_sm75_patches,
    batched_greedy_generate_exact,
    torch_chunk_gated_delta_rule_turing,
)
from ruler_core_synth import generate_ruler_core_suite, score_ruler_prediction
from worker_t4_cal import greedy_generate_fast


def test_wy_chunk_deltanet_parity() -> None:
    torch.manual_seed(42)
    for t_len in (137, 512):
        b, h, d_k, d_v = 2, 4, 32, 32
        q_s = l2norm(torch.randn(b, h, t_len, d_k), dim=-1) * (d_k ** -0.5)
        k_n = l2norm(torch.randn(b, h, t_len, d_k), dim=-1)
        v = torch.randn(b, h, t_len, d_v)
        # Negative gates g <= 0 (matching -exp(A_log) * softplus(...))
        g = -torch.rand(b, h, t_len) * 0.5
        beta = torch.sigmoid(torch.randn(b, h, t_len))
        s0 = torch.randn(b, h, d_k, d_v) * 0.2

        for ro in (False, True):
            o_ref, s_ref = _gated_delta_rule_reference(q_s, k_n, v, g, beta, s0, read_only=ro)
            o_wy, s_wy = torch_chunk_gated_delta_rule_turing(q_s, k_n, v, g, beta, s0, read_only=ro, chunk_size=64)
            assert torch.isfinite(o_wy).all() and torch.isfinite(s_wy).all(), "Non-finite WY DeltaNet outputs!"
            diff_o = (o_ref - o_wy).abs().max().item()
            diff_s = (s_ref - s_wy).abs().max().item()
            assert diff_o < 1e-4, f"WY output diff={diff_o} >= 1e-4 (T={t_len}, ro={ro})"
            assert diff_s < 1e-4, f"WY state diff={diff_s} >= 1e-4 (T={t_len}, ro={ro})"


def test_turing_patches_and_fp16_clamp_telemetry() -> None:
    torch.manual_seed(7)
    tc = Qwen35TextConfig.tiny_24l()
    ac = HL2CAdapterConfig.tiny_24l(mdag_slots=128)
    model = SubDAGLoopModel(tc, ac).eval()
    info = apply_turing_sm75_patches(model.backbone)
    assert "active_sdpa_backend" in info

    # Inject 1e6 state into FP16 DeltaNet cache and run 1-step forward so clamp triggers without 96-step decay
    c = FastContiguousKIVICache(tc, n_sink=16, t_keep=128, page_size=64, kv_bits=8, residual_len=32, deltanet_state_dtype="fp16")
    dn_layer = [i for i, t in enumerate(tc.layer_types) if t == "linear_attention"][0]
    c.recurrent_state[dn_layer] = torch.full((1, tc.linear_num_value_heads, tc.linear_key_head_dim, tc.linear_value_head_dim), 1e6, dtype=torch.float32)
    c.conv_state[dn_layer] = torch.zeros((1, tc.linear_conv_dim, tc.linear_conv_kernel_dim), dtype=torch.float32)

    ids = torch.randint(1, 200, (1, 1))
    with torch.no_grad():
        out = model(ids, cache=c, num_loops=1, compute_logits=True)
    assert torch.isfinite(out.logits).all(), "Non-finite logits after FP16 clamp!"
    assert c.fp16_clamp_events >= 1, f"Expected fp16_clamp_events >= 1, got {c.fp16_clamp_events}"
    assert c.recurrent_state[dn_layer].dtype == torch.float16


def test_batched_greedy_exact_parity() -> None:
    torch.manual_seed(123)
    tc = Qwen35TextConfig.tiny_24l()
    ac = HL2CAdapterConfig.tiny_24l(mdag_slots=128)
    model = SubDAGLoopModel(tc, ac).eval()
    apply_turing_sm75_patches(model.backbone)

    class _ExactTok:
        eos_token_id = 255  # never triggered by normal small tokens unless hit
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(int(x)) for x in ids)

    tok = _ExactTok()
    prompts = [
        torch.randint(1, 240, (1, 35)),
        torch.randint(1, 240, (1, 71)),
        torch.randint(1, 240, (1, 129)),
    ]

    # 1. Stock R=1 pre-eviction parity
    b1_stock = []
    for p in prompts:
        c = HybridKVCache(tc, n_sink=16, t_keep=512)
        t_txt, _ = greedy_generate_fast(model, tok, p, c, num_loops=1, t_keep=512, max_new_tokens=20)
        b1_stock.append(t_txt)
    b3_stock = batched_greedy_generate_exact(
        model, tok, prompts, lambda _i, _p: HybridKVCache(tc, n_sink=16, t_keep=512),
        num_loops=1, t_keep=512, max_new_tokens=20, batch_size=3,
    )
    for i in range(3):
        assert b3_stock[i]["text"] == b1_stock[i], f"Stock B=3 mismatch at idx={i}: {b3_stock[i]['text']} vs {b1_stock[i]}"

    # 2. FastContiguousKIVICache INT8 R=2 BOTH pre-eviction (t_keep=512) AND post-eviction (t_keep=128)
    for t_keep, gen_len in ((512, 24), (128, 40)):
        b1_v22 = []
        for p in prompts:
            c = FastContiguousKIVICache(tc, n_sink=16, t_keep=t_keep, page_size=64, kv_bits=8, residual_len=32)
            t_txt, _ = greedy_generate_fast(model, tok, p, c, num_loops=2, t_keep=t_keep, page_size=64, max_new_tokens=gen_len)
            b1_v22.append(t_txt)
        b3_v22 = batched_greedy_generate_exact(
            model, tok, prompts,
            lambda _i, _p, _tk=t_keep: FastContiguousKIVICache(tc, n_sink=16, t_keep=_tk, page_size=64, kv_bits=8, residual_len=32),
            num_loops=2, t_keep=t_keep, page_size=64, max_new_tokens=gen_len, batch_size=3,
        )
        for i in range(3):
            assert b3_v22[i]["text"] == b1_v22[i], f"v2.2 INT8 (t_keep={t_keep}) B=3 mismatch at idx={i}: {b3_v22[i]['text']} vs {b1_v22[i]}"


def test_ruler_core_synth_and_scoring() -> None:
    class _WordTok:
        def encode(self, txt, add_special_tokens=False):
            return (txt or "").split()
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(x) for x in ids)

    mus_path = REPO_ROOT / "data" / "eval_musique_dev.json"
    samples = generate_ruler_core_suite(_WordTok(), mus_path, lengths=(512, 1024), n_per_task_len=2, seed=42)
    assert len(samples) == 16
    tasks_seen = {s["task"] for s in samples}
    assert tasks_seen == {"NIAH_MK", "VT", "CWE", "QA_MultiDoc"}, f"Missing tasks: {tasks_seen}"

    # Verify exact scoring on each task
    for s in samples:
        t = s["task"]
        g = s["gold"]
        if t == "NIAH_MK":
            assert score_ruler_prediction(t, f"The magic number is {g}.", g)["score"] == 1.0
        elif t == "VT":
            assert score_ruler_prediction(t, ", ".join(g), g)["score"] == 1.0
        elif t == "CWE":
            assert score_ruler_prediction(t, ", ".join(g), g)["score"] == 1.0
        elif t == "QA_MultiDoc":
            assert score_ruler_prediction(t, g[0], g)["score"] == 1.0


def test_true_causal_arm_isolation() -> None:
    """Verify Arm B split prefill matches monolithic greedy_generate_fast bit-for-bit,
    and Arm A/A0 share identical 6 Full-Attn KV tensors while isolating 18 DeltaNet states."""
    from worker_t4_cal import _clone_cache_for_causal_arm

    torch.manual_seed(99)
    tc = Qwen35TextConfig.tiny_24l()
    ac = HL2CAdapterConfig.tiny_24l(mdag_slots=128)
    model = SubDAGLoopModel(tc, ac).eval()
    apply_turing_sm75_patches(model.backbone)

    class _ExactTok:
        eos_token_id = 255
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(int(x)) for x in ids)

    tok = _ExactTok()
    full_ids = torch.randint(1, 240, (1, 140))
    prefix_ids = full_ids[:, :110]
    suffix_ids = full_ids[:, 110:]

    # Monolithic Arm B
    c_mono = FastContiguousKIVICache(tc, n_sink=16, t_keep=512, page_size=64, kv_bits=16)
    txt_mono, _ = greedy_generate_fast(model, tok, full_ids, c_mono, num_loops=2, t_keep=512, max_new_tokens=12)

    # Split Arm B via c_pages -> _clone_cache_for_causal_arm("remat")
    c_pages = FastContiguousKIVICache(tc, n_sink=16, t_keep=512, page_size=64, kv_bits=16)
    with torch.no_grad():
        _ = model(prefix_ids, cache=c_pages, num_loops=2, compute_logits=False)
    c_b = _clone_cache_for_causal_arm(c_pages, "remat")
    txt_b, _ = greedy_generate_fast(model, tok, suffix_ids, c_b, num_loops=2, t_keep=512, max_new_tokens=12)
    assert txt_b == txt_mono, f"Split Arm B diverged from monolithic: {txt_b} vs {txt_mono}"

    # Verify Arm A (stale) & Arm A0 (zero) share bit-identical Full-Attn KV with Arm B before suffix,
    # while holding genuinely different 18 DeltaNet states!
    c_stale = FastContiguousKIVICache(tc, n_sink=16, t_keep=512, page_size=64, kv_bits=16)
    with torch.no_grad():
        _ = model(torch.randint(1, 240, (1, 180)), cache=c_stale, num_loops=2, compute_logits=False)
    c_a = _clone_cache_for_causal_arm(c_pages, "stale", stale_deltanet_cache=c_stale)
    c_a0 = _clone_cache_for_causal_arm(c_pages, "zero")
    for k in c_pages.key_cache:
        assert torch.equal(c_a.key_cache[k], c_pages.key_cache[k])
        assert torch.equal(c_a0.key_cache[k], c_pages.key_cache[k])
    dn0 = next(iter(c_pages.recurrent_state))
    assert not torch.equal(c_a.recurrent_state[dn0], c_pages.recurrent_state[dn0])
    assert torch.equal(c_a0.recurrent_state[dn0], torch.zeros_like(c_pages.recurrent_state[dn0]))


if __name__ == "__main__":
    test_wy_chunk_deltanet_parity()
    test_turing_patches_and_fp16_clamp_telemetry()
    test_batched_greedy_exact_parity()
    test_ruler_core_synth_and_scoring()
    test_true_causal_arm_isolation()
    print("ALL 5 TURING SM_75 & CAUSAL ARM CPU TESTS PASSED.")
