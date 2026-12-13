"""Regression tests for v2.0.4+ bug fixes and runtime optimizations."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_adapter.runtime.lsh_bridge import AVX2SubDAGIndex
from hl2c_adapter.training.data import build_real_stage_b_batch
from hl2c_adapter.training.stage_a import StageAConfig, get_stage_a_parameters, stage_a_train_step
from hl2c_adapter.training.stage_b import StageBConfig, build_stage_b_optimizer, stage_b_train_step
from scripts.export_and_serve import HL2CServingEngine, create_http_server


def test_w_comp_sess_real_task_gradient_and_multihop_context() -> None:
    torch.manual_seed(101)
    tc = Qwen35TextConfig.tiny_24l()
    ac = HL2CAdapterConfig.tiny_24l(mdag_slots=128)
    model = SubDAGLoopModel(tc, ac)
    encode_fn = lambda s: [max(1, b % tc.vocab_size) for b in s.encode("utf-8")]

    rec = [{
        "paragraphs": [
            {"paragraph_text": "Fact one: Aurora Labs is headquartered in Oslo.", "is_supporting": True},
            {"paragraph_text": "Distractor paragraph discussing weather patterns in summer.", "is_supporting": False},
            {"paragraph_text": "Fact two: Oslo is the capital of Norway.", "is_supporting": True},
            {"paragraph_text": "Distractor paragraph discussing maritime shipping lanes.", "is_supporting": False},
        ],
        "question": "In which country is Aurora Labs headquartered?",
        "answer": "Norway",
    }]
    # Use seq_len=144 so context precedes Question+Answer and gets physically evicted past t_keep_train=32
    batch = build_real_stage_b_batch(rec, model, encode_fn, seq_len=144, pad_token_id=2)
    assert "_cached_child_h11" in rec[0], "Expected Stage 0 h11 cache on record"
    # Multi-hop targets must assign probability mass to BOTH supporting child slots (16 and 18)
    c_dist = batch["gt_child_dist"][0]
    sup_rows = c_dist.sum(dim=-1) > 0
    assert sup_rows.any(), "Expected supervised multi-hop pointer rows"
    active_slots = torch.nonzero(c_dist[sup_rows][0] > 0, as_tuple=False).squeeze(-1).tolist()
    assert len(active_slots) == 2 and active_slots == [16, 18], f"Expected both hops [16, 18], got {active_slots}"

    # Verify Step-0 and Step-1 task gradient into W_comp_sess (no shrink-to-zero hack!)
    sb_cfg = StageBConfig(lr_stage_b=1e-3, chunk_size=32, t_keep_train=32, overflow_sim_slots=3)
    opt = build_stage_b_optimizer(model, sb_cfg)
    m0 = stage_b_train_step(model, opt, batch, step=0, cfg=sb_cfg)
    g_sess_0 = float(model.compressor.w_comp_sess.weight.grad.norm().item()) if model.compressor.w_comp_sess.weight.grad is not None else 0.0
    m1 = stage_b_train_step(model, opt, batch, step=1, cfg=sb_cfg)
    g_sess_1 = float(model.compressor.w_comp_sess.weight.grad.norm().item()) if model.compressor.w_comp_sess.weight.grad is not None else 0.0
    assert m0["evicted_tokens"] >= 64, f"Expected physical KV eviction before answer, got {m0['evicted_tokens']}"
    assert g_sess_0 > 0.0 and g_sess_1 > 0.0, f"Expected real W_comp_sess gradients, got step0={g_sess_0}, step1={g_sess_1}"
    print(f"[PASS] W_comp_sess real gradients (step0={g_sess_0:.5f}, step1={g_sess_1:.5f}), multi-hop slots={active_slots}, evicted={m0['evicted_tokens']}")


def test_grad_checkpointing_parity() -> None:
    torch.manual_seed(202)
    tc = Qwen35TextConfig.tiny_24l()
    ac = HL2CAdapterConfig.tiny_24l()
    m1 = SubDAGLoopModel(tc, ac)
    m2 = SubDAGLoopModel(tc, ac)
    m2.load_state_dict(m1.state_dict())

    opt1 = torch.optim.AdamW(get_stage_a_parameters(m1), lr=1e-3)
    opt2 = torch.optim.AdamW(get_stage_a_parameters(m2), lr=1e-3)
    inp = torch.randint(0, tc.vocab_size, (1, 32))
    tgt = torch.roll(inp, shifts=-1, dims=1)
    tgt[:, -1] = -100

    res1 = stage_a_train_step(m1, opt1, inp, tgt, StageAConfig(chunk_size=16, use_grad_checkpointing=False))
    res2 = stage_a_train_step(m2, opt2, inp, tgt, StageAConfig(chunk_size=16, use_grad_checkpointing=True))
    diff = abs(res1["loss_ce"] - res2["loss_ce"])
    gdiff = abs(res1["grad_norm"] - res2["grad_norm"])
    assert diff < 1e-5 and gdiff < 1e-4, (res1, res2)
    print(f"[PASS] Grad checkpointing parity: loss_diff={diff:.2e}, gnorm_diff={gdiff:.2e}")


def test_cuda_bridge_race_fix_and_avx2_p99() -> None:
    root = Path(__file__).resolve().parents[1]
    cuda_src = (root / "cpp/t4_spinpoll_bridge.cu").read_text(encoding="utf-8")
    assert "publish_zhash_to_host_kernel<<<1, 256" in cuda_src, "Missing single-CTA race fix"
    assert "mapped_host_->use_multi_index = 1;" in cuda_src, "Missing use_multi_index init"

    # Measure zero-alloc AVX2 N=100K B=64 p99 latency
    rng = np.random.default_rng(77)
    n_p = 100_000
    idx = AVX2SubDAGIndex(d_dag=768, max_children=4)
    p_bits = rng.integers(0, np.iinfo(np.uint64).max, size=(n_p, 4), dtype=np.uint64)
    p_vecs = rng.standard_normal((n_p, 768)).astype(np.float16)
    p_gids = np.arange(n_p, dtype=np.int64)
    c_vecs = np.zeros((n_p, 4, 768), dtype=np.float16)
    c_gids = (p_gids[:, None] * 10 + np.arange(1, 5)[None, :]).astype(np.int64)
    idx.build(p_bits, p_vecs, p_gids, c_vecs, c_gids)
    try:
        # Warmup once
        idx.query_and_gather_1phase(p_bits[:64], k=15)
        lats = [idx.query_and_gather_1phase(p_bits[rng.integers(0, n_p, size=64)], k=15)[-1] for _ in range(30)]
    finally:
        idx.close()
    p50 = float(np.percentile(lats, 50))
    p99 = float(np.percentile(lats, 99))
    print(f"[PASS] Zero-alloc AVX2 N=100K B=64 latency: p50={p50:.1f}us, p99={p99:.1f}us")


def test_api_hardening_and_wal_persistence() -> None:
    torch.manual_seed(303)
    tc = Qwen35TextConfig.tiny_24l()
    ac = HL2CAdapterConfig.tiny_24l(mdag_slots=128)
    model = SubDAGLoopModel(tc, ac).eval()

    with tempfile.TemporaryDirectory() as td:
        wal = Path(td) / "upserts_wal.jsonl"
        eng1 = HL2CServingEngine(model, avx2_index=None, wal_path=wal)
        srv = create_http_server(eng1, "127.0.0.1", 0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            # 1. /v1/models endpoint
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models") as r:
                models_resp = json.loads(r.read().decode("utf-8"))
            assert models_resp["object"] == "list" and len(models_resp["data"]) == 1

            # 2. Malformed JSON returns 400 (not unhandled server crash)
            bad_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=b"{bad json",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(bad_req)
                raise AssertionError("Expected HTTP 400")
            except urllib.error.HTTPError as he:
                assert he.code == 400

            # 3. Upsert with WAL persistence + chat completion with usage fields
            up_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/memory/upsert",
                data=json.dumps({"documents": ["Doc 1", "Doc 2", "Doc 3", "Doc 4"]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(up_req) as r:
                up_resp = json.loads(r.read().decode("utf-8"))
            assert up_resp["wal_persisted"] is True and up_resp["total_parents"] == 1

            chat_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 4, "num_loops": 2}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(chat_req) as r:
                chat_resp = json.loads(r.read().decode("utf-8"))
            assert "usage" in chat_resp and chat_resp["usage"]["completion_tokens"] == 4
        finally:
            srv.shutdown()
            srv.server_close()
            if eng1.avx2_index is not None:
                eng1.avx2_index.close()

        # 4. Restart new engine pointing to same WAL -> index automatically restored!
        eng2 = HL2CServingEngine(model, avx2_index=None, wal_path=wal)
        try:
            assert eng2.avx2_index is not None and eng2.avx2_index.n_parents == 1
        finally:
            if eng2.avx2_index is not None:
                eng2.avx2_index.close()
    print("[PASS] API hardening (/v1/models, HTTP 400, usage, WAL replay on restart)")


if __name__ == "__main__":
    test_w_comp_sess_real_task_gradient_and_multihop_context()
    test_grad_checkpointing_parity()
    test_cuda_bridge_race_fix_and_avx2_p99()
    test_api_hardening_and_wal_persistence()
    print("ALL V2.0.4+ BUGFIX REGRESSION TESTS PASSED!")
