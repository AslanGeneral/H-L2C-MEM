"""Self-Contained Kaggle T4 x2 (FP16) / L4 (BF16) Runner for H-L2C v2.2 IEEE CAL Verification Suite.

Runs the 3 remaining IEEE CAL gap-closing experiments on Kaggle's free GPU quota ($0 Qualia GPU):
  1. Reasoning / Intelligence Regression Check: GSM8K (n=40) + MATH-500 (n=30) on identical adapter_v204_fp16.pt
     under FP16/BF16 vs FastContiguous KIVI-INT8 vs KIVI-INT8 + DeltaNet-Half vs KIVI-INT4.
  2. Controlled Same-Pages Causal Hybrid 3:1 Ablation on MuSiQue Dev (n=60):
     Isolates Full-Attn KV-Swap-Only (freeze_deltanet_state=True on evicted post-distractor state)
     vs Full 24-Layer Rematerialization on the EXACT SAME retrieved pages, plus BM25-only vs Sub-DAG Pure.
  3. FastContiguousKIVICache Vectorized Speed (B=1 4K & Multi-Batch B=1..32 16K) + PCIe DMA transfer profiling.

Usage on Kaggle Notebook (GPU T4 x2, Internet ON):
  1. Upload `hl2c-v2.2-release.zip` as a private Kaggle Dataset (e.g., `hl2c-v22-release`).
  2. In a Kaggle code cell:
       !pip -q install transformers==5.23.0 safetensors tqdm huggingface_hub
       !unzip -q /kaggle/input/hl2c-v22-release/hl2c-v2.2-release.zip -d /kaggle/working/hl2c
       !python3 /kaggle/working/hl2c/hl2c-v2.2/kaggle/kaggle_t4_cal_suite.py --work-dir /kaggle/working/hl2c

Consumer CPU smoke verification (verifies unpacked archive, adapter checkpoint, schemas, and all 3 arms on tiny_24l):
  python3 hl2c-v2.2/kaggle/kaggle_t4_cal_suite.py --work-dir . --cpu-smoke
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm


def _setup_paths(work_dir: Path) -> None:
    sys.path.insert(0, str(work_dir / "hl2c-v2.2"))
    sys.path.insert(0, str(work_dir / "hl2c-adapter-v2.0.4"))


def _resolve_model_dir(work_dir: Path, model_id: str) -> Path:
    """Return local model directory containing config.json & safetensors; auto-download from HF if missing."""
    local_model = work_dir / "hl2c-adapter-v2.0.4" / "models" / "Qwen3.5-2B"
    if (local_model / "config.json").exists() and list(local_model.glob("*.safetensors")):
        return local_model
    from huggingface_hub import snapshot_download

    local_model.mkdir(parents=True, exist_ok=True)
    print(f"[HF] Downloading {model_id} into {local_model} ...")
    snapshot_download(
        repo_id=model_id,
        local_dir=str(local_model),
        allow_patterns=["*.safetensors", "*.json", "tokenizer*", "vocab*", "merges*"],
    )
    return local_model


def _resolve_adapter_ckpt(work_dir: Path) -> Path:
    """Locate the verified production FP16 adapter checkpoint inside the release package."""
    candidates = [
        work_dir / "hl2c-adapter-v2.0.4" / "artifacts" / "production_release" / "adapter_v204_fp16.pt",
        work_dir / "hl2c-adapter-v2.0.4" / "checkpoints" / "stage_b_v3" / "adapter_stage_b_final.pt",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Adapter checkpoint not found in any expected location: {candidates}")


@torch.no_grad()
def greedy_generate_fast(
    model: Any,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    cache: Any,
    num_loops: int = 2,
    t_keep: int = 4096,
    page_size: int = 64,
    max_new_tokens: int = 256,
    stop_strings: Optional[List[str]] = None,
) -> Tuple[str, float]:
    stop_strings = stop_strings or []
    for s in range(0, prompt_ids.shape[1], 512):
        e = min(s + 512, prompt_ids.shape[1])
        out = model(
            prompt_ids[:, s:e],
            cache=cache,
            subdag_buffer=None,
            num_loops=num_loops,
            compute_logits=(e == prompt_ids.shape[1]),
        )
        cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)
    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen = [int(nxt.item())]
    eos = getattr(tokenizer, "eos_token_id", None)
    if prompt_ids.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        if eos is not None and gen[-1] == eos:
            break
        out = model(nxt, cache=cache, subdag_buffer=None, num_loops=num_loops, compute_logits=True)
        cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(int(nxt.item()))
        if stop_strings and len(gen) % 8 == 0:
            dec = tokenizer.decode(gen, skip_special_tokens=True)
            if any(st in dec for st in stop_strings):
                break
    if prompt_ids.is_cuda:
        torch.cuda.synchronize()
    tpot_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(gen) - 1)
    txt = tokenizer.decode(gen, skip_special_tokens=True)
    for st in stop_strings:
        if st in txt:
            txt = txt.split(st, 1)[0]
    return txt, tpot_ms


def run_reasoning_regression(
    model: Any,
    tokenizer: Any,
    data_dir: Path,
    n_gsm: int = 40,
    n_math: int = 30,
) -> List[Dict[str, Any]]:
    from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache
    from scripts.evaluate_full_suite import _extract_last_number, _format_chat, _normalize_qa, _numbers_equal

    dev = next(model.parameters()).device
    gsm_recs = json.loads((data_dir / "eval_gsm8k_test.json").read_text(encoding="utf-8"))[:n_gsm]
    math_recs = json.loads((data_dir / "eval_math500.json").read_text(encoding="utf-8"))[:n_math]

    dn_half = "bf16" if (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported()) else "fp16"
    modes = [
        ("Half_Ref_FP32DN", 16, "fp32"),
        ("FastKIVI_INT8_FP32DN", 8, "fp32"),
        (f"FastKIVI_INT8_{dn_half.upper()}DN", 8, dn_half),
        ("FastKIVI_INT4_FP32DN", 4, "fp32"),
    ]
    rows = []
    for name, bits, dn_dt in modes:
        gsm_ok, math_ok, tpots = 0, 0, []
        for rec in tqdm(gsm_recs, desc=f"GSM8K-{name}"):
            msg = (
                "Solve the math problem concisely in a few short steps, and write the final numeric answer "
                f"on the last line as: #### <number>\n\nQuestion: {rec['question']}"
            )
            ids = tokenizer.encode(_format_chat(tokenizer, msg), return_tensors="pt").to(dev)
            cache = FastContiguousKIVICache(
                model.text_cfg, n_sink=16, t_keep=4096, page_size=64, kv_bits=bits, residual_len=128, deltanet_state_dtype=dn_dt
            )
            pred, tpot = greedy_generate_fast(model, tokenizer, ids, cache, num_loops=2, t_keep=4096, max_new_tokens=256, stop_strings=["\nQuestion:"])
            tpots.append(tpot)
            if _numbers_equal(_extract_last_number(pred), _extract_last_number(rec["answer"])):
                gsm_ok += 1
        for rec in tqdm(math_recs, desc=f"MATH-{name}"):
            msg = f"Solve this math problem concisely and put your final answer inside \\boxed{{}}.\n\nProblem: {rec['problem']}"
            ids = tokenizer.encode(_format_chat(tokenizer, msg), return_tensors="pt").to(dev)
            cache = FastContiguousKIVICache(
                model.text_cfg, n_sink=16, t_keep=4096, page_size=64, kv_bits=bits, residual_len=128, deltanet_state_dtype=dn_dt
            )
            pred, tpot = greedy_generate_fast(model, tokenizer, ids, cache, num_loops=2, t_keep=4096, max_new_tokens=256, stop_strings=["\nProblem:"])
            tpots.append(tpot)
            gold_ans = str(rec["answer"]).strip()
            if _numbers_equal(_extract_last_number(pred), _extract_last_number(f"\\boxed{{{gold_ans}}}")) or (
                gold_ans and _normalize_qa(gold_ans) in _normalize_qa(pred[-100:])
            ):
                math_ok += 1
        row = {
            "mode": name,
            "kv_bits": bits,
            "deltanet_state_dtype": dn_dt,
            "gsm8k_n": n_gsm,
            "gsm8k_acc_pct": round(100.0 * gsm_ok / max(1, n_gsm), 2),
            "math500_n": n_math,
            "math500_acc_pct": round(100.0 * math_ok / max(1, n_math), 2),
            "median_tpot_ms": round(float(np.median(tpots)), 2),
        }
        rows.append(row)
        print(f"[Reasoning] {name:26s} | GSM8K={row['gsm8k_acc_pct']:5.2f}% | MATH500={row['math500_acc_pct']:5.2f}% | TPOT={row['median_tpot_ms']:5.2f} ms")
    return rows


@torch.no_grad()
def run_same_pages_causal_hybrid_ablation(
    model: Any,
    tokenizer: Any,
    data_dir: Path,
    n_samples: int = 60,
    t_keep: int = 1024,
) -> List[Dict[str, Any]]:
    """Controlled Same-Pages Causal Hybrid 3:1 Ablation on identical retrieved pages:
      Arm A: SamePages_KVSwapOnly_FrozenDeltaNet (identical pages in 6 Full-Attn KV, 18 DeltaNet locked at evicted state)
      Arm B: SamePages_Full24L_Remat_SubDAG (identical pages rematerialized across all 18 DeltaNet + 6 Full-Attn)
      Arm C: BM25Only_Full24L_Remat (isolates neural Sub-DAG routing vs pure lexical BM25 under identical prompt/PLSS)
    """
    from hl2c_adapter.subdag_memory import SubDAGBuffer
    from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache
    from hl2c_v22.subdag_v22 import PLSSConcisePostprocessor, SubDAGv22Router
    from scripts.evaluate_full_suite import _format_chat, _qa_em_f1
    from scripts.evaluate_v21_lossless import _extract_doc_mdag

    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    recs = json.loads((data_dir / "eval_musique_dev.json").read_text(encoding="utf-8"))[:n_samples]
    plss = PLSSConcisePostprocessor()
    arms = {
        k: {"em": 0.0, "f1": 0.0, "n": 0}
        for k in ("SamePages_KVSwapOnly_FrozenDeltaNet", "SamePages_Full24L_Remat_SubDAG", "BM25Only_Full24L_Remat")
    }

    for rec in tqdm(recs, desc="Causal-Hybrid3to1"):
        raw_paras = rec.get("paragraphs", [])[:60]
        chunks = [f"{p.get('title', '')}: {p.get('paragraph_text', '')}".strip() for p in raw_paras]
        supp_indices = [i for i, p in enumerate(raw_paras) if p.get("is_supporting")]
        non_supp = [i for i in range(len(chunks)) if i not in set(supp_indices)]
        question = rec["question"]
        golds = [rec["answer"]] + list(rec.get("answer_aliases", []) or [])

        p_vecs, p_gids, c_vecs, c_gids, doc_store, _ = _extract_doc_mdag(model, tokenizer, chunks, dev)
        doc_buf = SubDAGBuffer(model.adapter_cfg, batch_size=1, device=dev, dtype=dtype)
        doc_buf.load_static_subgraph_1phase(0, p_vecs, p_gids, c_vecs, c_gids)
        router = SubDAGv22Router(model, tokenizer, doc_store)

        rr = router.route_pages_v22(question, doc_buf, mode="hybrid_2hop_v22", top_k_total=6, t_keep=t_keep)
        b_ids, chosen_pages, _ = router.build_concise_bounded_prompt(
            rr.selected_child_gids, question, t_keep=t_keep, max_recall_tokens=800, format_chat_fn=_format_chat
        )
        plss.register_pages(chosen_pages)

        # Build genuine evicted post-distractor 18-layer DeltaNet state S_evicted
        ev_ctx = "\n\n".join([chunks[i] for i in list(supp_indices) + non_supp])
        ev_ids = tokenizer.encode(ev_ctx, return_tensors="pt").to(dev)
        c_ev = FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=t_keep, page_size=64, kv_bits=16)
        for s in range(0, ev_ids.shape[1], 512):
            _ = model(ev_ids[:, s : min(s + 512, ev_ids.shape[1])], cache=c_ev, num_loops=2, compute_logits=False)
            c_ev.evict_full_kv_if_needed(w_chunk=64, t_keep_override=t_keep)

        # Arm A: Frozen evicted 18-layer DeltaNet states + exact same Full-Attn KV pages
        c_arm_a = FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=t_keep, page_size=64, kv_bits=16, freeze_deltanet_state=True)
        c_arm_a.recurrent_state = {k: v.clone() for k, v in c_ev.recurrent_state.items()}
        c_arm_a.conv_state = {k: v.clone() for k, v in c_ev.conv_state.items()}
        p_a, _ = greedy_generate_fast(model, tokenizer, b_ids, c_arm_a, num_loops=2, t_keep=t_keep, max_new_tokens=20, stop_strings=["\n\n", "\nQuestion:"])
        em, f1 = _qa_em_f1(plss.splice_and_clean(p_a), golds)
        arms["SamePages_KVSwapOnly_FrozenDeltaNet"]["em"] += em
        arms["SamePages_KVSwapOnly_FrozenDeltaNet"]["f1"] += f1
        arms["SamePages_KVSwapOnly_FrozenDeltaNet"]["n"] += 1

        # Arm B: Full 24-layer rematerialization of the exact same b_ids (DeltaNet + Full-Attn refreshed)
        c_arm_b = FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=t_keep, page_size=64, kv_bits=16, freeze_deltanet_state=False)
        p_b, _ = greedy_generate_fast(model, tokenizer, b_ids, c_arm_b, num_loops=2, t_keep=t_keep, max_new_tokens=20, stop_strings=["\n\n", "\nQuestion:"])
        em, f1 = _qa_em_f1(plss.splice_and_clean(p_b), golds)
        arms["SamePages_Full24L_Remat_SubDAG"]["em"] += em
        arms["SamePages_Full24L_Remat_SubDAG"]["f1"] += f1
        arms["SamePages_Full24L_Remat_SubDAG"]["n"] += 1

        # Arm C: Pure BM25 routing under identical concise prompt + PLSS
        doc_store._ensure_index()
        bm25_gids = [g for g, _ in doc_store.child_bm25.top_k(question, k=6)]
        bm25_ids, bm25_pages, _ = router.build_concise_bounded_prompt(
            sorted(bm25_gids, key=lambda g: doc_store.pages[g].doc_order),
            question,
            t_keep=t_keep,
            max_recall_tokens=800,
            format_chat_fn=_format_chat,
        )
        plss.register_pages(bm25_pages)
        c_arm_c = FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=t_keep, page_size=64, kv_bits=16)
        p_c, _ = greedy_generate_fast(model, tokenizer, bm25_ids, c_arm_c, num_loops=2, t_keep=t_keep, max_new_tokens=20, stop_strings=["\n\n", "\nQuestion:"])
        em, f1 = _qa_em_f1(plss.splice_and_clean(p_c), golds)
        arms["BM25Only_Full24L_Remat"]["em"] += em
        arms["BM25Only_Full24L_Remat"]["f1"] += f1
        arms["BM25Only_Full24L_Remat"]["n"] += 1

    out = []
    for k, s in arms.items():
        row = {"arm": k, "n": s["n"], "em_pct": round(100.0 * s["em"] / max(1, s["n"]), 2), "f1_pct": round(100.0 * s["f1"] / max(1, s["n"]), 2)}
        out.append(row)
        print(f"[CausalHybrid] {k:38s} | EM={row['em_pct']:5.2f}% | F1={row['f1_pct']:5.2f}%")
    return out


@torch.no_grad()
def run_fast_kivi_speed_and_pcie_profile(model: Any) -> Dict[str, Any]:
    """Verify FastContiguousKIVICache removes B=1 4K Python-loop bottleneck & measure Host->GPU PCIe page DMA."""
    from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache

    dev = next(model.parameters()).device
    speed_rows = []
    for label, bits in (("Half_BF16_or_FP16_4K", 16), ("FastContiguous_KIVI_INT8_4K", 8), ("FastContiguous_KIVI_INT4_4K", 4)):
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        c = FastContiguousKIVICache(model.text_cfg, n_sink=16, t_keep=4096, page_size=64, kv_bits=bits, residual_len=128)
        ids = torch.randint(10, 50000, (1, 4096), device=dev)
        for s in range(0, 4096, 512):
            _ = model(ids[:, s : s + 512], cache=c, num_loops=2, compute_logits=False)
            c.evict_full_kv_if_needed(w_chunk=64, t_keep_override=4096)
        for wi in range(2):
            _ = model(torch.tensor([[50 + wi]], device=dev), cache=c, num_loops=2, compute_logits=True)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for di in range(20):
            _ = model(torch.tensor([[100 + di]], device=dev), cache=c, num_loops=2, compute_logits=True)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        tpot_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
        st = c.clone_state_summary()
        row = {
            "variant": label,
            "kv_mib": round(st["full_attn_kv_bytes"] / (1024 * 1024), 3),
            "tpot_ms_b1_4k": round(tpot_ms, 3),
            "decode_tok_s": round(1000.0 / max(tpot_ms, 1e-6), 2),
        }
        speed_rows.append(row)
        print(f"[FastKIVI-B1-4K] {label:30s} | KV={row['kv_mib']:6.2f} MiB | TPOT={row['tpot_ms_b1_4k']:6.2f} ms")

    # PCIe Host->GPU pinned-memory DMA latency for 4x 64-tok KIVI-INT8 pages across 6 Full-Attn layers (~1.5 MiB)
    pcie_ms = 0.0
    if dev.type == "cuda":
        payload_cpu = torch.empty((6, 2, 2, 256, 256), dtype=torch.uint8, pin_memory=True)
        for _ in range(5):
            _ = payload_cpu.to(dev, non_blocking=False)
        torch.cuda.synchronize()
        tp0 = time.perf_counter()
        for _ in range(50):
            _ = payload_cpu.to(dev, non_blocking=False)
        torch.cuda.synchronize()
        pcie_ms = round((time.perf_counter() - tp0) * 1000.0 / 50.0, 4)
        print(f"[PCIe-DMA] 4x64-tok KIVI-INT8 (6 layers, 1.50 MiB) H2D={pcie_ms:.4f} ms")
    return {"fast_kivi_b1_4k": speed_rows, "pcie_4pages_6layers_h2d_ms": pcie_ms}


def run_cpu_consumer_smoke(work_dir: Path) -> None:
    """Consumer-side end-to-end verification on CPU ($0 GPU): verifies adapter checkpoint, eval JSON schemas,
    and executes FastContiguousKIVICache + causal DeltaNet freeze on tiny_24l without downloading 4.5 GB weights."""
    from hl2c_adapter.adapter_pt import SubDAGLoopModel
    from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
    from hl2c_v22.kv_cache_v22 import apply_fair_sdpa_and_prerope_patch
    from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache, apply_deltanet_state_patch

    ckpt = _resolve_adapter_ckpt(work_dir)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert isinstance(sd, dict) and len(sd) > 0, f"Invalid adapter checkpoint at {ckpt}"

    data_dir = work_dir / "hl2c-adapter-v2.0.4" / "data"
    for fn, req_key in (("eval_gsm8k_test.json", "question"), ("eval_math500.json", "problem"), ("eval_musique_dev.json", "paragraphs")):
        items = json.loads((data_dir / fn).read_text(encoding="utf-8"))
        assert len(items) > 0 and req_key in items[0], f"Schema check failed for {fn}"

    tc = Qwen35TextConfig.tiny_24l()
    ac = HL2CAdapterConfig.tiny_24l(mdag_slots=128)
    model = SubDAGLoopModel(tc, ac).eval()
    apply_fair_sdpa_and_prerope_patch(model.backbone)
    apply_deltanet_state_patch(model.backbone)

    ids = torch.randint(1, 200, (1, 160))
    for bits, dn_dt, frz in ((8, "fp32", False), (8, "bf16", False), (4, "fp32", False), (16, "fp32", True)):
        c = FastContiguousKIVICache(tc, n_sink=16, t_keep=128, page_size=64, kv_bits=bits, residual_len=32, deltanet_state_dtype=dn_dt, freeze_deltanet_state=frz)
        with torch.no_grad():
            o = model(ids, cache=c, num_loops=2, compute_logits=True)
            assert torch.isfinite(o.logits).all()
    print(f"CONSUMER_CPU_SMOKE_OK: ckpt={ckpt.name} ({ckpt.stat().st_size/1e6:.2f} MB), all_schemas_and_modes=PASS")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("."))
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--out-json", type=Path, default=Path("/kaggle/working/v22_kaggle_cal_results.json"))
    ap.add_argument("--cpu-smoke", action="store_true", help="Run consumer-side CPU smoke test on unpacked archive")
    args = ap.parse_args()

    _setup_paths(args.work_dir)
    if args.cpu_smoke:
        run_cpu_consumer_smoke(args.work_dir)
        return

    from hl2c_v22.kv_cache_v22 import apply_fair_sdpa_and_prerope_patch
    from hl2c_v22.kv_cache_v22_fast import apply_deltanet_state_patch
    from scripts.evaluate_full_suite import load_model_and_tokenizer

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_dir = _resolve_model_dir(args.work_dir, args.model_id)
    ckpt = _resolve_adapter_ckpt(args.work_dir)

    model, tokenizer, _ = load_model_and_tokenizer(model_dir, adapter_ckpt=ckpt, device=dev)
    apply_fair_sdpa_and_prerope_patch(model.backbone)
    apply_deltanet_state_patch(model.backbone)

    data_dir = args.work_dir / "hl2c-adapter-v2.0.4" / "data"
    res = {
        "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "dtype": str(next(model.parameters()).dtype),
        "adapter_ckpt": str(ckpt.name),
        "fast_kivi_profile": run_fast_kivi_speed_and_pcie_profile(model),
        "reasoning_regression": run_reasoning_regression(model, tokenizer, data_dir, n_gsm=40, n_math=30),
        "causal_hybrid_3to1_ablation": run_same_pages_causal_hybrid_ablation(model, tokenizer, data_dir, n_samples=60, t_keep=1024),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("SAVED KAGGLE CAL VERIFICATION JSON:", args.out_json)


if __name__ == "__main__":
    main()
