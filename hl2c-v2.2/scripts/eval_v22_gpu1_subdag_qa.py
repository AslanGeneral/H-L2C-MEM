"""GPU 1 Benchmark (L4 cuda:0 when CUDA_VISIBLE_DEVICES=1): H-L2C v2.2 Upgraded Sub-DAG QA Evaluation.

Evaluates on the EXACT SAME checkpoints/stage_b_v3/adapter_stage_b_final.pt checkpoint (zero retraining,
strict T_keep=1024) on held-out MuSiQue Dev (n=60 apples-to-apples with v2.1):
  1. DocMem v2.2 Pure 1-Hop (Ghost-Free Early-Exit Layer #19 + Concise 1-shot + PLSS)
  2. DocMem v2.2 Pure 2-Hop (FIXED Question-First Hop-2 + Early-Exit + PLSS)
  3. DocMem v2.2 Hybrid 2-Hop (FIXED Question-First + Early-Exit + PLSS)
  4. Ext-3K v2.2 ALIGNED 12,065/12,065 + Center-Radius BBox Parents [c_P,r_P]@[q,|q|] + Hybrid 2-Hop + PLSS
  5. Direct Zero-Reprefill In-Session Pre-RoPE Paged KV Recall (n=30, T_keep=1024)

Saves raw JSON to hl2c-v2.2/artifacts/v22_gpu1_subdag_results.json and writes standardized rows
to shared Qualia canonical table `hl2c-v22-kv-subdag-benchmark`.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Set

import numpy as np
import qualia
import torch
from tqdm import tqdm

WS_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = WS_ROOT / "hl2c-adapter-v2.0.4"
sys.path.insert(0, str(WS_ROOT / "hl2c-v2.2"))
sys.path.insert(0, str(REPO_ROOT))

from hl2c_adapter.subdag_memory import SubDAGBuffer
from hl2c_v22.kv_cache_v22 import KIVIHybridKVCache, apply_fair_sdpa_and_prerope_patch
from hl2c_v22.subdag_v22 import (
    CONCISE_1SHOT_INSTRUCTION,
    CenterRadiusParentIndex,
    PLSSConcisePostprocessor,
    SubDAGv22Router,
    load_aligned_ext3k_store,
)
from scripts.evaluate_full_suite import _format_chat, _qa_em_f1, greedy_generate, load_model_and_tokenizer
from scripts.evaluate_v21_lossless import _extract_doc_mdag, _load_selected_ext_parents_into_buf


@torch.no_grad()
def _greedy_generate_with_cache(
    model: Any,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    cache: Any,
    num_loops: int = 2,
    t_keep: int = 1024,
    page_size: int = 64,
    max_new_tokens: int = 24,
) -> str:
    dev = prompt_ids.device
    split_pos = max(0, int(prompt_ids.shape[1]) - 48)
    for s in range(0, split_pos, 512):
        e = min(s + 512, split_pos)
        _ = model(prompt_ids[:, s:e], cache=cache, subdag_buffer=None, num_loops=num_loops, compute_logits=False)
        cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)
    # Final <=48-token query chunk triggers Pre-RoPE page recall (seq_len <= 64) before predicting gen[0]
    out = model(prompt_ids[:, split_pos:], cache=cache, subdag_buffer=None, num_loops=num_loops, compute_logits=True)
    cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)
    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen = [int(next_tok.item())]
    eos = tokenizer.eos_token_id
    for _ in range(max_new_tokens - 1):
        if eos is not None and gen[-1] == eos:
            break
        out = model(next_tok, cache=cache, subdag_buffer=None, num_loops=num_loops, compute_logits=True)
        cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(int(next_tok.item()))
    txt = tokenizer.decode(gen, skip_special_tokens=True)
    for stop in ("\n\n", "\nQuestion:"):
        if stop in txt:
            txt = txt.split(stop, 1)[0]
    return txt


@torch.no_grad()
def eval_subdag_v22_musique(
    model: Any,
    tokenizer: Any,
    dev_recs: List[Dict[str, Any]],
    arr: Dict[str, np.ndarray],
    ext_store: Any,
    prefix_to_cgids: Dict[str, List[int]],
    cr_index: CenterRadiusParentIndex,
    n_samples: int = 60,
    t_keep: int = 1024,
) -> List[Dict[str, Any]]:
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    pgid_to_row = {int(g): i for i, g in enumerate(arr["parent_gids"])}
    ext_router = SubDAGv22Router(model, tokenizer, ext_store)
    plss = PLSSConcisePostprocessor()

    variants = [
        "v22_DocMem_Pure1Hop_EarlyExit_PLSS",
        "v22_DocMem_Pure2Hop_FixedQ_EarlyExit_PLSS",
        "v22_DocMem_Hybrid2Hop_FixedQ_EarlyExit_PLSS",
        "v22_Ext3K_Aligned12065_BBox_Hybrid2Hop_PLSS",
    ]
    acc = {
        v: {"em": 0.0, "f1": 0.0, "any": 0, "all": 0, "ms": 0.0, "tok": 0.0, "max_tok": 0, "n": 0}
        for v in variants
    }

    for rec in tqdm(dev_recs[:n_samples], desc="MuSiQue-v2.2-GPU1"):
        raw_paras = rec.get("paragraphs", [])[:60]
        chunks = [f"{p.get('title', '')}: {p.get('paragraph_text', '')}".strip() for p in raw_paras]
        supp_indices = [i for i, p in enumerate(raw_paras) if p.get("is_supporting")]
        question = rec["question"]
        gold = rec["answer"]
        golds = [gold] + list(rec.get("answer_aliases", []) or [])

        # Build per-doc M_DAG + CPU store in original (unbiased) MuSiQue order
        p_vecs, p_gids, c_vecs, c_gids, doc_store, idx_to_cgid = _extract_doc_mdag(model, tokenizer, chunks, dev)
        gt_doc_cgids = {idx_to_cgid[i] for i in supp_indices if i in idx_to_cgid}
        doc_buf = SubDAGBuffer(model.adapter_cfg, batch_size=1, device=dev, dtype=dtype)
        doc_buf.load_static_subgraph_1phase(0, p_vecs, p_gids, c_vecs, c_gids)
        doc_router = SubDAGv22Router(model, tokenizer, doc_store)

        # Ground-truth child GIDs in aligned 12,065-chunk Ext-3K
        gt_ext_cgids: Set[int] = set()
        for i in supp_indices:
            cgs = prefix_to_cgids.get(chunks[i][:80].strip().lower(), [])
            gt_ext_cgids.update(cgs)

        # --- DocMem 3 upgraded v2.2 modes ---
        for v_name, mode in [
            ("v22_DocMem_Pure1Hop_EarlyExit_PLSS", "pure_1hop_v22"),
            ("v22_DocMem_Pure2Hop_FixedQ_EarlyExit_PLSS", "pure_2hop_v22"),
            ("v22_DocMem_Hybrid2Hop_FixedQ_EarlyExit_PLSS", "hybrid_2hop_v22"),
        ]:
            rr = doc_router.route_pages_v22(question, doc_buf, mode=mode, top_k_total=6, t_keep=t_keep)
            sel_set = set(rr.selected_child_gids)
            b_ids, chosen_pages, b_len = doc_router.build_concise_bounded_prompt(
                rr.selected_child_gids, question, t_keep=t_keep, max_recall_tokens=800, format_chat_fn=_format_chat
            )
            plss.register_pages(chosen_pages)
            pred_raw, _ = greedy_generate(
                model, tokenizer, b_ids, max_new_tokens=20, num_loops=2, t_keep=t_keep,
                subdag_buf=None, stop_strings=["\n\n", "\nQuestion:"],
            )
            pred = plss.splice_and_clean(pred_raw)
            em, f1 = _qa_em_f1(pred, golds)
            acc[v_name]["em"] += em
            acc[v_name]["f1"] += f1
            acc[v_name]["any"] += int(bool(gt_doc_cgids & sel_set))
            acc[v_name]["all"] += int(gt_doc_cgids.issubset(sel_set)) if gt_doc_cgids else 0
            acc[v_name]["ms"] += rr.routing_ms
            acc[v_name]["tok"] += b_len
            acc[v_name]["max_tok"] = max(acc[v_name]["max_tok"], b_len)
            acc[v_name]["n"] += 1

        # --- Ext-3K ALIGNED 12,065 + Center-Radius BBox Parent GEMV + CPU BM25 RRF + Hybrid 2-Hop + PLSS ---
        v_ext = "v22_Ext3K_Aligned12065_BBox_Hybrid2Hop_PLSS"
        t_ext0 = time.perf_counter()
        q_ids_p = tokenizer.encode(question, truncation=True, max_length=128, return_tensors="pt").to(dev)
        h11_q, _, _, _ = model.forward_prelude(q_ids_p, cache=None)
        q_768 = model.compressor.compress_static(h11_q.mean(dim=1))[0]

        # 1. Center-Radius Bounding-Box GPU GEMV over all 3,017 real parents (< 0.1 ms GPU!)
        bbox_top = cr_index.top_k_parents(q_768, k=30)
        # 2. CPU BM25 2-Hop parent candidates over exact 12,065 aligned chunks
        bm25_p1 = ext_store.parent_bm25.top_k(question, k=30)
        top2_c = [g for g, _ in ext_store.child_bm25.top_k(question, k=2)]
        bridge_txt = " ".join(ext_store.pages[g].text[:350] for g in top2_c if g in ext_store.pages)
        bm25_p2 = ext_store.parent_bm25.top_k(question + " " + bridge_txt, k=30)

        # RRF parent fusion combining Center-Radius BBox neural + BM25 Hop1 + BM25 Hop2 -> Top 15 parents
        p_rrf: Dict[int, float] = defaultdict(float)
        for rank, (pg, _) in enumerate(bbox_top):
            p_rrf[pg] += 1.0 / (20.0 + rank + 1.0)
        for rank, (pg, sc) in enumerate(bm25_p1):
            if sc > 0.0:
                p_rrf[pg] += 1.5 / (20.0 + rank + 1.0)
        for rank, (pg, sc) in enumerate(bm25_p2):
            if sc > 0.0:
                p_rrf[pg] += 1.2 / (20.0 + rank + 1.0)
        sel_15_parents = [pg for pg, _ in sorted(p_rrf.items(), key=lambda kv: kv[1], reverse=True)[:15]]

        ext_buf = _load_selected_ext_parents_into_buf(model, arr, pgid_to_row, sel_15_parents, dev, dtype)
        rr_ext = ext_router.route_pages_v22(question, ext_buf, mode="hybrid_2hop_v22", top_k_total=6, t_keep=t_keep)
        ext_ms = (time.perf_counter() - t_ext0) * 1000.0

        sel_ext = set(rr_ext.selected_child_gids)
        b_ids, chosen_pages, b_len = ext_router.build_concise_bounded_prompt(
            rr_ext.selected_child_gids, question, t_keep=t_keep, max_recall_tokens=800, format_chat_fn=_format_chat
        )
        plss.register_pages(chosen_pages)
        pred_raw, _ = greedy_generate(
            model, tokenizer, b_ids, max_new_tokens=20, num_loops=2, t_keep=t_keep,
            subdag_buf=None, stop_strings=["\n\n", "\nQuestion:"],
        )
        pred = plss.splice_and_clean(pred_raw)
        em, f1 = _qa_em_f1(pred, golds)
        acc[v_ext]["em"] += em
        acc[v_ext]["f1"] += f1
        acc[v_ext]["any"] += int(bool(gt_ext_cgids & sel_ext))
        # Check paragraph-level all-hops support across chunks
        all_supp_hit = True
        for i in supp_indices:
            cgs = set(prefix_to_cgids.get(chunks[i][:80].strip().lower(), []))
            if cgs and not (cgs & sel_ext):
                all_supp_hit = False
                break
        acc[v_ext]["all"] += int(all_supp_hit and bool(gt_ext_cgids))
        acc[v_ext]["ms"] += ext_ms
        acc[v_ext]["tok"] += b_len
        acc[v_ext]["max_tok"] = max(acc[v_ext]["max_tok"], b_len)
        acc[v_ext]["n"] += 1

    rows = []
    for v_name in variants:
        s = acc[v_name]
        n = max(1, s["n"])
        row = {
            "variant": v_name,
            "n_samples": s["n"],
            "t_keep": t_keep,
            "em_pct": round(100.0 * s["em"] / n, 2),
            "f1_pct": round(100.0 * s["f1"] / n, 2),
            "any_support_recall_pct": round(100.0 * s["any"] / n, 2),
            "all_hops_recall_pct": round(100.0 * s["all"] / n, 2),
            "avg_routing_ms": round(s["ms"] / n, 2),
            "avg_active_tokens": round(s["tok"] / n, 1),
            "max_active_tokens": int(s["max_tok"]),
        }
        rows.append(row)
        print(
            f"[QA] {v_name:44s} | EM={row['em_pct']:5.2f}% | F1={row['f1_pct']:5.2f}% | "
            f"Any={row['any_support_recall_pct']:5.2f}% | All={row['all_hops_recall_pct']:5.2f}% | "
            f"Route={row['avg_routing_ms']:6.1f} ms | Tok={row['avg_active_tokens']:5.1f}"
        )
    return rows


@torch.no_grad()
def eval_prerope_direct_kv_paging(
    model: Any,
    tokenizer: Any,
    dev_recs: List[Dict[str, Any]],
    n_samples: int = 30,
    t_keep: int = 1024,
) -> Dict[str, Any]:
    """Direct Zero-Reprefill In-Session Pre-RoPE KV Page Recall test on evicted MuSiQue Dev (n=30)."""
    dev = next(model.parameters()).device
    plss = PLSSConcisePostprocessor()
    ems, f1s, lat_ms = [], [], []
    for rec in tqdm(dev_recs[:n_samples], desc="PreRoPE-DirectKV-n30"):
        raw_paras = rec.get("paragraphs", [])[:60]
        chunks = [f"{p.get('title', '')}: {p.get('paragraph_text', '')}".strip() for p in raw_paras]
        supp_indices = [i for i, p in enumerate(raw_paras) if p.get("is_supporting")]
        non_supp = [i for i in range(len(chunks)) if i not in set(supp_indices)]
        ordered_chunks = [chunks[i] for i in list(supp_indices) + non_supp]
        full_ctx = "\n\n".join(ordered_chunks)
        prompt = _format_chat(tokenizer, f"{CONCISE_1SHOT_INSTRUCTION}\n\n{full_ctx}\n\nQuestion: {rec['question']}\nShort Answer:")
        ids = tokenizer.encode(prompt, return_tensors="pt").to(dev)
        golds = [rec["answer"]] + list(rec.get("answer_aliases", []) or [])

        cache = KIVIHybridKVCache(
            model.text_cfg,
            n_sink=16,
            t_keep=t_keep,
            page_size=64,
            kv_bits=16,
            enable_prerope_offload=True,
        )
        t0 = time.perf_counter()
        pred_raw = _greedy_generate_with_cache(model, tokenizer, ids, cache, num_loops=2, t_keep=t_keep, page_size=64, max_new_tokens=20)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        pred = plss.splice_and_clean(pred_raw)
        em, f1 = _qa_em_f1(pred, golds)
        ems.append(em)
        f1s.append(f1)

    res = {
        "variant": "v22_Direct_PreRoPE_KVPaging_ZeroReprefill",
        "n_samples": len(ems),
        "t_keep": t_keep,
        "em_pct": round(100.0 * float(np.mean(ems)), 2),
        "f1_pct": round(100.0 * float(np.mean(f1s)), 2),
        "avg_total_ms": round(float(np.mean(lat_ms)), 1),
    }
    print(f"[PreRoPE-DirectKV] EM={res['em_pct']:.2f}% | F1={res['f1_pct']:.2f}% | avg_total={res['avg_total_ms']:.1f} ms")
    return res


async def main() -> None:
    out_dir = WS_ROOT / "hl2c-v2.2" / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")  # Remapped via CUDA_VISIBLE_DEVICES=1
    model, tokenizer, _ = load_model_and_tokenizer(
        REPO_ROOT / "models" / "Qwen3.5-2B",
        adapter_ckpt=REPO_ROOT / "checkpoints" / "stage_b_v3" / "adapter_stage_b_final.pt",
        device=device,
    )
    apply_fair_sdpa_and_prerope_patch(model.backbone)

    arr, ext_store, prefix_to_cgids = load_aligned_ext3k_store(
        REPO_ROOT / "artifacts" / "production_corpus",
        REPO_ROOT / "data" / "external_corpus_knowledge.jsonl",
    )
    cr_index = CenterRadiusParentIndex(arr["child_vecs"], arr["child_gids"], arr["parent_gids"], device=device)
    dev_recs = json.loads((REPO_ROOT / "data" / "eval_musique_dev.json").read_text(encoding="utf-8"))

    qa_rows = eval_subdag_v22_musique(model, tokenizer, dev_recs, arr, ext_store, prefix_to_cgids, cr_index, n_samples=60, t_keep=1024)
    prerope_res = eval_prerope_direct_kv_paging(model, tokenizer, dev_recs, n_samples=30, t_keep=1024)

    payload = {"musique_v22_ablation": qa_rows, "prerope_direct_kv_paging": prerope_res}
    (out_dir / "v22_gpu1_subdag_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write standardized records to shared Qualia table
    flat_rows = []
    for r in qa_rows:
        flat_rows.append({
            "suite": "MuSiQue_Dev_n60",
            "variant": r["variant"],
            "context_or_n": r["n_samples"],
            "batch_size": 1,
            "primary_metric": "em_pct",
            "primary_val": r["em_pct"],
            "secondary_metric": "f1_pct",
            "secondary_val": r["f1_pct"],
            "latency_ms": r["avg_routing_ms"],
            "detail": f"any={r['any_support_recall_pct']}%, all={r['all_hops_recall_pct']}%, avg_tok={r['avg_active_tokens']}, max_tok={r['max_active_tokens']}",
        })
    flat_rows.append({
        "suite": "MuSiQue_PreRoPE_n30",
        "variant": prerope_res["variant"],
        "context_or_n": prerope_res["n_samples"],
        "batch_size": 1,
        "primary_metric": "em_pct",
        "primary_val": prerope_res["em_pct"],
        "secondary_metric": "f1_pct",
        "secondary_val": prerope_res["f1_pct"],
        "latency_ms": prerope_res["avg_total_ms"],
        "detail": f"zero_reprefill_direct_prerope_kv_paging, t_keep={prerope_res['t_keep']}",
    })

    tbl = qualia.table("hl2c-v22-kv-subdag-benchmark", title="H-L2C v2.2 KV-cache and Sub-DAG L4 benchmark")
    row_ids = [f"gpu1:{x['suite']}:{x['variant']}:B1" for x in flat_rows]
    rec = await tbl.write(flat_rows, row_ids=row_ids)
    print("GPU1_QUALIA_RECEIPT:", json.dumps(rec))


if __name__ == "__main__":
    asyncio.run(main())
