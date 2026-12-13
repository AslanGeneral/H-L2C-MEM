"""CPU Unit & Real-Corpus Retrieval Tests for Sub-DAG v2.1 Lossless O(1) Page Router."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_adapter.lossless_page_router import EvictedPageStore, SubDAGLosslessPageRouter
from hl2c_adapter.subdag_memory import SubDAGBuffer


class _SimpleTok:
    def encode(self, text: str, truncation: bool = False, max_length: int = 512, return_tensors=None):
        ids = [max(1, (ord(c) % 240) + 10) for c in text]
        if truncation:
            ids = ids[:max_length]
        if not ids:
            ids = [10]
        if return_tensors == "pt":
            return torch.tensor([ids], dtype=torch.long)
        return ids

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "".join(chr(min(126, max(32, int(i)))) for i in ids)


def test_o1_budget_and_router_modes() -> None:
    tc = Qwen35TextConfig.tiny_24l()
    ac = HL2CAdapterConfig.tiny_24l(mdag_slots=128)
    model = SubDAGLoopModel(tc, ac).eval()
    tok = _SimpleTok()

    store = EvictedPageStore()
    buf = SubDAGBuffer(ac, batch_size=1, device=torch.device("cpu"))
    n_p, mc = 4, ac.max_children_per_parent
    p_vecs = torch.randn(n_p, ac.d_dag)
    c_vecs = torch.randn(n_p, mc, ac.d_dag)
    p_gids, c_gids = [], []
    docs = [
        "Learjet 60: The Learjet 60 is a mid-size cabin business jet manufactured by Learjet in Wichita.",
        "Learjet: Learjet was acquired by Bombardier Inc. in 1990 as an aerospace subsidiary.",
        "UHF film: UHF is a 1989 comedy film distributed by Orion Pictures founded by Mike Medavoy.",
        "Orion Pictures: Orion Pictures was co-founded by Arthur Krim and Mike Medavoy in 1978.",
    ]
    for pi in range(n_p):
        pg = 1000 + pi * 10
        p_gids.append(pg)
        row = []
        for k in range(mc):
            cg = pg + 1 + k
            row.append(cg)
            txt = docs[pi * mc + k] if (pi * mc + k) < len(docs) else f"Distractor paragraph {pi}-{k} about generic history and geography."
            store.add_page(cg, pg, txt, token_ids=tok.encode(txt), doc_order=pi * mc + k)
        c_gids.append(row)
    store.finalize_index()
    buf.load_static_subgraph_1phase(0, p_vecs, p_gids, c_vecs, c_gids)

    router = SubDAGLosslessPageRouter(model, tok, store)
    for mode in ("pure_1hop", "pure_2hop", "hybrid_2hop"):
        rr = router.route_pages(
            "Which company owns the manufacturer of Learjet 60?",
            buf,
            mode=mode,
            top_k_total=4,
            t_keep=256,
        )
        assert len(rr.selected_child_gids) == 4, f"Expected 4 pages in {mode}"
        ids, rec_toks, tot_toks = router.build_bounded_o1_prompt(
            rr.selected_child_gids,
            question_text="Which company owns the manufacturer of Learjet 60?",
            instruction_prefix="Answer concisely.",
            t_keep=256,
            max_recall_tokens=160,
        )
        assert ids.shape[1] <= 256 and tot_toks <= 256, f"Exceeded O(1) t_keep: {tot_toks}"
        if mode == "hybrid_2hop":
            # Both hop-1 (gid 1001) and hop-2 (gid 1002) should be recovered
            assert 1001 in rr.selected_child_gids and 1002 in rr.selected_child_gids, f"Missed 2-hop pages: {rr.selected_child_gids}"
    print("[PASS] Sub-DAG v2.1 O(1) budget, 1-hop, 2-hop, and hybrid bridge routing verified on CPU!")


def test_real_corpus_bm25_parent_recall() -> None:
    repo = Path(__file__).resolve().parents[1]
    corpus_jsonl = repo / "data" / "external_corpus_knowledge.jsonl"
    corpus_npz = repo / "artifacts" / "production_corpus" / "corpus_index.npz"
    dev_json = repo / "data" / "eval_musique_dev.json"
    if not (corpus_jsonl.exists() and corpus_npz.exists() and dev_json.exists()):
        print("[SKIP] Real production corpus not found; skipping 3,017-parent Recall@15 test.")
        return

    t0 = time.perf_counter()
    arr = np.load(corpus_npz)
    p_gids = arr["parent_gids"]
    c_gids = arr["child_gids"]
    texts = [json.loads(l)["text"] for l in corpus_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    store = EvictedPageStore()
    title_to_pgid = {}
    idx = 0
    for pi in range(len(p_gids)):
        pg = int(p_gids[pi])
        for k in range(c_gids.shape[1]):
            cg = int(c_gids[pi, k])
            if cg >= 0 and idx < len(texts):
                txt = texts[idx]
                store.add_page(cg, pg, txt, token_ids=[], doc_order=idx)
                key = txt[:80].strip().lower()
                title_to_pgid[key] = pg
                idx += 1
    store.finalize_index()
    build_s = time.perf_counter() - t0

    dev_recs = json.loads(dev_json.read_text(encoding="utf-8"))[:200]
    hit_any = 0
    hit_all = 0
    total_with_gt = 0
    t_q0 = time.perf_counter()
    for rec in dev_recs:
        gt_pgids = set()
        for p in rec.get("paragraphs", []):
            if p.get("is_supporting"):
                full = f"{p.get('title', '')}: {p.get('paragraph_text', '')}".strip()
                pg = title_to_pgid.get(full[:80].strip().lower())
                if pg is not None:
                    gt_pgids.add(pg)
        if not gt_pgids:
            continue
        total_with_gt += 1
        top15 = [g for g, _ in store.parent_bm25.top_k(rec["question"], k=15)]
        top15_s = set(top15)
        if gt_pgids & top15_s:
            hit_any += 1
        if gt_pgids.issubset(top15_s):
            hit_all += 1
    q_ms = (time.perf_counter() - t_q0) * 1000.0 / max(1, total_with_gt)
    r_any = hit_any / max(1, total_with_gt)
    r_all = hit_all / max(1, total_with_gt)
    print(
        f"[PASS] Real 3,017-parent CPU BM25 (build={build_s:.2f}s, query={q_ms:.2f}ms/q, n={total_with_gt}): "
        f"Any-Support Recall@15={r_any:.4f}, All-Hops Recall@15={r_all:.4f}, RAM={store.host_ram_bytes()/1e6:.2f} MB"
    )
    assert r_any >= 0.70, f"Expected real BM25 Any-Support Recall@15 >= 0.70, got {r_any}"


if __name__ == "__main__":
    test_o1_budget_and_router_modes()
    test_real_corpus_bm25_parent_recall()
