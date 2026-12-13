"""Production External Memory Corpus Indexer (Alt B Pre-Compressed 768-Dim + SpecTemp-SimHash256).

Turns a domain corpus (JSONL documents / Wikidata triples / synthetic test corpus) into a
ready-to-serve 2-tier (15-parent + 60-child) pre-compressed 768-dim FP16 artifact (`corpus_index.npz`
+ `lsh_weights.pt`) loadable directly into our compiled C++17 AVX2 LSH engine (BUG-02 fix: zero GPU
projection FLOPs at serving time).

Example (local smoke test):
  python scripts/build_external_corpus_index.py --mode synthetic --n-chunks 64 --out-dir artifacts/corpus_smoke
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_adapter.runtime.lsh_bridge import AVX2SubDAGIndex
from hl2c_adapter.subdag_memory import build_two_tier_tree_zero_flops


def _chunk_text_list(texts: List[str], approx_chars: int = 1600) -> List[str]:
    chunks: List[str] = []
    for txt in texts:
        for i in range(0, len(txt), approx_chars):
            piece = txt[i : i + approx_chars].strip()
            if piece:
                chunks.append(piece)
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Pre-Compressed 768-Dim Sub-DAG External Memory Index")
    parser.add_argument("--mode", choices=["synthetic", "jsonl"], default="synthetic")
    parser.add_argument("--input-jsonl", type=str, default=None, help="JSONL file with 'text' field")
    parser.add_argument("--model-dir", type=str, default=None, help="Qwen/Qwen3.5-2B dir (required for --mode jsonl)")
    parser.add_argument("--adapter-ckpt", type=str, default=None, help="Trained Stage B adapter checkpoint (for W_comp_static)")
    parser.add_argument("--musique-train-json", type=str, default=None, help="Optional MuSiQue train JSON for InfoNCE*R_orth LSH fitting if asymmetric Recall@15 < 0.85")
    parser.add_argument("--musique-dev-json", type=str, default=None, help="Optional MuSiQue dev JSON for real query-to-parent Fail-Fast Recall@15 check")
    parser.add_argument("--n-chunks", type=int, default=64, help="Synthetic chunk count (must be multiple of 4)")
    parser.add_argument("--out-dir", type=str, default="artifacts/corpus_index")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode == "synthetic":
        tc = Qwen35TextConfig.tiny_24l()
        ac = HL2CAdapterConfig.tiny_24l(mdag_slots=128)
        model = SubDAGLoopModel(tc, ac).to(device).eval()
        if args.adapter_ckpt:
            ckpt = torch.load(args.adapter_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["adapter_state_dict"], strict=False)
        n_chunks = max(4, (args.n_chunks // 4) * 4)
        chunk_h11_raw = torch.randn((n_chunks, tc.hidden_size), device=device)
        chunk_meta = [{"chunk_id": i, "preview": f"synthetic_chunk_{i}"} for i in range(n_chunks)]
    else:
        if not args.input_jsonl or not args.model_dir:
            raise ValueError("--input-jsonl and --model-dir are required in --mode jsonl")
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        model_dir = Path(args.model_dir)
        tc = Qwen35TextConfig.from_hf_json(model_dir / "config.json")
        ac = HL2CAdapterConfig(mdag_slots=128)
        model = SubDAGLoopModel(tc, ac)
        state = {}
        for sf in sorted(model_dir.glob("*.safetensors")):
            state.update(load_file(str(sf)))
        model.backbone.load_from_hf_state_dict(state, strict=True)
        if args.adapter_ckpt:
            ckpt = torch.load(args.adapter_ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["adapter_state_dict"], strict=False)
        dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        model = model.to(device=device, dtype=dtype).eval()
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

        raw_texts = [json.loads(line)["text"] for line in Path(args.input_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
        chunks = _chunk_text_list(raw_texts)
        h11_list = []
        chunk_meta = [{"chunk_id": i, "preview": text[:160]} for i, text in enumerate(chunks)]
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
        tok_all = [tokenizer.encode(text, truncation=True, max_length=ac.w_chunk, add_special_tokens=False) or [max(1, pad_id)] for text in chunks]
        batch_sz = 32
        try:
            from tqdm import tqdm as _tqdm
            batch_iter = _tqdm(range(0, len(tok_all), batch_sz), desc="Extract-h11(batched)")
        except ImportError:
            batch_iter = range(0, len(tok_all), batch_sz)
        with torch.no_grad():
            for s_i in batch_iter:
                grp = tok_all[s_i : s_i + batch_sz]
                lens = [len(g) for g in grp]
                raw_max = max(lens)
                bucket = 128 if raw_max <= 128 else (256 if raw_max <= 256 else ac.w_chunk)
                padded = [g + [pad_id] * (bucket - len(g)) for g in grp]
                ids_t = torch.tensor(padded, dtype=torch.long, device=device)
                # Strictly causal Prelude [0..11]: right-padding has zero effect on positions 0..orig_l-1!
                h11_b, _, _, _ = model.forward_prelude(ids_t, cache=None)
                for r_i, orig_l in enumerate(lens):
                    h11_list.append(h11_b[r_i, :orig_l, :].mean(dim=0).float().cpu())
        chunk_h11_raw = torch.stack(h11_list, dim=0).to(device)

    # 1. Fit offline SpecTemp-SimHash256 on Layer #11 corpus embeddings
    gamma = model.lsh.fit_spectemp(chunk_h11_raw, seed=args.seed)

    # Optional Fail-Fast Real-Query Recall@15 evaluation & InfoNCE * R_orth fallback on MuSiQue
    lsh_diag = {"method": "spectemp_simhash256", "spectemp_gamma": round(gamma, 4)}
    if args.mode == "jsonl" and args.musique_dev_json:
        import re as _re
        def _norm_txt(s: str) -> str:
            return _re.sub(r"\s+", " ", s.strip().lower())
        para_to_parent = {}
        for ci, meta in enumerate(chunk_meta):
            # Map first 80 normalized chars -> parent index
            para_to_parent[_norm_txt(meta["preview"][:80])] = ci // ac.max_children_per_parent

        dev_recs = json.loads(Path(args.musique_dev_json).read_text(encoding="utf-8"))[:200]
        q_vecs, q_gt_parents = [], []
        with torch.no_grad():
            for rec in dev_recs:
                supp_pids = set()
                for p in rec.get("paragraphs", []):
                    if p.get("is_supporting"):
                        title = str(p.get("title", "")).strip()
                        txt = str(p.get("paragraph_text", "")).strip()
                        full_t = f"{title}: {txt}" if title else txt
                        pid = para_to_parent.get(_norm_txt(full_t[:80]))
                        if pid is not None:
                            supp_pids.add(pid)
                if not supp_pids:
                    continue
                q_ids = tokenizer.encode(f"Question: {rec['question']}", truncation=True, max_length=128, return_tensors="pt").to(device)
                qh11, _, _, _ = model.forward_prelude(q_ids, cache=None)
                q_vecs.append(qh11.mean(dim=1).squeeze(0).float().cpu())
                q_gt_parents.append(supp_pids)

        if q_vecs:
            q_tensor = torch.stack(q_vecs, dim=0)
            p_raw_h11 = torch.stack([
                chunk_h11_raw[s : min(s + ac.max_children_per_parent, chunk_h11_raw.shape[0])].mean(dim=0)
                for s in range(0, chunk_h11_raw.shape[0], ac.max_children_per_parent)
            ], dim=0).float().cpu()

            def _eval_lsh_recall15() -> tuple:
                p_bits_cur = model.lsh.hash_bits_packed(p_raw_h11)
                q_bits_cur = model.lsh.hash_bits_packed(q_tensor)
                tmp_idx = AVX2SubDAGIndex(d_dag=ac.d_dag, max_children=ac.max_children_per_parent)
                n_pt = p_bits_cur.shape[0]
                tmp_idx.build(
                    p_bits_cur,
                    np.zeros((n_pt, ac.d_dag), dtype=np.float16),
                    np.arange(n_pt, dtype=np.int64),
                    np.zeros((n_pt, ac.max_children_per_parent, ac.d_dag), dtype=np.float16),
                    np.full((n_pt, ac.max_children_per_parent), -1, dtype=np.int64),
                )
                top15_ex, _, _ = tmp_idx.query(q_bits_cur, k=min(15, n_pt), use_multi_index=False)
                top15_mi, _, _ = tmp_idx.query(q_bits_cur, k=min(15, n_pt), use_multi_index=True)
                tmp_idx.close()
                r_ex = float(np.mean([any(p in q_gt_parents[i] for p in top15_ex[i]) for i in range(len(q_gt_parents))]))
                r_mi = float(np.mean([any(p in q_gt_parents[i] for p in top15_mi[i]) for i in range(len(q_gt_parents))]))
                return r_ex, r_mi

            r_ex_st, r_mi_st = _eval_lsh_recall15()
            lsh_diag["spectemp_real_dev_recall15_exact"] = round(r_ex_st, 4)
            lsh_diag["spectemp_real_dev_recall15_multi"] = round(r_mi_st, 4)
            lsh_diag["n_eval_queries"] = len(q_gt_parents)
            print(f"[Fail-Fast LSH] SpecTemp-SimHash256 real MuSiQue dev Recall@15: exact={r_ex_st:.4f}, multi={r_mi_st:.4f} (n={len(q_gt_parents)})")

            if r_ex_st < 0.85 and args.musique_train_json:
                print("[Fail-Fast Triggered] Real query-doc asymmetry Recall@15 < 0.85 -> fitting InfoNCE * R_orth on MuSiQue train pairs...")
                train_recs = json.loads(Path(args.musique_train_json).read_text(encoding="utf-8"))[:600]
                tr_q_list, tr_p_list = [], []
                with torch.no_grad():
                    for rec in train_recs:
                        supp = [p for p in rec.get("paragraphs", []) if p.get("is_supporting")]
                        if not supp:
                            continue
                        p0 = supp[0]
                        title = str(p0.get("title", "")).strip()
                        p_txt = f"{title}: {p0.get('paragraph_text', '')}".strip()
                        q_ids = tokenizer.encode(f"Question: {rec['question']}", truncation=True, max_length=128, return_tensors="pt").to(device)
                        p_ids = tokenizer.encode(p_txt, truncation=True, max_length=ac.w_chunk, return_tensors="pt").to(device)
                        qh, _, _, _ = model.forward_prelude(q_ids, cache=None)
                        ph, _, _, _ = model.forward_prelude(p_ids, cache=None)
                        tr_q_list.append(qh.mean(dim=1).squeeze(0).float())
                        tr_p_list.append(ph.mean(dim=1).squeeze(0).float())
                if len(tr_q_list) >= 32:
                    tr_q = torch.stack(tr_q_list, dim=0)
                    tr_p = torch.stack(tr_p_list, dim=0)
                    saved_w = model.lsh.weight.detach().clone()
                    nce_loss = model.lsh.fit_infonce_with_orth_rotation(tr_q, tr_p, steps=250, lr=3e-3, temperature=0.07, seed=args.seed)
                    r_ex_nce, r_mi_nce = _eval_lsh_recall15()
                    p_bits_check = model.lsh.hash_bits_packed(p_raw_h11)
                    bit_bal = float(np.unpackbits(p_bits_check.view(np.uint8), axis=-1).mean())
                    lsh_diag["infonce_rorth_loss"] = round(nce_loss, 4)
                    lsh_diag["infonce_rorth_dev_recall15_exact"] = round(r_ex_nce, 4)
                    lsh_diag["infonce_rorth_dev_recall15_multi"] = round(r_mi_nce, 4)
                    lsh_diag["infonce_rorth_bit_balance"] = round(bit_bal, 4)
                    print(f"[Fail-Fast Fallback] InfoNCE*R_orth Recall@15: exact={r_ex_nce:.4f}, multi={r_mi_nce:.4f}, bit_bal={bit_bal:.4f}")
                    if r_ex_nce >= r_ex_st:
                        lsh_diag["method"] = "infonce_rorth_fallback"
                    else:
                        model.lsh.weight.copy_(saved_w)
                        lsh_diag["method"] = "spectemp_simhash256_kept"

    # 2. Pre-compress ALL chunks ONCE to 768-dim (or d_dag) using frozen RMSNorm_static + W_comp_static (BUG-02 fix!)
    with torch.no_grad():
        chunk_vecs_comp = model.compressor.compress_static(chunk_h11_raw).float().cpu()
        parents, children = build_two_tier_tree_zero_flops(
            chunk_vecs_768=chunk_vecs_comp,
            chunk_h11_raw=chunk_h11_raw.float().cpu(),
            lsh=model.lsh,
            max_children_per_parent=ac.max_children_per_parent,
        )

    n_p = len(parents)
    d_dag = ac.d_dag
    mc = ac.max_children_per_parent
    child_by_gid = {c.global_id: c for c in children}

    parent_bits = np.stack([p.lsh_bits for p in parents], axis=0).astype(np.uint64)
    parent_vecs = np.stack([p.vec_768.numpy() for p in parents], axis=0).astype(np.float16)
    parent_gids = np.array([p.global_id for p in parents], dtype=np.int64)

    child_vecs = np.zeros((n_p, mc, d_dag), dtype=np.float16)
    child_gids = np.full((n_p, mc), -1, dtype=np.int64)
    for i, p in enumerate(parents):
        for k, cg in enumerate(p.child_gids[:mc]):
            child_gids[i, k] = cg
            child_vecs[i, k] = child_by_gid[cg].vec_768.numpy().astype(np.float16)

    # 3. Verify directly inside our compiled C++17 AVX2 engine before writing artifacts
    avx = AVX2SubDAGIndex(d_dag=d_dag, max_children=mc)
    avx.build(parent_bits, parent_vecs, parent_gids, child_vecs, child_gids)
    _, _, _, _, dists, lat_us = avx.query_and_gather_1phase(parent_bits[:1], k=min(15, n_p), use_multi_index=True)
    assert int(dists[0, 0]) == 0, f"Self-retrieval Hamming distance should be 0, got {dists[0, 0]}"
    avx.close()

    np.savez_compressed(
        out_dir / "corpus_index.npz",
        parent_bits=parent_bits,
        parent_vecs=parent_vecs,
        parent_gids=parent_gids,
        child_vecs=child_vecs,
        child_gids=child_gids,
    )
    torch.save({"weight": model.lsh.weight.detach().cpu().half(), "spectemp_gamma": gamma}, out_dir / "lsh_weights_fp16.pt")
    (out_dir / "chunk_metadata.json").write_text(json.dumps(chunk_meta, indent=2), encoding="utf-8")

    report = {
        "n_chunks": len(chunk_meta),
        "n_parents": n_p,
        "n_children": len(children),
        "d_dag": d_dag,
        "spectemp_gamma": round(gamma, 4),
        "lsh_diagnostics": lsh_diag,
        "avx2_self_query_us": round(lat_us, 1),
        "corpus_npz_kb": round((out_dir / "corpus_index.npz").stat().st_size / 1024.0, 2),
        "out_dir": str(out_dir),
    }
    (out_dir / "index_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
