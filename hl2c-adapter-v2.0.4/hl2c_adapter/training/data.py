"""Data utilities: MuSiQue dev/test leakage filter (Open Item #2) and Stage A/B batch builders."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Set, Tuple

import torch


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def load_musique_excluded_seeds(dev_test_singlehop_path: str | Path) -> Tuple[Set[str], Set[str]]:
    """Load question IDs and normalized question strings from data/dev_test_singlehop_questions_v1.0.json."""
    path = Path(dev_test_singlehop_path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    excluded_ids: Set[str] = set()
    excluded_questions: Set[str] = set()
    items = data if isinstance(data, list) else data.get("data", data.get("questions", []))
    for item in items:
        if "id" in item and item["id"] is not None:
            excluded_ids.add(str(item["id"]))
        for qkey in ("question", "sub_question", "text"):
            if qkey in item and isinstance(item[qkey], str):
                excluded_questions.add(_normalize_text(item[qkey]))
    return excluded_ids, excluded_questions


def filter_musique_leakage(
    train_records: Iterable[Dict[str, Any]],
    excluded_ids: Set[str],
    excluded_questions: Set[str],
) -> Tuple[List[Dict[str, Any]], int]:
    """Open Item #2 leakage guard: drop any Stage B training example matching dev/test single-hop seeds."""
    kept: List[Dict[str, Any]] = []
    dropped = 0
    for rec in train_records:
        rec_id = str(rec.get("id", ""))
        sub_ids = [str(d.get("id", "")) for d in rec.get("question_decomposition", [])]
        rec_qs = [_normalize_text(str(rec.get("question", "")))]
        rec_qs.extend(
            _normalize_text(str(d.get("question", "")))
            for d in rec.get("question_decomposition", [])
            if isinstance(d, dict) and d.get("question")
        )
        leaked = (
            rec_id in excluded_ids
            or any(sid in excluded_ids for sid in sub_ids)
            or any(q in excluded_questions for q in rec_qs if q)
        )
        if leaked:
            dropped += 1
        else:
            kept.append(rec)
    return kept, dropped


@dataclass
class StageAMixSpec:
    """Anti-overfitting Stage A mixture: 70-80% reasoning + 20-30% general language (FineWeb-Edu / QA)."""

    reasoning_ratio: float = 0.75
    general_ratio: float = 0.25

    def validate(self) -> None:
        if not (0.20 <= self.general_ratio <= 0.30):
            raise ValueError(f"Stage A general_ratio must lie in [0.20, 0.30], got {self.general_ratio}")
        if abs((self.reasoning_ratio + self.general_ratio) - 1.0) > 1e-6:
            raise ValueError("reasoning_ratio + general_ratio must sum to 1.0")


def make_synthetic_stage_b_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    hidden_size: int,
    num_parents: int = 15,
    children_per_parent: int = 4,
    device: Optional[torch.device] = None,
    seed: int = 0,
) -> Dict[str, Any]:
    """Build a self-contained Stage B batch with 15 parents, 60 children, and ground-truth L_ptr labels."""
    gen = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), generator=gen)
    target_ids = torch.roll(input_ids, shifts=-1, dims=1)
    target_ids[:, -1] = -100

    raw_parent_h11 = torch.randn((batch_size, num_parents, hidden_size), generator=gen)
    raw_child_h11 = torch.randn((batch_size, num_parents, children_per_parent, hidden_size), generator=gen)
    parent_gids = [list(range(1000 + b * 100, 1000 + b * 100 + num_parents)) for b in range(batch_size)]
    child_gids = [
        [[p * 10 + c for c in range(children_per_parent)] for p in parent_gids[b]]
        for b in range(batch_size)
    ]

    # Ground-truth parent slot in [1..15] and matching deterministic child slot in [16..75]
    gt_parent_idx = torch.randint(0, num_parents, (batch_size, seq_len), generator=gen)
    gt_child_off = torch.randint(0, children_per_parent, (batch_size, seq_len), generator=gen)
    gt_parent_slot = 1 + gt_parent_idx
    gt_child_slot = 16 + gt_parent_idx * children_per_parent + gt_child_off

    if device is not None:
        input_ids = input_ids.to(device)
        target_ids = target_ids.to(device)
        raw_parent_h11 = raw_parent_h11.to(device)
        raw_child_h11 = raw_child_h11.to(device)
        gt_parent_slot = gt_parent_slot.to(device)
        gt_child_slot = gt_child_slot.to(device)

    return {
        "input_ids": input_ids,
        "target_ids": target_ids,
        "raw_parent_h11": raw_parent_h11,
        "raw_child_h11": raw_child_h11,
        "parent_gids": parent_gids,
        "child_gids": child_gids,
        "gt_parent_slot": gt_parent_slot,
        "gt_child_slot": gt_child_slot,
    }


def load_stage_b_records(path: str | Path) -> List[Dict[str, Any]]:
    """Load real Stage B records from MuSiQue JSON list or long-doc JSONL."""
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {p}")
        return data
    return [json.loads(line) for line in text.splitlines() if line.strip()]


@torch.no_grad()
def build_real_stage_b_batch(
    records: List[Dict[str, Any]],
    model: Any,
    encode_fn: Any,
    seq_len: int,
    num_parents: int = 15,
    children_per_parent: int = 4,
    device: Optional[torch.device] = None,
    pad_token_id: int = 0,
    supervise_context_after: Optional[int] = None,
    tokenizer: Any = None,
) -> Dict[str, Any]:
    """Build a REAL Stage B batch from MuSiQue JSON or long-doc JSONL records.

    v2.0.4+ Bug-Fixed Pipeline:
    - Places context paragraphs BEFORE Question+Answer in `input_ids` (supporting paragraphs first
      followed by distractors), so (1) the R=1 Full-KV Teacher genuinely sees all supporting evidence
      for grounded Top-64 Self-KD, and (2) physical KV eviction beyond T_keep_train genuinely evicts
      supporting paragraphs before the answer chunk, forcing recovery via M_DAG!
    - Extracts REAL Stage 0 Prelude Layer #11 mean-pooled child embeddings (cached on record when
      reused across epochs) and builds 0-LLM-FLOP parent super-nodes.
    - Builds multi-hop pointer supervision targets (`gt_parent_dist`, `gt_child_dist`) covering ALL
      supporting paragraphs (not only the first hop), alongside backward-compatible primary slots.
    """
    bsz = len(records)
    dev = device or next(model.parameters()).device
    d = model.text_cfg.hidden_size
    m_slots = model.adapter_cfg.mdag_slots
    max_children = num_parents * children_per_parent

    inp_list, tgt_list = [], []
    p_h11_all = torch.zeros((bsz, num_parents, d), device=dev, dtype=torch.float32)
    c_h11_all = torch.zeros((bsz, num_parents, children_per_parent, d), device=dev, dtype=torch.float32)
    parent_gids_all: List[List[int]] = []
    child_gids_all: List[List[List[int]]] = []
    gt_p_slot = torch.full((bsz, seq_len), -100, device=dev, dtype=torch.long)
    gt_c_slot = torch.full((bsz, seq_len), -100, device=dev, dtype=torch.long)
    gt_p_dist = torch.zeros((bsz, seq_len, m_slots), device=dev, dtype=torch.float32)
    gt_c_dist = torch.zeros((bsz, seq_len, m_slots), device=dev, dtype=torch.float32)

    for b, rec in enumerate(records):
        # Support both MuSiQue schema (`paragraphs` with `is_supporting`) and generic long-doc schema
        if "paragraphs" in rec:
            raw_paras = rec["paragraphs"][:max_children]
            chunks = [
                (f"{str(p.get('title', '')).strip()}: {str(p.get('paragraph_text', p.get('text', ''))).strip()}"
                 if str(p.get("title", "")).strip() else str(p.get("paragraph_text", p.get("text", ""))).strip())
                for p in raw_paras
            ]
            supp_indices = [i for i, p in enumerate(raw_paras) if p.get("is_supporting")]
            prompt = f"\nQuestion: {rec.get('question', '')}\nAnswer:"
            answer = f" {rec.get('answer', '')}"
        else:
            chunks = [str(c) for c in rec.get("context_chunks", [])[:max_children]]
            supp_indices = [int(i) for i in rec.get("supporting_chunk_indices", []) if int(i) < len(chunks)]
            prompt = str(rec.get("prompt", ""))
            answer = str(rec.get("response", ""))

        if not chunks:
            chunks = [prompt]
        if not supp_indices:
            supp_indices = [0]

        # Extract REAL frozen Stage 0 Prelude Layer #11 mean-pooled vectors (reuse per-record cache if present)
        cached_h11 = rec.get("_cached_child_h11")
        if cached_h11 is not None and len(cached_h11) == len(chunks):
            child_vecs = [v.to(dev, dtype=torch.float32) for v in cached_h11]
        else:
            child_vecs = []
            # Optimization: Prelude [0..11] is strictly causal, so right-padding chunks in a batch
            # has ZERO effect on h11[i, :L_i]. Snap padded length to fixed buckets (128/256/512)
            # to prevent Triton fla JIT recompilation on variable paragraph lengths!
            tok_chunks = [encode_fn(ch_text)[: model.adapter_cfg.w_chunk] or [max(1, pad_token_id)] for ch_text in chunks]
            w_cap = model.adapter_cfg.w_chunk
            for s_i in range(0, len(tok_chunks), 20):
                group = tok_chunks[s_i : s_i + 20]
                lens = [len(g) for g in group]
                raw_max = max(lens)
                if w_cap >= 128:
                    bucket = 128 if raw_max <= 128 else (256 if raw_max <= 256 else w_cap)
                else:
                    bucket = raw_max
                padded = [g + [pad_token_id] * (bucket - len(g)) for g in group]
                ch_t = torch.tensor(padded, dtype=torch.long, device=dev)
                h11_g, _, _, _ = model.forward_prelude(ch_t, cache=None)
                for row_i, orig_l in enumerate(lens):
                    child_vecs.append(h11_g[row_i, :orig_l, :].mean(dim=0).float())
            rec["_cached_child_h11"] = [v.detach().cpu().to(torch.float16) for v in child_vecs]

        base_gid = 10000 + b * 1000
        p_gids_b: List[int] = []
        c_gids_b: List[List[int]] = []
        for p_i in range(num_parents):
            pg = base_gid + p_i * 10
            p_gids_b.append(pg)
            cg_row: List[int] = []
            valid_child_vecs: List[torch.Tensor] = []
            for c_k in range(children_per_parent):
                flat_i = p_i * children_per_parent + c_k
                if flat_i < len(child_vecs):
                    c_h11_all[b, p_i, c_k] = child_vecs[flat_i]
                    valid_child_vecs.append(child_vecs[flat_i])
                    cg_row.append(pg + 1 + c_k)
                else:
                    cg_row.append(-1)
            if valid_child_vecs:
                p_h11_all[b, p_i] = torch.stack(valid_child_vecs, dim=0).mean(dim=0)
            c_gids_b.append(cg_row)

        parent_gids_all.append(p_gids_b)
        child_gids_all.append(c_gids_b)

        # Build context-before-QA token sequence: place supporting paragraphs FIRST (so they get evicted
        # beyond T_keep_train before the Question+Answer tail!) followed by distractor paragraphs.
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and "paragraphs" in rec:
            supp_set = set(supp_indices)
            ordered_indices = list(supp_indices) + [i for i in range(len(chunks)) if i not in supp_set]
            # Construct chat-templated user prompt with context before Question (exact Qwen3.5 inference format!)
            header_toks = encode_fn("<|im_start|>user\nAnswer the question concisely based on the passages below. Output ONLY the short final answer.\n\n")
            q_tail_str = f"\n\nQuestion: {rec.get('question', '')}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            qa_prompt_toks = encode_fn(q_tail_str) or [1]
            ans_toks = encode_fn(str(rec.get("answer", "")).strip() + "<|im_end|>") or [1]
            tail_budget = len(header_toks) + len(qa_prompt_toks) + len(ans_toks)
            ctx_budget = max(0, (seq_len + 1) - tail_budget)
            ctx_toks: List[int] = []
            for ci in ordered_indices:
                if len(ctx_toks) >= ctx_budget:
                    break
                piece = encode_fn(chunks[ci] + "\n\n")
                if piece:
                    ctx_toks.extend(piece[: ctx_budget - len(ctx_toks)])
            prefix_toks = header_toks + ctx_toks + qa_prompt_toks
        else:
            qa_prompt_toks = encode_fn(prompt) or [1]
            ans_toks = encode_fn(answer) or [1]
            tail_budget = len(qa_prompt_toks) + len(ans_toks)
            ctx_budget = max(0, (seq_len + 1) - tail_budget)

            ctx_toks = []
            if ctx_budget > 0:
                supp_set = set(supp_indices)
                ordered_indices = list(supp_indices) + [i for i in range(len(chunks)) if i not in supp_set]
                for ci in ordered_indices:
                    if len(ctx_toks) >= ctx_budget:
                        break
                    piece = encode_fn(chunks[ci] + "\n")
                    if piece:
                        ctx_toks.extend(piece[: ctx_budget - len(ctx_toks)])
            prefix_toks = ctx_toks + qa_prompt_toks
        full = (prefix_toks + ans_toks)[: seq_len + 1]
        actual_len = len(full)
        if actual_len < seq_len + 1:
            full = full + [pad_token_id] * (seq_len + 1 - actual_len)

        inp_t = torch.tensor(full[:-1], dtype=torch.long, device=dev)
        tgt_t = torch.tensor(full[1:], dtype=torch.long, device=dev)

        # Supervise answer tokens (and optionally post-eviction context tokens for stronger KD/eviction training)
        prefix_len = min(len(prefix_toks), seq_len)
        ans_end = min(len(prefix_toks) + len(ans_toks) - 1, seq_len)
        if supervise_context_after is not None and supervise_context_after < prefix_len:
            tgt_t[: supervise_context_after] = -100
        else:
            tgt_t[: max(0, prefix_len - 1)] = -100
        if ans_end < seq_len:
            tgt_t[ans_end:] = -100
        if (tgt_t != -100).sum() == 0:
            tgt_t[max(0, min(actual_len - 2, seq_len - 1))] = full[min(actual_len - 1, seq_len)]

        inp_list.append(inp_t)
        tgt_list.append(tgt_t)

        # Map ALL supporting chunk indices -> deterministic parent slots (1..15) & child slots (16..75)
        ans_start = max(0, prefix_len - 1)
        qa_mask = torch.zeros(seq_len, device=dev, dtype=torch.bool)
        qa_mask[ans_start : max(ans_start + 1, min(ans_end, seq_len))] = True
        qa_mask = qa_mask & (tgt_t != -100)
        if not qa_mask.any():
            qa_mask = tgt_t != -100

        primary_supp = supp_indices[0]
        p_slot_0 = 1 + (primary_supp // children_per_parent)
        c_slot_0 = 16 + (primary_supp // children_per_parent) * children_per_parent + (primary_supp % children_per_parent)
        gt_p_slot[b, qa_mask] = p_slot_0
        gt_c_slot[b, qa_mask] = c_slot_0

        # Multi-hop target distributions across ALL supporting hops
        unique_p_slots = sorted({1 + (si // children_per_parent) for si in supp_indices if (si // children_per_parent) < num_parents})
        unique_c_slots = sorted({
            16 + (si // children_per_parent) * children_per_parent + (si % children_per_parent)
            for si in supp_indices
            if (si // children_per_parent) < num_parents
        })
        for ps in unique_p_slots:
            if ps < m_slots:
                gt_p_dist[b, qa_mask, ps] = 1.0 / len(unique_p_slots)
        for cs in unique_c_slots:
            if cs < m_slots:
                gt_c_dist[b, qa_mask, cs] = 1.0 / len(unique_c_slots)

    return {
        "input_ids": torch.stack(inp_list, dim=0),
        "target_ids": torch.stack(tgt_list, dim=0),
        "raw_parent_h11": p_h11_all,
        "raw_child_h11": c_h11_all,
        "parent_gids": parent_gids_all,
        "child_gids": child_gids_all,
        "gt_parent_slot": gt_p_slot,
        "gt_child_slot": gt_c_slot,
        "gt_parent_dist": gt_p_dist,
        "gt_child_dist": gt_c_dist,
    }
