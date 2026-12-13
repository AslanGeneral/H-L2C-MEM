"""Sub-DAG v2.1: Lossless O(1) KV/Token Page Router & CPU EvictedPageStore.

Replaces lossy 1-vector residual stream injection (which caused residual drift on general text
and lost rare proper nouns on multi-hop QA) with a zero-retraining, strictly O(1) GPU VRAM
lossless page-routing readout powered by the trained CrossAttn_DAG 2-tier pointer weights:

1. EvictedPageStore (CPU RAM, 0 bytes GPU VRAM): holds raw text/token_ids of evicted document
   chunks and external corpus leaves indexed by child Global ID, plus a fast inverted BM25 index.
2. SubDAGLosslessPageRouter: uses the trained CrossAttn_DAG Pass-0 parent + Pass-1 child pointer
   logits (1-hop or iterative 2-hop bridge expansion, pure neural or hybrid with CPU BM25) to
   select Top-K evicted pages, then materializes their exact tokens into a strictly bounded O(1)
   GPU KV window (total length <= t_keep) and runs R=2 inference with subdag_buffer=None
   (zero residual drift on Stage A OrthoInj + Pass-Gated LoRA representations).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.backbone_pt import HybridKVCache
from hl2c_adapter.subdag_memory import SubDAGBuffer


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "who", "what", "when", "where", "which", "how", "did", "does",
    "do", "this", "these", "those", "his", "her", "their", "they", "she", "him",
})


def _lex_tokenize(text: str) -> List[str]:
    return [w for w in _TOKEN_RE.findall(text.lower()) if len(w) >= 2 and w not in _STOPWORDS]


@dataclass
class PageRecord:
    child_gid: int
    parent_gid: int
    text: str
    token_ids: List[int]
    doc_order: int = 0
    tokens_lex: List[str] = field(default_factory=list)


class BM25Index:
    """Zero-dependency CPU inverted BM25 index over evicted pages or external corpus leaves."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self._doc_gids: List[int] = []
        self._doc_lens: List[int] = []
        self._postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self._avgdl: float = 1.0

    @property
    def num_docs(self) -> int:
        return len(self._doc_gids)

    def add_document(self, gid: int, tokens: Sequence[str]) -> None:
        idx = len(self._doc_gids)
        self._doc_gids.append(int(gid))
        self._doc_lens.append(len(tokens))
        tf = Counter(tokens)
        for term, cnt in tf.items():
            self._postings[term].append((idx, cnt))
        total_len = sum(self._doc_lens)
        self._avgdl = max(1.0, total_len / max(1, len(self._doc_lens)))

    def build_bulk(self, items: Sequence[Tuple[int, Sequence[str]]]) -> None:
        self._doc_gids = []
        self._doc_lens = []
        self._postings = defaultdict(list)
        total_len = 0
        for idx, (gid, tokens) in enumerate(items):
            self._doc_gids.append(int(gid))
            n_tok = len(tokens)
            self._doc_lens.append(n_tok)
            total_len += n_tok
            tf = Counter(tokens)
            for term, cnt in tf.items():
                self._postings[term].append((idx, cnt))
        self._avgdl = max(1.0, total_len / max(1, len(self._doc_gids)))

    def score_query(self, query_text: str, restrict_gids: Optional[Set[int]] = None) -> Dict[int, float]:
        n_docs = len(self._doc_gids)
        if n_docs == 0:
            return {}
        q_terms = _lex_tokenize(query_text)
        if not q_terms:
            return {}
        scores: Dict[int, float] = defaultdict(float)
        k1, b, avgdl = self.k1, self.b, self._avgdl
        for term in set(q_terms):
            plist = self._postings.get(term)
            if not plist:
                continue
            df = len(plist)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for doc_idx, tf in plist:
                gid = self._doc_gids[doc_idx]
                if restrict_gids is not None and gid not in restrict_gids:
                    continue
                dl = self._doc_lens[doc_idx]
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                scores[gid] += idf * (tf * (k1 + 1.0)) / max(1e-9, denom)
        return dict(scores)

    def top_k(self, query_text: str, k: int = 15, restrict_gids: Optional[Set[int]] = None) -> List[Tuple[int, float]]:
        scores = self.score_query(query_text, restrict_gids=restrict_gids)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:k]


class EvictedPageStore:
    """CPU RAM lossless page store (0 bytes GPU VRAM) indexed by Sub-DAG Global IDs."""

    def __init__(self) -> None:
        self.pages: Dict[int, PageRecord] = {}
        self.parent_to_children: Dict[int, List[int]] = defaultdict(list)
        self.child_bm25 = BM25Index()
        self.parent_bm25 = BM25Index()
        self._dirty_bm25 = False

    def add_page(
        self,
        child_gid: int,
        parent_gid: int,
        text: str,
        token_ids: Optional[List[int]] = None,
        doc_order: int = 0,
    ) -> None:
        toks = _lex_tokenize(text)
        rec = PageRecord(
            child_gid=int(child_gid),
            parent_gid=int(parent_gid),
            text=str(text),
            token_ids=list(token_ids) if token_ids is not None else [],
            doc_order=int(doc_order),
            tokens_lex=toks,
        )
        self.pages[int(child_gid)] = rec
        if int(child_gid) not in self.parent_to_children[int(parent_gid)]:
            self.parent_to_children[int(parent_gid)].append(int(child_gid))
        self._dirty_bm25 = True

    def finalize_index(self) -> None:
        child_items = [(gid, rec.tokens_lex) for gid, rec in self.pages.items()]
        self.child_bm25.build_bulk(child_items)
        parent_items = []
        for pgid, cgids in self.parent_to_children.items():
            merged: List[str] = []
            for cg in cgids:
                rec = self.pages.get(cg)
                if rec is not None:
                    merged.extend(rec.tokens_lex)
            parent_items.append((pgid, merged))
        self.parent_bm25.build_bulk(parent_items)
        self._dirty_bm25 = False

    def _ensure_index(self) -> None:
        if self._dirty_bm25:
            self.finalize_index()

    def get_page(self, child_gid: int) -> Optional[PageRecord]:
        return self.pages.get(int(child_gid))

    def host_ram_bytes(self) -> int:
        total = 0
        for rec in self.pages.values():
            total += len(rec.text.encode("utf-8")) + 4 * len(rec.token_ids)
        return total

    def hybrid_select_parents(
        self,
        query_text: str,
        avx2_parent_gids: Sequence[int],
        top_m: int = 15,
        rrf_k: int = 20,
        bm25_weight: float = 1.5,
        lsh_weight: float = 1.0,
    ) -> List[int]:
        """Fuse compiled AVX2 LSH parent candidates with CPU BM25 parent candidates via RRF."""
        self._ensure_index()
        bm25_top = self.parent_bm25.top_k(query_text, k=max(top_m * 2, 30))
        rrf_scores: Dict[int, float] = defaultdict(float)
        for rank, (pgid, sc) in enumerate(bm25_top):
            if sc > 0.0:
                rrf_scores[int(pgid)] += bm25_weight / float(rrf_k + rank + 1)
        for rank, pgid in enumerate(avx2_parent_gids):
            if int(pgid) >= 0:
                rrf_scores[int(pgid)] += lsh_weight / float(rrf_k + rank + 1)
        if not rrf_scores:
            return [int(g) for g in avx2_parent_gids if int(g) >= 0][:top_m]
        ranked = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)
        return [pgid for pgid, _ in ranked[:top_m]]


@dataclass
class LosslessRoutingResult:
    selected_child_gids: List[int]
    hop1_child_gids: List[int]
    hop2_child_gids: List[int]
    parent_top4_gids: List[int]
    child_top4_gids: List[int]
    routing_ms: float
    recalled_tokens: int
    bounded_prompt_tokens: int
    mode: str


class SubDAGLosslessPageRouter:
    """Zero-retraining Sub-DAG v2.1 Lossless O(1) Page Router over trained CrossAttn_DAG weights."""

    def __init__(
        self,
        model: SubDAGLoopModel,
        tokenizer: Any,
        page_store: EvictedPageStore,
        parent_score_weight: float = 0.35,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.page_store = page_store
        self.parent_score_weight = float(parent_score_weight)

    @torch.no_grad()
    def _score_mdag_slots(
        self,
        query_ids: torch.Tensor,
        subdag_buf: SubDAGBuffer,
        t_keep: int = 1024,
    ) -> Tuple[Dict[int, float], Dict[int, float]]:
        """Run trained Prelude + R=2 Core over query_ids against M_DAG to read exact CrossAttn_DAG pointer scores.

        Returns (parent_gid -> log_prob, child_gid -> hierarchical_score).
        """
        cfg = self.model.adapter_cfg
        cache = HybridKVCache(self.model.text_cfg, n_sink=cfg.n_sink, t_keep=t_keep)
        # Keep query input strictly bounded to <= 512 tokens for fast, O(1) routing
        q_ids = query_ids[:, -512:]
        out = self.model(
            q_ids,
            cache=cache,
            subdag_buffer=subdag_buf,
            num_loops=2,
            compute_logits=False,
        )
        if len(out.cross_attn_outputs) < 2:
            return {}, {}

        # Pass 0: Parent pointer logits over slots [1..15] at final query token
        p_start, p_end = cfg.static_parent_start, cfg.static_parent_end
        p_logits = out.cross_attn_outputs[0].ptr_logits[0, -1, p_start:p_end].float()
        p_valid = subdag_buf.slot_valid[0, p_start:p_end]
        p_gids_t = subdag_buf.slot_to_global_id[0, p_start:p_end]

        parent_scores: Dict[int, float] = {}
        if p_valid.any():
            p_logp = F.log_softmax(p_logits.masked_fill(~p_valid, float("-inf")), dim=-1)
            for idx in range(p_end - p_start):
                if bool(p_valid[idx].item()):
                    pg = int(p_gids_t[idx].item())
                    if pg >= 0:
                        parent_scores[pg] = float(p_logp[idx].item())

        # Pass 1: Child pointer logits over slots [16..75] at final query token
        c_start, c_end = cfg.static_child_start, cfg.static_child_end
        c_logits = out.cross_attn_outputs[1].ptr_logits[0, -1, c_start:c_end].float()
        c_valid = subdag_buf.slot_valid[0, c_start:c_end]
        c_gids_t = subdag_buf.slot_to_global_id[0, c_start:c_end]
        c_pgids_t = subdag_buf.slot_parent_gid[0, c_start:c_end]

        child_scores: Dict[int, float] = {}
        if c_valid.any():
            c_logp = F.log_softmax(c_logits.masked_fill(~c_valid, float("-inf")), dim=-1)
            for idx in range(c_end - c_start):
                if bool(c_valid[idx].item()):
                    cg = int(c_gids_t[idx].item())
                    pg = int(c_pgids_t[idx].item())
                    if cg >= 0:
                        p_bonus = parent_scores.get(pg, -10.0)
                        child_scores[cg] = float(c_logp[idx].item()) + self.parent_score_weight * p_bonus
        return parent_scores, child_scores

    def _fuse_neural_and_bm25(
        self,
        neural_child_scores: Dict[int, float],
        query_text: str,
        exclude_gids: Set[int],
        top_k: int,
        use_bm25: bool,
        rrf_k: int = 12,
        neural_weight: float = 1.0,
        bm25_weight: float = 1.25,
    ) -> List[int]:
        valid_gids = {g for g in neural_child_scores.keys() if g not in exclude_gids}
        if not valid_gids:
            return []
        neural_ranked = sorted(
            ((g, neural_child_scores[g]) for g in valid_gids),
            key=lambda kv: kv[1],
            reverse=True,
        )
        if not use_bm25:
            return [g for g, _ in neural_ranked[:top_k]]

        self.page_store._ensure_index()
        bm25_scores = self.page_store.child_bm25.score_query(query_text, restrict_gids=valid_gids)
        bm25_ranked = sorted(bm25_scores.items(), key=lambda kv: kv[1], reverse=True)

        rrf: Dict[int, float] = defaultdict(float)
        for rank, (g, _) in enumerate(neural_ranked):
            rrf[g] += neural_weight / float(rrf_k + rank + 1)
        for rank, (g, sc) in enumerate(bm25_ranked):
            if sc > 0.0:
                rrf[g] += bm25_weight / float(rrf_k + rank + 1)
        fused = sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)
        return [g for g, _ in fused[:top_k]]

    @torch.no_grad()
    def route_pages(
        self,
        question_text: str,
        subdag_buf: SubDAGBuffer,
        mode: str = "pure_2hop",
        top_k_total: int = 4,
        t_keep: int = 1024,
    ) -> LosslessRoutingResult:
        """Select Top-K lossless evicted child pages via trained CrossAttn_DAG pointer routing.

        Modes:
        - 'pure_1hop': Trained CrossAttn_DAG 2-tier pointer only (1 hop, Top-K).
        - 'pure_2hop': Trained CrossAttn_DAG 2-tier pointer, 2-hop bridge expansion (Top-2 + Top-2).
        - 'hybrid_2hop': 2-hop RRF fusion of trained CrossAttn_DAG pointer + CPU BM25 over M_DAG leaves.
        """
        t0 = time.perf_counter()
        dev = next(self.model.parameters()).device
        use_bm25 = mode == "hybrid_2hop"
        do_2hop = mode in ("pure_2hop", "hybrid_2hop") and top_k_total >= 2

        q_ids = self.tokenizer.encode(f"Question: {question_text}\nAnswer:", return_tensors="pt").to(dev)
        p_scores1, c_scores1 = self._score_mdag_slots(q_ids, subdag_buf, t_keep=t_keep)
        p_top4 = [g for g, _ in sorted(p_scores1.items(), key=lambda kv: kv[1], reverse=True)[:4]]
        c_top4 = [g for g, _ in sorted(c_scores1.items(), key=lambda kv: kv[1], reverse=True)[:4]]

        if not do_2hop:
            selected = self._fuse_neural_and_bm25(
                c_scores1, question_text, exclude_gids=set(), top_k=top_k_total, use_bm25=use_bm25
            )
            hop1, hop2 = list(selected), []
        else:
            k1 = max(1, top_k_total // 2)
            k2 = top_k_total - k1
            hop1 = self._fuse_neural_and_bm25(
                c_scores1, question_text, exclude_gids=set(), top_k=k1, use_bm25=use_bm25
            )
            # Hop 2: condition Layer 11/19 query state on Hop-1 recalled pages to discover bridge entities
            bridge_texts = [self.page_store.pages[g].text for g in hop1 if g in self.page_store.pages]
            hop2_query_str = "\n\n".join(bridge_texts) + f"\n\nQuestion: {question_text}\nAnswer:"
            q_ids2 = self.tokenizer.encode(hop2_query_str, truncation=True, max_length=512, return_tensors="pt").to(dev)
            _, c_scores2 = self._score_mdag_slots(q_ids2, subdag_buf, t_keep=t_keep)
            hop2_lex_query = question_text + " " + " ".join(bridge_texts)
            hop2 = self._fuse_neural_and_bm25(
                c_scores2, hop2_lex_query, exclude_gids=set(hop1), top_k=k2, use_bm25=use_bm25
            )
            selected = hop1 + hop2

        # Preserve original document order for coherent reading by the LLM
        selected_ordered = sorted(
            selected,
            key=lambda g: self.page_store.pages[g].doc_order if g in self.page_store.pages else g,
        )
        routing_ms = (time.perf_counter() - t0) * 1000.0
        return LosslessRoutingResult(
            selected_child_gids=selected_ordered,
            hop1_child_gids=hop1,
            hop2_child_gids=hop2,
            parent_top4_gids=p_top4,
            child_top4_gids=c_top4,
            routing_ms=round(routing_ms, 2),
            recalled_tokens=0,
            bounded_prompt_tokens=0,
            mode=mode,
        )

    def build_bounded_o1_prompt(
        self,
        selected_child_gids: Sequence[int],
        question_text: str,
        instruction_prefix: str,
        t_keep: int = 1024,
        max_recall_tokens: int = 640,
        local_tail_text: str = "",
        format_chat_fn: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, int, int]:
        """Materialize selected lossless pages + optional local tail + question strictly within <= t_keep tokens."""
        dev = next(self.model.parameters()).device
        q_suffix = f"\n\nQuestion: {question_text}"
        base_prompt = f"{instruction_prefix}\n\n{q_suffix}"
        if format_chat_fn is not None:
            base_prompt = format_chat_fn(self.tokenizer, base_prompt)
        overhead = len(self.tokenizer.encode(base_prompt))
        avail_for_ctx = max(64, int(t_keep) - overhead - 8)
        recall_budget = min(int(max_recall_tokens), avail_for_ctx)

        recalled_chunks: List[str] = []
        used_recall = 0
        for gid in selected_child_gids:
            rec = self.page_store.get_page(gid)
            if rec is None:
                continue
            toks = rec.token_ids if rec.token_ids else self.tokenizer.encode(rec.text)
            if used_recall + len(toks) <= recall_budget:
                recalled_chunks.append(rec.text)
                used_recall += len(toks)
            elif recall_budget - used_recall >= 40:
                # Truncate last recalled page cleanly to respect strict O(1) t_keep budget
                rem = recall_budget - used_recall
                recalled_chunks.append(self.tokenizer.decode(toks[:rem], skip_special_tokens=True))
                used_recall += rem
                break

        # Fill any leftover budget within t_keep with the most recent local tail
        rem_local = avail_for_ctx - used_recall
        ctx_parts = list(recalled_chunks)
        if local_tail_text and rem_local >= 48:
            tail_toks = self.tokenizer.encode(local_tail_text)
            if len(tail_toks) > rem_local:
                tail_toks = tail_toks[-rem_local:]
            ctx_parts.append(self.tokenizer.decode(tail_toks, skip_special_tokens=True))

        user_content = f"{instruction_prefix}\n\n" + "\n\n".join(ctx_parts) + q_suffix
        prompt_str = format_chat_fn(self.tokenizer, user_content) if format_chat_fn is not None else (user_content + "\nAnswer:")
        ids = self.tokenizer.encode(prompt_str, return_tensors="pt").to(dev)
        # Hard safety clamp: never exceed strict O(1) t_keep GPU KV budget
        if ids.shape[1] > t_keep:
            ids = ids[:, -t_keep:]
        return ids, int(used_recall), int(ids.shape[1])
