"""Comprehensive Head-to-Head Evaluation & Hardware Benchmark Suite for H-L2C-Adapter v2.0.4.

Compares Original Frozen Qwen/Qwen3.5-2B (R=1 Full-KV & Evicted-KV) against:
  - Stage A Adapter (R=2 Shared-KV/State)
  - Production Stage B Adapter (R=2 + 128-slot SubDAG + AVX2 External Memory)
  - R=1 Kill-Switch bit-exact parity & UntiedInt8Linear lm_head delta-PPL

All evaluations run on identical held-out splits (WikiText-2 test, GSM8K test, MATH-500,
MuSiQue answerable dev) and record canonical comparison tables to Qualia + JSON artifacts.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
import math
from pathlib import Path
import re
import string
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.backbone_pt import HybridKVCache, UntiedInt8Linear, measure_untied_int8_lm_head_delta_ppl
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_adapter.runtime.lsh_bridge import AVX2SubDAGIndex
from hl2c_adapter.runtime.t4_runner import T4SubDAGRunner
from hl2c_adapter.subdag_memory import SubDAGBuffer, build_two_tier_tree_zero_flops


def _normalize_qa(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _qa_em_f1(pred: str, golds: List[str]) -> Tuple[float, float]:
    pred_n = _normalize_qa(pred)
    best_em, best_f1 = 0.0, 0.0
    pred_toks = pred_n.split()
    for g in golds:
        g_n = _normalize_qa(g)
        if not g_n:
            continue
        em = 1.0 if (pred_n == g_n or g_n in pred_n) else 0.0
        g_toks = g_n.split()
        common = Counter(pred_toks) & Counter(g_toks)
        num_same = sum(common.values())
        if num_same == 0:
            f1 = 0.0
        else:
            p = num_same / max(1, len(pred_toks))
            r = num_same / max(1, len(g_toks))
            f1 = 2 * p * r / (p + r)
        best_em = max(best_em, em)
        best_f1 = max(best_f1, f1)
    return best_em, best_f1


def _extract_last_number(text: str) -> Optional[str]:
    # Prefer explicit #### or \boxed{} answer if present
    m_hash = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m_hash:
        return m_hash[-1].replace(",", "").rstrip(".")
    m_box = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m_box:
        inner = m_box[-1].strip().replace(",", "")
        m_num = re.findall(r"-?\d+(?:\.\d+)?", inner)
        return m_num[-1] if m_num else inner
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    if not nums:
        return None
    return nums[-1].replace(",", "").rstrip(".")


def _numbers_equal(pred_num: Optional[str], gold_num: Optional[str]) -> bool:
    if pred_num is None or gold_num is None:
        return False
    if pred_num.strip() == gold_num.strip():
        return True
    try:
        return abs(float(pred_num) - float(gold_num)) < 1e-4
    except ValueError:
        return _normalize_qa(pred_num) == _normalize_qa(gold_num)


def load_model_and_tokenizer(
    model_dir: Path,
    adapter_ckpt: Optional[Path] = None,
    device: Optional[torch.device] = None,
    enable_coda_lora: bool = False,
) -> Tuple[SubDAGLoopModel, Any, Dict[str, int]]:
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tc = Qwen35TextConfig.from_hf_json(model_dir / "config.json")
    ac = HL2CAdapterConfig(mdag_slots=128, enable_coda_lora=enable_coda_lora)
    model = SubDAGLoopModel(tc, ac)

    state: Dict[str, torch.Tensor] = {}
    for sf in sorted(model_dir.glob("*.safetensors")):
        state.update(load_file(str(sf)))
    load_stats = model.backbone.load_from_hf_state_dict(state, strict=True)

    has_native_bf16 = (
        dev.type == "cuda"
        and torch.cuda.get_device_capability(dev)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    dtype = torch.bfloat16 if has_native_bf16 else (torch.float16 if dev.type == "cuda" else torch.float32)
    model = model.to(device=dev, dtype=dtype).eval()

    if adapter_ckpt is not None:
        ckpt = torch.load(adapter_ckpt, map_location=dev, weights_only=False)
        sd = ckpt.get("adapter_state_dict", ckpt)
        # Keep adapter weights in model dtype during eval for fast Tensor Core execution
        sd_cast = {k: v.to(device=dev, dtype=dtype) if v.is_floating_point() else v.to(device=dev) for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd_cast, strict=False)
        nb_miss = [k for k in missing if not k.startswith("backbone.") and not k.startswith("lsh.")]
        if nb_miss or unexpected:
            print(f"[load note] non_backbone_missing={nb_miss[:5]}, unexpected={unexpected[:5]}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    return model, tokenizer, load_stats


@torch.no_grad()
def greedy_generate(
    model: SubDAGLoopModel,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 128,
    num_loops: int = 1,
    t_keep: int = 4096,
    subdag_buf: Optional[SubDAGBuffer] = None,
    runner: Optional[T4SubDAGRunner] = None,
    stop_strings: Optional[List[str]] = None,
) -> Tuple[str, Dict[str, Any]]:
    dev = prompt_ids.device
    seq_len = int(prompt_ids.shape[1])
    w_chunk = model.adapter_cfg.w_chunk
    cache = HybridKVCache(model.text_cfg, n_sink=model.adapter_cfg.n_sink, t_keep=t_keep)

    t0 = time.perf_counter()
    out = None
    for start in range(0, seq_len, w_chunk):
        end = min(start + w_chunk, seq_len)
        c_ids = prompt_ids[:, start:end]
        h11, cos, sin, cache = model.forward_prelude(c_ids, cache=cache)
        if runner is not None and subdag_buf is not None and runner.avx2_index is not None:
            runner.prefetch_boundary_1phase(h11.mean(dim=1), subdag_buf)
        out = model.forward_core_and_coda(h11, cos, sin, cache, subdag_buffer=subdag_buf, num_loops=num_loops)
        evicted = cache.evict_full_kv_if_needed(w_chunk, t_keep_override=t_keep)
        if evicted > 0 and subdag_buf is not None:
            sess_g = model.compressor.compress_session(out.h23[:, -1, :])
            subdag_buf.push_session_gist(0, sess_g[0], gid=cache.total_seen_tokens, parent_gid=-1)

    assert out is not None
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_prefill = time.perf_counter()

    eos_id = getattr(tokenizer, "eos_token_id", None)
    gen_ids: List[int] = []
    next_tok = int(out.logits[0, -1].argmax().item())
    if eos_id is None or next_tok != eos_id:
        gen_ids.append(next_tok)
        for _ in range(1, max_new_tokens):
            tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=dev)
            h11, cos, sin, cache = model.forward_prelude(tok_t, cache=cache)
            out_s = model.forward_core_and_coda(h11, cos, sin, cache, subdag_buffer=subdag_buf, num_loops=num_loops)
            evicted = cache.evict_full_kv_if_needed(w_chunk, t_keep_override=t_keep)
            if evicted > 0 and subdag_buf is not None:
                sess_g = model.compressor.compress_session(out_s.h23[:, -1, :])
                subdag_buf.push_session_gist(0, sess_g[0], gid=cache.total_seen_tokens, parent_gid=-1)
            next_tok = int(out_s.logits[0, -1].argmax().item())
            if eos_id is not None and next_tok == eos_id:
                break
            gen_ids.append(next_tok)
            if stop_strings and (len(gen_ids) % 4 == 0 or len(gen_ids) == max_new_tokens):
                cur = tokenizer.decode(gen_ids, skip_special_tokens=True)
                if any(s in cur for s in stop_strings):
                    break

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_end = time.perf_counter()
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    if stop_strings:
        for s in stop_strings:
            if s in text:
                text = text.split(s)[0]
                break
    stats = {
        "prompt_tokens": seq_len,
        "gen_tokens": len(gen_ids),
        "ttft_ms": (t_prefill - t0) * 1000.0,
        "tpot_ms": ((t_end - t_prefill) * 1000.0 / max(1, len(gen_ids) - 1)) if len(gen_ids) > 1 else 0.0,
        "cache_mib": cache.clone_state_summary()["total_bytes"] / (1024.0 * 1024.0),
        "evicted_tokens": cache.total_evicted_tokens,
    }
    return text, stats


@torch.no_grad()
def eval_wikitext2_ppl(
    model: SubDAGLoopModel,
    tokenizer: Any,
    wt2_path: Path,
    num_loops: int = 1,
    t_keep: int = 4096,
    max_tokens: int = 12288,
    window_len: int = 4096,
    chunk_size: int = 512,
    use_session_subdag: bool = False,
) -> Dict[str, float]:
    """Compute exact held-out WikiText-2 test NLL & PPL across 4K-token windows."""
    dev = next(model.parameters()).device
    docs = [json.loads(line)["text"] for line in wt2_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    all_ids = tokenizer.encode("\n\n".join(docs), add_special_tokens=False)[: max_tokens + 1]

    nll_sum = 0.0
    tok_count = 0
    post_evict_nll_sum = 0.0
    post_evict_count = 0
    total_evicted = 0

    for w_start in range(0, len(all_ids) - 1, window_len):
        w_end = min(w_start + window_len + 1, len(all_ids))
        if w_end - w_start < 16:
            break
        seq = torch.tensor([all_ids[w_start:w_end]], dtype=torch.long, device=dev)
        inp, tgt = seq[:, :-1], seq[:, 1:]
        seq_len = int(inp.shape[1])

        cache = HybridKVCache(model.text_cfg, n_sink=model.adapter_cfg.n_sink, t_keep=t_keep)
        subdag_buf = SubDAGBuffer(model.adapter_cfg, batch_size=1, device=dev, dtype=next(model.parameters()).dtype) if use_session_subdag else None

        # Pre-seed static slots from chunk Layer #11 embeddings as chunks evict (zero-FLOP 2-tier)
        evicted_h11: List[torch.Tensor] = []
        evicted_comp: List[torch.Tensor] = []

        for c_idx, start in enumerate(range(0, seq_len, chunk_size)):
            end = min(start + chunk_size, seq_len)
            inp_c = inp[:, start:end]
            tgt_c = tgt[:, start:end]
            pos_c = torch.arange(start, end, device=dev).unsqueeze(0)

            out = model(inp_c, position_ids=pos_c, cache=cache, subdag_buffer=subdag_buf, num_loops=num_loops, compute_logits=False)
            # Sub-chunk lm_head to stay memory-efficient
            for s in range(0, end - start, 128):
                e = min(s + 128, end - start)
                logits_c = model.backbone.lm_head(out.h23[:, s:e, :]).float()
                loss_sum = float(F.cross_entropy(logits_c.reshape(-1, logits_c.shape[-1]), tgt_c[:, s:e].reshape(-1), reduction="sum").item())
                n_tok = int(tgt_c[:, s:e].numel())
                nll_sum += loss_sum
                tok_count += n_tok
                if cache.total_evicted_tokens > 0:
                    post_evict_nll_sum += loss_sum
                    post_evict_count += n_tok

            evicted = cache.evict_full_kv_if_needed(chunk_size, t_keep_override=t_keep)
            if evicted > 0:
                total_evicted += evicted
            if subdag_buf is not None:
                sess_g = model.compressor.compress_session(out.h23[:, -1, :])
                subdag_buf.push_session_gist(0, sess_g[0], gid=900000 + c_idx, parent_gid=-1)
                h11_m = out.h11.mean(dim=1).squeeze(0).float()
                evicted_h11.append(h11_m)
                evicted_comp.append(model.compressor.compress_static(h11_m.unsqueeze(0)).squeeze(0).float())
                if len(evicted_comp) >= 1:
                    n_c = len(evicted_comp)
                    mc = model.adapter_cfg.max_children_per_parent
                    n_p = min(model.adapter_cfg.num_static_parents, math.ceil(n_c / mc))
                    p_vecs = torch.zeros((n_p, model.adapter_cfg.d_dag), device=dev)
                    c_vecs = torch.zeros((n_p, mc, model.adapter_cfg.d_dag), device=dev)
                    p_gids, c_gids = [], []
                    for p_i in range(n_p):
                        pg = 2000 + p_i * 10
                        p_gids.append(pg)
                        cg_row = []
                        grp = []
                        for k in range(mc):
                            fi = p_i * mc + k
                            if fi < n_c:
                                c_vecs[p_i, k] = evicted_comp[fi]
                                grp.append(evicted_comp[fi])
                                cg_row.append(pg + 1 + k)
                            else:
                                cg_row.append(-1)
                        if grp:
                            p_vecs[p_i] = torch.stack(grp, dim=0).mean(dim=0)
                        c_gids.append(cg_row)
                    subdag_buf.load_static_subgraph_1phase(0, p_vecs, p_gids, c_vecs, c_gids)

    avg_nll = nll_sum / max(1, tok_count)
    post_nll = (post_evict_nll_sum / post_evict_count) if post_evict_count > 0 else avg_nll
    return {
        "tokens_evaluated": tok_count,
        "nll": round(avg_nll, 5),
        "ppl": round(math.exp(min(avg_nll, 20.0)), 4),
        "post_evict_tokens": post_evict_count,
        "post_evict_ppl": round(math.exp(min(post_nll, 20.0)), 4),
        "evicted_tokens": total_evicted,
    }


def _format_chat(tokenizer: Any, user_content: str) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return str(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": user_content}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        except Exception:
            try:
                return str(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": user_content}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            except Exception:
                pass
    return user_content + "\nAnswer:"


@torch.no_grad()
def eval_gsm8k(
    model: SubDAGLoopModel,
    tokenizer: Any,
    gsm_path: Path,
    n_samples: int = 60,
    num_loops: int = 1,
    max_new_tokens: int = 320,
) -> Dict[str, Any]:
    dev = next(model.parameters()).device
    records = json.loads(gsm_path.read_text(encoding="utf-8"))[:n_samples]
    correct = 0
    latencies = []
    for rec in tqdm(records, desc=f"GSM8K(R={num_loops})"):
        user_msg = (
            "Solve the math problem concisely in a few short steps, and write the final numeric answer on the last line as: #### <number>\n\n"
            f"Question: {rec['question']}"
        )
        prompt = _format_chat(tokenizer, user_msg)
        ids = tokenizer.encode(prompt, return_tensors="pt").to(dev)
        pred_text, st = greedy_generate(
            model, tokenizer, ids, max_new_tokens=max_new_tokens, num_loops=num_loops, t_keep=4096, stop_strings=["\nQuestion:"]
        )
        gold_num = _extract_last_number(rec["answer"])
        pred_num = _extract_last_number(pred_text)
        if _numbers_equal(pred_num, gold_num):
            correct += 1
        latencies.append(st["tpot_ms"])
    return {
        "n_samples": len(records),
        "accuracy": round(correct / max(1, len(records)), 4),
        "correct": correct,
        "median_tpot_ms": round(float(np.median(latencies)) if latencies else 0.0, 2),
    }


@torch.no_grad()
def eval_math500(
    model: SubDAGLoopModel,
    tokenizer: Any,
    math_path: Path,
    n_samples: int = 40,
    num_loops: int = 1,
    max_new_tokens: int = 320,
) -> Dict[str, Any]:
    dev = next(model.parameters()).device
    records = json.loads(math_path.read_text(encoding="utf-8"))[:n_samples]
    correct = 0
    for rec in tqdm(records, desc=f"MATH500(R={num_loops})"):
        user_msg = (
            "Solve this math problem concisely and put your final answer inside \\boxed{}.\n\n"
            f"Problem: {rec['problem']}"
        )
        prompt = _format_chat(tokenizer, user_msg)
        ids = tokenizer.encode(prompt, return_tensors="pt").to(dev)
        pred_text, _ = greedy_generate(
            model, tokenizer, ids, max_new_tokens=max_new_tokens, num_loops=num_loops, t_keep=4096, stop_strings=["\nProblem:"]
        )
        gold_ans = str(rec["answer"]).strip()
        pred_ans = _extract_last_number(pred_text)
        gold_num = _extract_last_number(f"\\boxed{{{gold_ans}}}")
        if _numbers_equal(pred_ans, gold_num) or (gold_ans and _normalize_qa(gold_ans) in _normalize_qa(pred_text[-100:])):
            correct += 1
    return {
        "n_samples": len(records),
        "accuracy": round(correct / max(1, len(records)), 4),
        "correct": correct,
    }


@torch.no_grad()
def eval_musique_eviction(
    model: SubDAGLoopModel,
    tokenizer: Any,
    musique_path: Path,
    n_samples: int = 60,
    num_loops: int = 1,
    t_keep: int = 1024,
    use_subdag: bool = False,
    avx2_index: Optional[AVX2SubDAGIndex] = None,
    max_new_tokens: int = 32,
) -> Dict[str, Any]:
    """Evaluate held-out MuSiQue multi-hop QA under Full-KV vs Physical Eviction (T_keep=1024) + SubDAG.

    Places supporting paragraphs early in the 20-paragraph context so T_keep=1024 genuinely evicts
    supporting paragraphs before the Question/Answer, measuring both generative EM/F1 AND exact
    answer token NLL + Top-4 pointer recall using Qwen3.5 native chat template (enable_thinking=False).
    """
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    records = json.loads(musique_path.read_text(encoding="utf-8"))[:n_samples]
    w_chunk = model.adapter_cfg.w_chunk
    mc = model.adapter_cfg.max_children_per_parent
    num_parents = model.adapter_cfg.num_static_parents
    max_children = num_parents * mc
    runner = T4SubDAGRunner(model, avx2_index) if (use_subdag and avx2_index is not None) else None

    ems, f1s, ans_nlls, ptr_p_recalls, ptr_c_recalls = [], [], [], [], []
    evicted_list = []

    for rec in tqdm(records, desc=f"MuSiQue(R={num_loops},tk={t_keep},dag={use_subdag})"):
        raw_paras = rec["paragraphs"][:max_children]
        chunks = [f"{p.get('title', '')}: {p.get('paragraph_text', '')}".strip() for p in raw_paras]
        supp_indices = [i for i, p in enumerate(raw_paras) if p.get("is_supporting")]
        if not supp_indices:
            supp_indices = [0]
        supp_set = set(supp_indices)
        # Put supporting paragraphs FIRST (early chunks -> physically evicted past t_keep=1024) + distractors
        ordered_idx = list(supp_indices) + [i for i in range(len(chunks)) if i not in supp_set]
        ctx_text = "\n\n".join(chunks[i] for i in ordered_idx)
        user_msg = (
            "Answer the question concisely based on the passages below. Output ONLY the short final answer.\n\n"
            f"{ctx_text}\n\nQuestion: {rec['question']}"
        )
        prompt = _format_chat(tokenizer, user_msg)
        answer_str = str(rec["answer"]).strip()
        golds = [answer_str] + [str(a).strip() for a in (rec.get("answer_aliases") or []) if str(a).strip()]

        prompt_ids = tokenizer.encode(prompt, return_tensors="pt").to(dev)
        ans_ids = tokenizer.encode(answer_str, add_special_tokens=False)
        if not ans_ids:
            continue

        subdag_buf = None
        if use_subdag:
            subdag_buf = SubDAGBuffer(model.adapter_cfg, batch_size=1, device=dev, dtype=dtype)
            if runner is None:
                # Populate 128-slot M_DAG from document paragraphs via batched causal Stage 0 Prelude
                pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
                tok_c = [tokenizer.encode(ch_text, truncation=True, max_length=w_chunk, add_special_tokens=False) or [max(1, pad_id)] for ch_text in chunks]
                child_vecs = []
                for s_i in range(0, len(tok_c), 20):
                    grp = tok_c[s_i : s_i + 20]
                    lens = [len(g) for g in grp]
                    raw_max = max(lens)
                    bucket = 128 if raw_max <= 128 else (256 if raw_max <= 256 else w_chunk)
                    ch_t = torch.tensor([g + [pad_id] * (bucket - len(g)) for g in grp], dtype=torch.long, device=dev)
                    h11_g, _, _, _ = model.forward_prelude(ch_t, cache=None)
                    for r_i, orig_l in enumerate(lens):
                        child_vecs.append(h11_g[r_i, :orig_l, :].mean(dim=0).float())
                h11_t = torch.stack(child_vecs, dim=0)
                c_comp = model.compressor.compress_static(h11_t).float()
                n_p = min(num_parents, math.ceil(len(chunks) / mc))
                p_vecs = torch.zeros((n_p, model.adapter_cfg.d_dag), device=dev)
                c_vecs = torch.zeros((n_p, mc, model.adapter_cfg.d_dag), device=dev)
                p_gids, c_gids = [], []
                for p_i in range(n_p):
                    pg = 10000 + p_i * 10
                    p_gids.append(pg)
                    cg_row, grp = [], []
                    for k in range(mc):
                        fi = p_i * mc + k
                        if fi < len(chunks):
                            c_vecs[p_i, k] = c_comp[fi]
                            grp.append(c_comp[fi])
                            cg_row.append(pg + 1 + k)
                        else:
                            cg_row.append(-1)
                    if grp:
                        p_vecs[p_i] = torch.stack(grp, dim=0).mean(dim=0)
                    c_gids.append(cg_row)
                subdag_buf.load_static_subgraph_1phase(0, p_vecs, p_gids, c_vecs, c_gids)

        # 1. Exact Answer NLL + Pointer Recall on Answer tokens (teacher-forced over exact same evicted cache)
        full_ids = torch.cat([prompt_ids, torch.tensor([ans_ids], dtype=torch.long, device=dev)], dim=1)
        p_len = int(prompt_ids.shape[1])
        total_len = int(full_ids.shape[1])
        cache = HybridKVCache(model.text_cfg, n_sink=model.adapter_cfg.n_sink, t_keep=t_keep)
        eval_nll_sum = 0.0
        eval_tok_cnt = 0
        last_ca_out = None

        for start in range(0, total_len - 1, w_chunk):
            end = min(start + w_chunk, total_len - 1)
            inp_c = full_ids[:, start:end]
            tgt_c = full_ids[:, start + 1 : end + 1]
            pos_c = torch.arange(start, end, device=dev).unsqueeze(0)
            h11, cos, sin, cache = model.forward_prelude(inp_c, position_ids=pos_c, cache=cache)
            if runner is not None and subdag_buf is not None:
                runner.prefetch_boundary_1phase(h11.mean(dim=1), subdag_buf)
            out = model.forward_core_and_coda(h11, cos, sin, cache, subdag_buffer=subdag_buf, num_loops=num_loops, compute_logits=False)
            if end >= p_len:
                ans_local_start = max(0, p_len - 1 - start)
                logits_ans = model.backbone.lm_head(out.h23[:, ans_local_start:, :]).float()
                tgt_ans = tgt_c[:, ans_local_start:]
                eval_nll_sum += float(F.cross_entropy(logits_ans.reshape(-1, logits_ans.shape[-1]), tgt_ans.reshape(-1), reduction="sum").item())
                eval_tok_cnt += int(tgt_ans.numel())
                if out.cross_attn_outputs:
                    last_ca_out = (out.cross_attn_outputs, ans_local_start)
            evicted = cache.evict_full_kv_if_needed(w_chunk, t_keep_override=t_keep)
            if evicted > 0 and subdag_buf is not None:
                sess_g = model.compressor.compress_session(out.h23[:, -1, :])
                subdag_buf.push_session_gist(0, sess_g[0], gid=cache.total_seen_tokens, parent_gid=-1)

        ans_nlls.append(eval_nll_sum / max(1, eval_tok_cnt))
        evicted_list.append(cache.total_evicted_tokens)

        if last_ca_out is not None and runner is None:
            ca_outs, a_start = last_ca_out
            gt_p = {1 + (si // mc) for si in supp_indices if (si // mc) < num_parents}
            gt_c = {16 + (si // mc) * mc + (si % mc) for si in supp_indices if (si // mc) < num_parents}
            top4_p = set(ca_outs[0].ptr_logits[0, a_start, :].topk(k=4).indices.tolist())
            ptr_p_recalls.append(len(gt_p & top4_p) / max(1, len(gt_p)))
            if len(ca_outs) > 1:
                top4_c = set(ca_outs[1].ptr_logits[0, a_start, :].topk(k=4).indices.tolist())
                ptr_c_recalls.append(len(gt_c & top4_c) / max(1, len(gt_c)))

        # 2. Generative EM & Token F1 (reset working-session slots on SubDAGBuffer so NLL pass doesn't leak!)
        gen_subdag_buf = None
        if use_subdag and subdag_buf is not None:
            gen_subdag_buf = SubDAGBuffer(model.adapter_cfg, batch_size=1, device=dev, dtype=dtype)
            if runner is None:
                gen_subdag_buf.load_static_subgraph_1phase(0, p_vecs, p_gids, c_vecs, c_gids)
        pred_text, _ = greedy_generate(
            model,
            tokenizer,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            num_loops=num_loops,
            t_keep=t_keep,
            subdag_buf=gen_subdag_buf,
            runner=runner,
            stop_strings=["\n\n", "\nQuestion:"],
        )
        clean_pred = pred_text.strip().splitlines()[0].strip() if pred_text.strip() else ""
        em, f1 = _qa_em_f1(clean_pred, golds)
        ems.append(em)
        f1s.append(f1)

    avg_ans_nll = float(np.mean(ans_nlls)) if ans_nlls else 0.0
    return {
        "n_samples": len(ems),
        "em": round(float(np.mean(ems)) if ems else 0.0, 4),
        "f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "answer_nll": round(avg_ans_nll, 4),
        "answer_ppl": round(math.exp(min(avg_ans_nll, 20.0)), 4),
        "avg_evicted_tokens": round(float(np.mean(evicted_list)) if evicted_list else 0.0, 1),
        "ptr_parent_recall4": round(float(np.mean(ptr_p_recalls)) if ptr_p_recalls else 0.0, 4),
        "ptr_child_recall4": round(float(np.mean(ptr_c_recalls)) if ptr_c_recalls else 0.0, 4),
    }


@torch.no_grad()
def benchmark_long_context_scaling(
    model: SubDAGLoopModel,
    context_lengths: Tuple[int, ...] = (2048, 4096, 8192, 16384, 32768),
    decode_steps: int = 24,
    avx2_index: Optional[AVX2SubDAGIndex] = None,
) -> List[Dict[str, Any]]:
    """Measure real GPU KV+State memory (MiB) & decode latency (ms/tok) across 2K..32K contexts."""
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    w_chunk = model.adapter_cfg.w_chunk
    rows: List[Dict[str, Any]] = []

    for mode_name, num_loops, t_keep, use_dag in [
        ("Stock_Qwen35_2B_R1_FullKV", 1, 131072, False),
        ("HL2C_v204_R2_O1_SubDAG", 2, 4096, True),
    ]:
        runner = T4SubDAGRunner(model, avx2_index) if (use_dag and avx2_index is not None) else None
        for ctx_len in context_lengths:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            cache = HybridKVCache(model.text_cfg, n_sink=model.adapter_cfg.n_sink, t_keep=t_keep)
            subdag_buf = SubDAGBuffer(model.adapter_cfg, batch_size=1, device=dev, dtype=dtype) if use_dag else None
            ids = torch.randint(10, 50000, (1, ctx_len), device=dev)

            t0 = time.perf_counter()
            for start in range(0, ctx_len, w_chunk):
                end = min(start + w_chunk, ctx_len)
                h11, cos, sin, cache = model.forward_prelude(ids[:, start:end], cache=cache)
                if runner is not None and subdag_buf is not None:
                    runner.prefetch_boundary_1phase(h11.mean(dim=1), subdag_buf)
                out = model.forward_core_and_coda(h11, cos, sin, cache, subdag_buffer=subdag_buf, num_loops=num_loops, compute_logits=False)
                evicted = cache.evict_full_kv_if_needed(w_chunk, t_keep_override=t_keep)
                if evicted > 0 and subdag_buf is not None:
                    sess_g = model.compressor.compress_session(out.h23[:, -1, :])
                    subdag_buf.push_session_gist(0, sess_g[0], gid=cache.total_seen_tokens, parent_gid=-1)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - t0) * 1000.0

            # Warmup 3 decode tokens then measure clean steady-state decode latency
            for w_i in range(3):
                wtok = torch.tensor([[50 + w_i]], dtype=torch.long, device=dev)
                if runner is not None:
                    _ = runner.step(wtok, cache=cache, subdag_buffer=subdag_buf, num_loops=num_loops, is_boundary_step=False)
                else:
                    _ = model(wtok, cache=cache, subdag_buffer=subdag_buf, num_loops=num_loops, compute_logits=True)
                    cache.evict_full_kv_if_needed(w_chunk, t_keep_override=t_keep)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_dec0 = time.perf_counter()
            for d_i in range(decode_steps):
                tok = torch.tensor([[100 + d_i]], dtype=torch.long, device=dev)
                if runner is not None:
                    _ = runner.step(tok, cache=cache, subdag_buffer=subdag_buf, num_loops=num_loops, is_boundary_step=(d_i == 0))
                else:
                    _ = model(tok, cache=cache, subdag_buffer=subdag_buf, num_loops=num_loops, compute_logits=True)
                    cache.evict_full_kv_if_needed(w_chunk, t_keep_override=t_keep)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            tpot_ms = (time.perf_counter() - t_dec0) * 1000.0 / decode_steps
            st = cache.clone_state_summary()
            mdag_mib = (subdag_buf.slots.numel() * subdag_buf.slots.element_size() / (1024.0 * 1024.0)) if subdag_buf is not None else 0.0
            kv_state_mib = st["total_bytes"] / (1024.0 * 1024.0) + mdag_mib
            peak_vram_mib = (torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)) if dev.type == "cuda" else 0.0

            row = {
                "variant": mode_name,
                "context_len": int(ctx_len),
                "kv_state_mib": round(kv_state_mib, 3),
                "peak_vram_mib": round(peak_vram_mib, 1),
                "prefill_ms": round(prefill_ms, 2),
                "tpot_ms": round(tpot_ms, 3),
                "decode_tok_s": round(1000.0 / max(tpot_ms, 1e-6), 2),
                "evicted_tokens": int(cache.total_evicted_tokens),
            }
            rows.append(row)
            print(f"[Scale] {mode_name:28s} T={ctx_len:5d} | KV+State={kv_state_mib:7.2f} MiB | TPOT={tpot_ms:6.2f} ms ({row['decode_tok_s']:6.1f} tok/s) | evicted={cache.total_evicted_tokens}")
    return rows


async def main() -> None:
    parser = argparse.ArgumentParser(description="Full Head-to-Head H-L2C-Adapter v2.0.4 Benchmark Suite")
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--stage-a-ckpt", type=str, default=None)
    parser.add_argument("--stage-b-ckpt", type=str, default=None)
    parser.add_argument("--corpus-dir", type=str, default=None)
    parser.add_argument("--enable-coda-lora", action="store_true")
    parser.add_argument("--mode", choices=["baseline", "stage_a", "full_compare"], default="full_compare")
    parser.add_argument("--gsm8k-n", type=int, default=60)
    parser.add_argument("--math-n", type=int, default=40)
    parser.add_argument("--musique-n", type=int, default=60)
    parser.add_argument("--wt2-tokens", type=int, default=12288)
    parser.add_argument("--out-json", type=str, default="artifacts/eval_full_report.json")
    parser.add_argument("--reuse-baseline-json", type=str, default=None, help="Reuse exact Stock baseline rows from prior baseline run on identical splits")
    parser.add_argument("--run-scaling", action="store_true")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    data_dir = Path(args.data_dir)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load AVX2 corpus index if provided
    avx_index = None
    lsh_sd = None
    if args.corpus_dir:
        cdir = Path(args.corpus_dir)
        npz = np.load(cdir / "corpus_index.npz")
        lsh_sd = torch.load(cdir / "lsh_weights_fp16.pt", map_location=dev, weights_only=False)
        avx_index = AVX2SubDAGIndex(d_dag=768, max_children=4)
        avx_index.build(npz["parent_bits"], npz["parent_vecs"], npz["parent_gids"], npz["child_vecs"], npz["child_gids"])

    comparison_rows: List[Dict[str, Any]] = []
    extra_diagnostics: Dict[str, Any] = {}

    def _run_variant(
        label: str,
        ckpt_path: Optional[Path],
        num_loops: int,
        t_keep_evict: int,
        use_subdag: bool,
        use_avx2: bool = False,
        reuse_math_from: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        model, tok, load_stats = load_model_and_tokenizer(model_dir, adapter_ckpt=ckpt_path, device=dev, enable_coda_lora=args.enable_coda_lora)
        if lsh_sd is not None:
            model.lsh.weight.copy_(lsh_sd["weight"].to(model.lsh.weight.dtype))

        print(f"\n=== Evaluating {label} (R={num_loops}, t_keep={t_keep_evict}, subdag={use_subdag}, avx2={use_avx2}) ===")
        wt2_full = eval_wikitext2_ppl(model, tok, data_dir / "val_wikitext2_test.jsonl", num_loops=num_loops, t_keep=4096, max_tokens=args.wt2_tokens, use_session_subdag=False)
        wt2_ev = eval_wikitext2_ppl(model, tok, data_dir / "val_wikitext2_test.jsonl", num_loops=num_loops, t_keep=t_keep_evict, max_tokens=args.wt2_tokens, use_session_subdag=use_subdag)
        if reuse_math_from is not None:
            gsm = {"accuracy": reuse_math_from["gsm8k_acc"], "median_tpot_ms": reuse_math_from["gsm8k_tpot_ms"]}
            m500 = {"accuracy": reuse_math_from["math500_acc"]}
        else:
            gsm = eval_gsm8k(model, tok, data_dir / "eval_gsm8k_test.json", n_samples=args.gsm8k_n, num_loops=num_loops)
            m500 = eval_math500(model, tok, data_dir / "eval_math500.json", n_samples=args.math_n, num_loops=num_loops)
        msq = eval_musique_eviction(
            model, tok, data_dir / "eval_musique_dev.json",
            n_samples=args.musique_n, num_loops=num_loops, t_keep=t_keep_evict,
            use_subdag=use_subdag, avx2_index=(avx_index if use_avx2 else None),
        )
        row = {
            "variant": label,
            "num_loops": int(num_loops),
            "t_keep": int(t_keep_evict),
            "use_subdag": bool(use_subdag),
            "wt2_fullkv_ppl": float(wt2_full["ppl"]),
            "wt2_evicted_ppl": float(wt2_ev["ppl"]),
            "wt2_post_evict_ppl": float(wt2_ev["post_evict_ppl"]),
            "gsm8k_acc": float(gsm["accuracy"]),
            "math500_acc": float(m500["accuracy"]),
            "musique_em": float(msq["em"]),
            "musique_f1": float(msq["f1"]),
            "musique_ans_nll": float(msq["answer_nll"]),
            "musique_ans_ppl": float(msq["answer_ppl"]),
            "ptr_parent_recall4": float(msq["ptr_parent_recall4"]),
            "ptr_child_recall4": float(msq["ptr_child_recall4"]),
            "gsm8k_tpot_ms": float(gsm["median_tpot_ms"]),
        }
        print(json.dumps(row, indent=2))
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return row

    if args.mode == "baseline":
        r_full = _run_variant("Stock_Qwen35_2B_R1_FullKV", None, 1, 8192, False)
        comparison_rows.append(r_full)
        comparison_rows.append(_run_variant("Stock_Qwen35_2B_R1_Evicted1024", None, 1, 1024, False, reuse_math_from=r_full))
    elif args.mode == "stage_a":
        assert args.stage_a_ckpt
        comparison_rows.append(_run_variant("StageA_HL2C_R2_SharedKV", Path(args.stage_a_ckpt), 2, 1024, False))
    else:
        if args.reuse_baseline_json and Path(args.reuse_baseline_json).exists():
            prior = json.loads(Path(args.reuse_baseline_json).read_text(encoding="utf-8"))
            comparison_rows.extend(prior.get("comparison", []))
            print("Reused Stock baseline rows from", args.reuse_baseline_json)
        else:
            r_full = _run_variant("Stock_Qwen35_2B_R1_FullKV", None, 1, 8192, False)
            comparison_rows.append(r_full)
            comparison_rows.append(_run_variant("Stock_Qwen35_2B_R1_Evicted1024", None, 1, 1024, False, reuse_math_from=r_full))
        if args.stage_a_ckpt:
            comparison_rows.append(_run_variant("StageA_HL2C_R2_SharedKV", Path(args.stage_a_ckpt), 2, 1024, False))
        if args.stage_b_ckpt:
            r_sb_doc = _run_variant("StageB_HL2C_R2_SubDAG_DocMem", Path(args.stage_b_ckpt), 2, 1024, True, use_avx2=False)
            comparison_rows.append(r_sb_doc)
            if avx_index is not None:
                comparison_rows.append(_run_variant("StageB_HL2C_R2_SubDAG_AVX2Live", Path(args.stage_b_ckpt), 2, 1024, True, use_avx2=True, reuse_math_from=r_sb_doc))

            # Verify Gate D(i) bit-exact R=1 kill-switch + UntiedInt8Linear lm_head on REAL Qwen3.5-2B + Stage B ckpt
            m_stock, tok, load_stats = load_model_and_tokenizer(model_dir, adapter_ckpt=None, device=dev, enable_coda_lora=args.enable_coda_lora)
            m_sb, _, _ = load_model_and_tokenizer(model_dir, adapter_ckpt=Path(args.stage_b_ckpt), device=dev, enable_coda_lora=args.enable_coda_lora)
            wt2_docs = [json.loads(l)["text"] for l in (data_dir / "val_wikitext2_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            probe_ids = tok.encode(wt2_docs[0], truncation=True, max_length=256, return_tensors="pt").to(dev)
            with torch.no_grad():
                out_stock = m_stock(probe_ids, num_loops=1, subdag_buffer=None)
                out_kill = m_sb(probe_ids, num_loops=1, subdag_buffer=None)
                kill_diff = float((out_stock.logits - out_kill.logits).abs().max().item())
                int8_res = measure_untied_int8_lm_head_delta_ppl(out_stock.h23[:, :-1, :], probe_ids[:, 1:], m_stock.backbone.lm_head)
            extra_diagnostics["load_stats"] = load_stats
            extra_diagnostics["gate_d_r1_killswitch_max_diff"] = kill_diff
            extra_diagnostics["real_untied_int8_lm_head"] = int8_res
            print("Real Gate D(i) R=1 killswitch max_diff:", kill_diff)
            print("Real UntiedInt8Linear lm_head check:", int8_res)

            if args.run_scaling:
                extra_diagnostics["scaling_rows"] = benchmark_long_context_scaling(m_sb, avx2_index=avx_index)
            del m_stock, m_sb
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    if avx_index is not None:
        avx_index.close()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"comparison": comparison_rows, "diagnostics": extra_diagnostics}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved full evaluation report to {out_path}")

    try:
        import qualia  # type: ignore[import-not-found]
        tbl_name = "hl2c-model-comparison" if args.mode == "full_compare" else f"hl2c-eval-{args.mode}"
        tbl = qualia.table(tbl_name, title="Model evaluation comparison on held-out benchmarks", replace_own=True)
        receipt = await tbl.write(comparison_rows, row_ids=[r["variant"] for r in comparison_rows])
        print("Recorded comparison table to Qualia:", receipt)
        if "scaling_rows" in extra_diagnostics:
            s_tbl = qualia.table("hl2c-context-scaling", title="Long-context KV+State memory and decode latency scaling", replace_own=True)
            s_rows = extra_diagnostics["scaling_rows"]
            s_rec = await s_tbl.write(s_rows, row_ids=[f"{r['variant']}_{r['context_len']}" for r in s_rows])
            print("Recorded scaling table to Qualia:", s_rec)
    except Exception as exc:
        print(f"Skipping Qualia table write: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
