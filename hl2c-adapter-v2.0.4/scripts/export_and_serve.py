"""Model Export & Reference OpenAI-Compatible Serving API for H-L2C-Adapter v2.0.4.

Exports standalone FP16 adapter weights (~25.07 MB at 12.54M scale), LSH weights (~1.05 MB),
and BUG-04 quantization manifest, and serves a reference thread-safe HTTP JSON API:
  - GET  /health               -> service status, AVX2 flag, corpus size, M_DAG slots
  - POST /v1/chat/completions  -> supports num_loops (1=exact stock kill-switch, 2=SubDAG-Loop),
                                  temperature, top_p, max_tokens, and periodic boundary eviction/prefetch
  - POST /v1/memory/upsert     -> dynamically pre-compresses and indexes new document chunks into live AVX2 index
  - POST /v1/memory/stats      -> active AVX2 index size and steady/boundary step counters

Note: Uses Python stdlib ThreadingHTTPServer as a zero-dependency reference server; for high-QPS
multi-user production serving, wrap the exported artifacts in a continuous-batching CUDA-graph engine.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.backbone_pt import HybridKVCache, UntiedInt8Linear
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_adapter.lossless_page_router import EvictedPageStore, SubDAGLosslessPageRouter
from hl2c_adapter.runtime.lsh_bridge import AVX2SubDAGIndex
from hl2c_adapter.runtime.t4_runner import T4SubDAGRunner, build_v204_quantization_plan
from hl2c_adapter.subdag_memory import SubDAGBuffer, build_two_tier_tree_zero_flops


def export_production_artifacts(
    model: SubDAGLoopModel,
    export_dir: Path,
    use_untied_int8_lm_head: bool = True,
) -> Dict[str, Any]:
    """Export standalone FP16 adapter weights (~25.07 MB), LSH projection (~1.05 MB), and quant manifest."""
    export_dir.mkdir(parents=True, exist_ok=True)
    adapter_fp16 = {
        k: v.detach().cpu().half()
        for k, v in model.state_dict().items()
        if not k.startswith("backbone.") and not k.startswith("lsh.")
    }
    adapter_path = export_dir / "adapter_v204_fp16.pt"
    torch.save(adapter_fp16, adapter_path)

    lsh_path = export_dir / "lsh_weights_fp16.pt"
    torch.save({"weight": model.lsh.weight.detach().cpu().half()}, lsh_path)

    plan = build_v204_quantization_plan(model, use_untied_int8_lm_head=use_untied_int8_lm_head)
    quant_path = export_dir / "quant_manifest.json"
    quant_path.write_text(json.dumps([e.__dict__ for e in plan], indent=2), encoding="utf-8")

    manifest = {
        "format": "hl2c-adapter-v2.0.4",
        "trainable_params": model.count_trainable_parameters(),
        "adapter_fp16_mb": round(adapter_path.stat().st_size / 1e6, 3),
        "lsh_fp16_mb": round(lsh_path.stat().st_size / 1e6, 3),
        "mdag_slots": model.adapter_cfg.mdag_slots,
        "precompress_static": model.adapter_cfg.precompress_static,
        "keep_in_proj_ab_fp16": model.adapter_cfg.keep_in_proj_ab_fp16,
        "files": {
            "adapter": str(adapter_path),
            "lsh": str(lsh_path),
            "quant_manifest": str(quant_path),
        },
    }
    (export_dir / "release_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _sample_next_token(logits: torch.Tensor, temperature: float = 0.0, top_p: float = 1.0) -> int:
    if temperature <= 1e-6:
        return int(logits.argmax().item())
    scaled = logits.float() / float(temperature)
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        keep = cum_probs <= top_p
        keep[0] = True
        filtered = sorted_probs * keep.float()
        filtered = filtered / filtered.sum().clamp(min=1e-12)
        choice = torch.multinomial(filtered, num_samples=1)
        return int(sorted_idx[choice].item())
    return int(torch.multinomial(probs, num_samples=1).item())


class HL2CServingEngine:
    """Thread-safe production serving engine wrapping SubDAGLoopModel + compiled C++ AVX2 index + WAL."""

    def __init__(
        self,
        model: SubDAGLoopModel,
        avx2_index: Optional[AVX2SubDAGIndex],
        corpus_arrays: Optional[Dict[str, np.ndarray]] = None,
        tokenizer: Any = None,
        device: Optional[torch.device] = None,
        eos_token_id: Optional[int] = None,
        wal_path: Optional[Path] = None,
        page_store: Optional[EvictedPageStore] = None,
    ) -> None:
        self.model = model.eval()
        self.avx2_index = avx2_index
        self.corpus_arrays = corpus_arrays
        self.tokenizer = tokenizer
        self.device = device or next(model.parameters()).device
        self.eos_token_id = eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", None)
        self.runner = T4SubDAGRunner(model=self.model, avx2_index=avx2_index)
        self.page_store = page_store if page_store is not None else EvictedPageStore()
        self.page_router = (
            SubDAGLosslessPageRouter(self.model, self.tokenizer, self.page_store)
            if self.tokenizer is not None
            else None
        )
        self._lock = threading.Lock()
        self.wal_path = Path(wal_path) if wal_path is not None else None
        if self.wal_path is not None and self.wal_path.exists():
            self._replay_wal()

    def _replay_wal(self) -> None:
        assert self.wal_path is not None
        docs: List[str] = []
        for line in self.wal_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                docs.extend(str(d) for d in rec.get("documents", []))
            except json.JSONDecodeError:
                continue
        if docs:
            self.upsert_documents(docs, _persist_wal=False)

    def _format_messages(self, messages: List[Dict[str, Any]], fallback_prompt: str = "Hello") -> str:
        if not messages:
            return fallback_prompt
        if self.tokenizer is not None and hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                )
            except Exception:
                try:
                    return str(self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
                except Exception:
                    pass
        return "\n".join(str(m.get("content", "")) for m in messages) or fallback_prompt

    def _encode(self, prompt: str) -> torch.Tensor:
        if self.tokenizer is not None:
            return self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        b = [max(1, byte % self.model.text_cfg.vocab_size) for byte in prompt.encode("utf-8")[:64]] or [1]
        return torch.tensor([b], dtype=torch.long, device=self.device)

    def _decode(self, token_ids: List[int]) -> str:
        if self.tokenizer is not None:
            return str(self.tokenizer.decode(token_ids, skip_special_tokens=True))
        return f"[synthetic_tokens:{token_ids}]"

    @torch.no_grad()
    def upsert_documents(self, texts: List[str], _persist_wal: bool = True) -> Dict[str, Any]:
        """Dynamically extract Layer #11 features, pre-compress to 768-dim, append to live AVX2 index + WAL."""
        if not texts:
            return {"added_parents": 0, "total_parents": self.avx2_index.n_parents if self.avx2_index else 0}
        with self._lock:
            h11_rows = []
            for txt in texts:
                ids = self._encode(txt)
                h11, _, _, _ = self.model.forward_prelude(ids, cache=None)
                h11_rows.append(h11.mean(dim=1).squeeze(0).float())
            h11_t = torch.stack(h11_rows, dim=0)
            comp_t = self.model.compressor.compress_static(h11_t).float().cpu()

            gid_base = 500000 + (self.avx2_index.n_parents * 10 if self.avx2_index else 0)
            parents, children = build_two_tier_tree_zero_flops(
                comp_t, h11_t.cpu(), self.model.lsh, max_children_per_parent=self.model.adapter_cfg.max_children_per_parent, gid_offset=gid_base
            )
            mc = self.model.adapter_cfg.max_children_per_parent
            d_dag = self.model.adapter_cfg.d_dag
            child_map = {c.global_id: c for c in children}

            new_p_bits = np.stack([p.lsh_bits for p in parents], axis=0).astype(np.uint64)
            new_p_vecs = np.stack([p.vec_768.numpy() for p in parents], axis=0).astype(np.float16)
            new_p_gids = np.array([p.global_id for p in parents], dtype=np.int64)
            new_c_vecs = np.zeros((len(parents), mc, d_dag), dtype=np.float16)
            new_c_gids = np.full((len(parents), mc), -1, dtype=np.int64)
            for i, p in enumerate(parents):
                for k, cg in enumerate(p.child_gids[:mc]):
                    new_c_gids[i, k] = cg
                    new_c_vecs[i, k] = child_map[cg].vec_768.numpy().astype(np.float16)
                    txt_idx = i * mc + k
                    if txt_idx < len(texts):
                        tok_list = self.tokenizer.encode(texts[txt_idx]) if self.tokenizer is not None else []
                        self.page_store.add_page(
                            child_gid=int(cg),
                            parent_gid=int(p.global_id),
                            text=texts[txt_idx],
                            token_ids=tok_list,
                            doc_order=len(self.page_store.pages),
                        )
            self.page_store.finalize_index()

            if self.corpus_arrays is None:
                self.corpus_arrays = {
                    "parent_bits": new_p_bits,
                    "parent_vecs": new_p_vecs,
                    "parent_gids": new_p_gids,
                    "child_vecs": new_c_vecs,
                    "child_gids": new_c_gids,
                }
            else:
                self.corpus_arrays = {
                    "parent_bits": np.concatenate([self.corpus_arrays["parent_bits"], new_p_bits], axis=0),
                    "parent_vecs": np.concatenate([self.corpus_arrays["parent_vecs"], new_p_vecs], axis=0),
                    "parent_gids": np.concatenate([self.corpus_arrays["parent_gids"], new_p_gids], axis=0),
                    "child_vecs": np.concatenate([self.corpus_arrays["child_vecs"], new_c_vecs], axis=0),
                    "child_gids": np.concatenate([self.corpus_arrays["child_gids"], new_c_gids], axis=0),
                }

            if self.avx2_index is None:
                self.avx2_index = AVX2SubDAGIndex(d_dag=d_dag, max_children=mc)
                self.runner.avx2_index = self.avx2_index
            self.avx2_index.build(
                self.corpus_arrays["parent_bits"],
                self.corpus_arrays["parent_vecs"],
                self.corpus_arrays["parent_gids"],
                self.corpus_arrays["child_vecs"],
                self.corpus_arrays["child_gids"],
            )
            if _persist_wal and self.wal_path is not None:
                self.wal_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.wal_path, "a", encoding="utf-8") as wf:
                    wf.write(json.dumps({"ts": time.time(), "documents": texts}) + "\n")
            return {"added_parents": len(parents), "total_parents": self.avx2_index.n_parents, "wal_persisted": bool(_persist_wal and self.wal_path is not None)}

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 8,
        num_loops: int = 2,
        use_external_memory: bool = True,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: Optional[List[str]] = None,
        memory_mode: str = "vector",
        routing_mode: str = "hybrid_2hop",
        top_k_pages: int = 4,
        query_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        max_new_tokens = max(1, min(int(max_new_tokens), 2048))
        num_loops = max(1, min(int(num_loops), 3))
        routing_ms = 0.0
        recalled_page_gids: List[int] = []
        active_mode = memory_mode
        with self._lock:
            use_lossless = bool(
                memory_mode == "lossless_page"
                and use_external_memory
                and num_loops >= 2
                and self.page_router is not None
                and len(self.page_store.pages) > 0
                and self.avx2_index is not None
                and self.avx2_index.n_parents > 0
                and self.corpus_arrays is not None
            )
            prefetch_us = 0.0
            if use_lossless:
                q_str = query_text if query_text else prompt
                q_ids = self._encode(q_str)[:, -256:]
                h11_q, _, _, _ = self.model.forward_prelude(q_ids, cache=None)
                t_pf0 = time.perf_counter()
                q_bits = self.model.lsh.hash_bits_packed(h11_q.mean(dim=1))
                _, _, p_gids_arr, _, _, _ = self.avx2_index.query_and_gather_1phase(q_bits, k=15, use_multi_index=False)
                avx2_gids = [int(g) for g in p_gids_arr[0] if int(g) >= 0]
                sel_pgids = self.page_store.hybrid_select_parents(q_str, avx2_gids, top_m=15)
                prefetch_us = (time.perf_counter() - t_pf0) * 1e6

                # Populate GPU M_DAG with the selected 15 parents & 60 children
                pgid_to_row = {int(g): idx for idx, g in enumerate(self.corpus_arrays["parent_gids"])}
                rows = [pgid_to_row[g] for g in sel_pgids if g in pgid_to_row][: self.model.adapter_cfg.num_static_parents]
                subdag_route_buf = SubDAGBuffer(self.model.adapter_cfg, batch_size=1, device=self.device, dtype=next(self.model.parameters()).dtype)
                if rows:
                    pv = torch.from_numpy(self.corpus_arrays["parent_vecs"][rows].astype(np.float32)).to(self.device)
                    pg = [int(self.corpus_arrays["parent_gids"][r]) for r in rows]
                    cv = torch.from_numpy(self.corpus_arrays["child_vecs"][rows].astype(np.float32)).to(self.device)
                    cg = [[int(x) for x in self.corpus_arrays["child_gids"][r]] for r in rows]
                    subdag_route_buf.load_static_subgraph_1phase(0, pv, pg, cv, cg)
                if routing_mode == "hybrid_2hop" and top_k_pages >= 2:
                    # True 2-hop bridge expansion over the full external corpus (O(1) M_DAG=15 parents per hop)
                    k1 = max(1, top_k_pages // 2)
                    k2 = top_k_pages - k1
                    rr1 = self.page_router.route_pages(
                        q_str, subdag_route_buf, mode="hybrid_2hop", top_k_total=k1, t_keep=self.model.adapter_cfg.t_keep
                    )
                    hop1_gids = list(rr1.selected_child_gids[:k1])
                    bridge_txt = " ".join(self.page_store.pages[g].text for g in hop1_gids if g in self.page_store.pages)
                    q2_str = q_str + " " + bridge_txt
                    q2_ids = self._encode(q2_str)[:, -256:]
                    h11_q2, _, _, _ = self.model.forward_prelude(q2_ids, cache=None)
                    q2_bits = self.model.lsh.hash_bits_packed(h11_q2.mean(dim=1))
                    _, _, p_gids_arr2, _, _, _ = self.avx2_index.query_and_gather_1phase(q2_bits, k=15, use_multi_index=False)
                    avx2_gids2 = [int(g) for g in p_gids_arr2[0] if int(g) >= 0]
                    sel_pgids2 = self.page_store.hybrid_select_parents(q2_str, avx2_gids2, top_m=15)
                    rows2 = [pgid_to_row[g] for g in sel_pgids2 if g in pgid_to_row][: self.model.adapter_cfg.num_static_parents]
                    subdag_route_buf2 = SubDAGBuffer(self.model.adapter_cfg, batch_size=1, device=self.device, dtype=next(self.model.parameters()).dtype)
                    if rows2:
                        pv2 = torch.from_numpy(self.corpus_arrays["parent_vecs"][rows2].astype(np.float32)).to(self.device)
                        pg2 = [int(self.corpus_arrays["parent_gids"][r]) for r in rows2]
                        cv2 = torch.from_numpy(self.corpus_arrays["child_vecs"][rows2].astype(np.float32)).to(self.device)
                        cg2 = [[int(x) for x in self.corpus_arrays["child_gids"][r]] for r in rows2]
                        subdag_route_buf2.load_static_subgraph_1phase(0, pv2, pg2, cv2, cg2)
                    t_r2 = time.perf_counter()
                    _, c_scores2 = self.page_router._score_mdag_slots(q2_ids, subdag_route_buf2, t_keep=self.model.adapter_cfg.t_keep)
                    hop2_gids = self.page_router._fuse_neural_and_bm25(
                        c_scores2, q2_str, exclude_gids=set(hop1_gids), top_k=k2, use_bm25=True
                    )
                    routing_ms = rr1.routing_ms + (time.perf_counter() - t_r2) * 1000.0
                    recalled_page_gids = hop1_gids + hop2_gids
                else:
                    rr = self.page_router.route_pages(
                        q_str,
                        subdag_route_buf,
                        mode=routing_mode,
                        top_k_total=top_k_pages,
                        t_keep=self.model.adapter_cfg.t_keep,
                    )
                    routing_ms = rr.routing_ms
                    recalled_page_gids = list(rr.selected_child_gids)
                input_ids, _, _ = self.page_router.build_bounded_o1_prompt(
                    selected_child_gids=recalled_page_gids,
                    question_text=q_str,
                    instruction_prefix="Use the retrieved context passages below to answer concisely and accurately.",
                    t_keep=self.model.adapter_cfg.t_keep,
                    max_recall_tokens=min(640, self.model.adapter_cfg.t_keep // 2),
                    format_chat_fn=lambda tok, content: self._format_messages([{"role": "user", "content": content}], fallback_prompt=content),
                )
                prompt_tokens = int(input_ids.shape[1])
                cache = HybridKVCache(
                    self.model.text_cfg,
                    n_sink=self.model.adapter_cfg.n_sink,
                    t_keep=self.model.adapter_cfg.t_keep,
                )
                # Zero residual drift: decode on lossless recalled tokens with subdag_buffer=None
                active_mem = False
                subdag_buf = None
            else:
                input_ids = self._encode(prompt)
                prompt_tokens = int(input_ids.shape[1])
                cache = HybridKVCache(
                    self.model.text_cfg,
                    n_sink=self.model.adapter_cfg.n_sink,
                    t_keep=self.model.adapter_cfg.t_keep,
                )
                active_mem = bool(use_external_memory and memory_mode != "off" and self.avx2_index is not None and self.avx2_index.n_parents > 0)
                subdag_buf = SubDAGBuffer(self.model.adapter_cfg, batch_size=1, device=self.device) if active_mem else None

            # Chunked prefill for long prompts (> w_chunk) so eviction & session gists stay O(1)
            w_chunk = self.model.adapter_cfg.w_chunk
            out = None
            for p_start in range(0, prompt_tokens, w_chunk):
                p_end = min(p_start + w_chunk, prompt_tokens)
                chunk_ids = input_ids[:, p_start:p_end]
                h11, cos, sin, cache = self.model.forward_prelude(chunk_ids, cache=cache)
                if subdag_buf is not None:
                    prefetch_us = self.runner.prefetch_boundary_1phase(h11.mean(dim=1), subdag_buf)
                out = self.model.forward_core_and_coda(
                    h11, cos, sin, cache, subdag_buffer=subdag_buf, num_loops=num_loops
                )
                evicted = cache.evict_full_kv_if_needed(w_chunk)
                if evicted > 0 and subdag_buf is not None:
                    sess_gist = self.model.compressor.compress_session(out.h23[:, -1, :])
                    subdag_buf.push_session_gist(0, sess_gist[0], gid=cache.total_seen_tokens, parent_gid=-1)

            assert out is not None
            t_prefill = time.perf_counter()
            generated: List[int] = []
            finish_reason = "length"
            next_tok = _sample_next_token(out.logits[0, -1], temperature=temperature, top_p=top_p)
            if self.eos_token_id is not None and next_tok == self.eos_token_id:
                finish_reason = "stop"
            else:
                generated.append(next_tok)
                for _ in range(1, max_new_tokens):
                    tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
                    is_boundary = bool(active_mem and (cache.total_seen_tokens % w_chunk == 0))
                    step_out = self.runner.step(
                        tok_t,
                        cache=cache,
                        subdag_buffer=subdag_buf,
                        num_loops=num_loops,
                        is_boundary_step=is_boundary,
                    )
                    next_tok = _sample_next_token(step_out.logits[0, -1], temperature=temperature, top_p=top_p)
                    if self.eos_token_id is not None and next_tok == self.eos_token_id:
                        finish_reason = "stop"
                        break
                    generated.append(next_tok)
                    if stop:
                        cur_text = self._decode(generated)
                        if any(s in cur_text for s in stop):
                            finish_reason = "stop"
                            break

        t_end = time.perf_counter()
        text_out = self._decode(generated)
        if stop:
            for s in stop:
                if s in text_out:
                    text_out = text_out.split(s)[0]
                    break
        elapsed_ms = (t_end - t0) * 1000.0
        ttft_ms = (t_prefill - t0) * 1000.0
        decode_toks = max(1, len(generated) - 1)
        tpot_ms = ((t_end - t_prefill) * 1000.0 / decode_toks) if len(generated) > 1 else 0.0
        return {
            "text": text_out,
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": len(generated),
            "num_loops": num_loops,
            "external_memory_active": bool(subdag_buf is not None or use_lossless),
            "memory_mode": "lossless_page" if use_lossless else ("vector" if subdag_buf is not None else "off"),
            "routing_ms": round(routing_ms, 2),
            "recalled_pages": len(recalled_page_gids),
            "prefetch_us": round(prefetch_us, 1),
            "ttft_ms": round(ttft_ms, 2),
            "tpot_ms": round(tpot_ms, 2),
            "latency_ms": round(elapsed_ms, 2),
            "cache_bytes": cache.clone_state_summary()["total_bytes"],
            "evicted_tokens": cache.total_evicted_tokens,
        }


def create_http_server(engine: HL2CServingEngine, host: str, port: int) -> ThreadingHTTPServer:
    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "version": "2.0.4",
                        "hardware_avx2": bool(engine.avx2_index and engine.avx2_index.hardware_avx2),
                        "corpus_parents": engine.avx2_index.n_parents if engine.avx2_index else 0,
                        "mdag_slots": engine.model.adapter_cfg.mdag_slots,
                        "wal_enabled": engine.wal_path is not None,
                    },
                )
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": "qwen3.5-2b-hl2c-v2.0.4",
                                "object": "model",
                                "owned_by": "hl2c-adapter",
                                "trainable_params": engine.model.count_trainable_parameters(),
                            }
                        ],
                    },
                )
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
                if not isinstance(req, dict):
                    self._send_json(400, {"error": "invalid_json_object"})
                    return
            except Exception as exc:
                self._send_json(400, {"error": "malformed_json", "detail": str(exc)})
                return

            try:
                if self.path == "/v1/chat/completions":
                    messages = req.get("messages", [])
                    prompt = engine._format_messages(messages, fallback_prompt=str(req.get("prompt", "Hello")))
                    stop_arg = req.get("stop")
                    stop_list = [stop_arg] if isinstance(stop_arg, str) else (list(stop_arg) if isinstance(stop_arg, list) else None)
                    user_q = next((str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "user"), str(req.get("prompt", "")))
                    res = engine.generate(
                        prompt=prompt,
                        max_new_tokens=int(req.get("max_tokens", 8)),
                        num_loops=int(req.get("num_loops", 2)),
                        use_external_memory=bool(req.get("use_external_memory", True)),
                        temperature=float(req.get("temperature", 0.0)),
                        top_p=float(req.get("top_p", 1.0)),
                        stop=stop_list,
                        memory_mode=str(req.get("memory_mode", "lossless_page" if len(engine.page_store.pages) > 0 else "vector")),
                        routing_mode=str(req.get("routing_mode", "hybrid_2hop")),
                        top_k_pages=int(req.get("top_k_pages", 4)),
                        query_text=user_q,
                    )
                    self._send_json(
                        200,
                        {
                            "id": f"hl2c-{int(time.time()*1000)}",
                            "object": "chat.completion",
                            "model": "qwen3.5-2b-hl2c-v2.0.4",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": res["text"]}, "finish_reason": res["finish_reason"]}],
                            "usage": {
                                "prompt_tokens": res["prompt_tokens"],
                                "completion_tokens": res["generated_tokens"],
                                "total_tokens": res["prompt_tokens"] + res["generated_tokens"],
                            },
                            "hl2c_metrics": res,
                        },
                    )
                elif self.path == "/v1/memory/upsert":
                    texts = [str(t) for t in req.get("documents", [])]
                    res = engine.upsert_documents(texts)
                    self._send_json(200, res)
                elif self.path == "/v1/memory/stats":
                    self._send_json(
                        200,
                        {
                            "corpus_parents": engine.avx2_index.n_parents if engine.avx2_index else 0,
                            "mdag_slots": engine.model.adapter_cfg.mdag_slots,
                            "steady_steps": engine.runner.steady_steps,
                            "boundary_steps": engine.runner.boundary_steps,
                            "last_prefetch_us": round(engine.runner.last_prefetch_us, 1),
                        },
                    )
                else:
                    self._send_json(404, {"error": "not_found"})
            except Exception as exc:
                self._send_json(500, {"error": "internal_error", "detail": str(exc)})

    return ThreadingHTTPServer((host, port), _Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="H-L2C-Adapter v2.0.4 Exporter & Reference OpenAI-Compatible API Server")
    parser.add_argument("--mode", choices=["synthetic", "hf"], default="synthetic")
    parser.add_argument("--model-dir", type=str, default=None)
    parser.add_argument("--adapter-ckpt", type=str, default=None)
    parser.add_argument("--corpus-dir", type=str, default=None)
    parser.add_argument("--export-dir", type=str, default="artifacts/production_export")
    parser.add_argument("--wal-path", type=str, default=None, help="Write-ahead log path for persisting live /v1/memory/upsert calls")
    parser.add_argument("--int8-lm-head", action="store_true", help="Serve with UntiedInt8Linear lm_head (Day-1 verified)")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = None
    if args.mode == "synthetic":
        tc = Qwen35TextConfig.tiny_24l()
        ac = HL2CAdapterConfig.tiny_24l(mdag_slots=128)
        model = SubDAGLoopModel(tc, ac).to(device).eval()
    else:
        if not args.model_dir:
            raise ValueError("--model-dir is required in --mode hf")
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
        # Bug fix: prefer BF16 on sm_80+ GPUs to avoid FP16 dynamic-range overflow on Qwen3.5-2B
        if device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        model = model.to(device=device, dtype=dtype).eval()
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    if args.adapter_ckpt:
        ckpt = torch.load(args.adapter_ckpt, map_location=device, weights_only=False)
        sd = ckpt.get("adapter_state_dict", ckpt)
        model.load_state_dict(sd, strict=False)

    avx_index = None
    corpus_arrays = None
    if args.corpus_dir:
        cdir = Path(args.corpus_dir)
        npz = np.load(cdir / "corpus_index.npz")
        corpus_arrays = {k: npz[k] for k in ("parent_bits", "parent_vecs", "parent_gids", "child_vecs", "child_gids")}
        lsh_sd = torch.load(cdir / "lsh_weights_fp16.pt", map_location=device, weights_only=False)
        model.lsh.weight.copy_(lsh_sd["weight"].to(model.lsh.weight.dtype))
        avx_index = AVX2SubDAGIndex(d_dag=ac.d_dag, max_children=ac.max_children_per_parent)
        avx_index.build(
            corpus_arrays["parent_bits"],
            corpus_arrays["parent_vecs"],
            corpus_arrays["parent_gids"],
            corpus_arrays["child_vecs"],
            corpus_arrays["child_gids"],
        )

    export_manifest = export_production_artifacts(model, Path(args.export_dir))

    if args.int8_lm_head:
        model.backbone.lm_head = UntiedInt8Linear.from_linear(model.backbone.lm_head)  # type: ignore[assignment]

    wal_path = Path(args.wal_path) if args.wal_path else (Path(args.export_dir) / "upserts_wal.jsonl")
    engine = HL2CServingEngine(
        model, avx_index, corpus_arrays=corpus_arrays, tokenizer=tokenizer, device=device, wal_path=wal_path
    )

    if args.smoke_test:
        server = create_http_server(engine, "127.0.0.1", 0)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
                health = json.loads(r.read().decode("utf-8"))
            req_up = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/memory/upsert",
                data=json.dumps({"documents": ["Doc A policy", "Doc B SLA", "Doc C clause", "Doc D audit"]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_up) as r:
                upsert_res = json.loads(r.read().decode("utf-8"))
            req_r2 = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({"messages": [{"role": "user", "content": "Test SubDAG-Loop"}], "num_loops": 2, "max_tokens": 10}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_r2) as r:
                resp_r2 = json.loads(r.read().decode("utf-8"))
            req_r1 = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({"messages": [{"role": "user", "content": "Stock kill-switch"}], "num_loops": 1, "use_external_memory": False, "max_tokens": 4}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_r1) as r:
                resp_r1 = json.loads(r.read().decode("utf-8"))
            print(json.dumps({
                "export_manifest": export_manifest,
                "health": health,
                "upsert": upsert_res,
                "r2_metrics": resp_r2["hl2c_metrics"],
                "r1_metrics": resp_r1["hl2c_metrics"],
            }, indent=2))
            assert health["status"] == "ok" and upsert_res["added_parents"] >= 1 and resp_r2["hl2c_metrics"]["generated_tokens"] == 10
        finally:
            server.shutdown()
            server.server_close()
            if engine.avx2_index is not None:
                engine.avx2_index.close()
        return

    server = create_http_server(engine, args.host, args.port)
    print(f"H-L2C-Adapter v2.0.4 API server listening on http://{args.host}:{args.port} (export: {args.export_dir})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if engine.avx2_index is not None:
            engine.avx2_index.close()


if __name__ == "__main__":
    main()
