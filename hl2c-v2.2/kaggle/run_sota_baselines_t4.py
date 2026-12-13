"""Standalone GPU Benchmark Runner for SnapKV, H2O, Quest, and ArkVale on Qwen/Qwen3.5-2B.

Hardware supported:
  - NVIDIA Tesla T4 (sm_75, 15 GiB, native torch.float16) — e.g. Kaggle GPU T4 x2
  - NVIDIA L4 / RTX 3090 / RTX 4090 (sm_80..sm_89, 24 GiB, native torch.bfloat16)
  - NVIDIA A100 / H100 (sm_80 / sm_90, 80 GiB, native torch.bfloat16)

Why Quest and ArkVale share accuracy runs:
  Quest (offload_to_cpu=False) and ArkVale (offload_to_cpu=True) use the exact same
  bounding-box (k_min, k_max) page selector over Qwen3.5's 6 Full-Attention layers
  and produce bit-identical greedy tokens (verified in tests/test_baselines_kv_cpu.py).
  - Accuracy tasks (musique, ruler) run: snapkv, h2o, quest (shared with arkvale).
  - Systems task (systems) runs ALL FOUR: snapkv, h2o, quest (O(N) GPU HBM), arkvale (O(1) GPU HBM + CPU offload).

Example dual-GPU Kaggle T4 x2 launch (~35-45 min total):
  CUDA_VISIBLE_DEVICES=0 python3 hl2c-v2.2/kaggle/run_sota_baselines_t4.py \\
      --work-dir /kaggle/working/hl2c --out-dir /kaggle/working/sota_baselines_t4 --tasks systems,ruler &
  CUDA_VISIBLE_DEVICES=1 python3 hl2c-v2.2/kaggle/run_sota_baselines_t4.py \\
      --work-dir /kaggle/working/hl2c --out-dir /kaggle/working/sota_baselines_t4 --tasks musique &
  wait
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import torch
from tqdm import tqdm


def _setup_paths(work_dir: Path) -> None:
    for p in (work_dir / "hl2c-v2.2", work_dir / "hl2c-adapter-v2.0.4", work_dir / "hl2c-v2.2" / "kaggle"):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def _gpu_meta(dev: torch.device) -> Dict[str, Any]:
    if dev.type != "cuda":
        return {"device": "cpu", "name": "CPU", "sm": "cpu", "vram_mib": 0.0}
    p = torch.cuda.get_device_properties(dev)
    return {
        "device": str(dev),
        "name": p.name,
        "sm": f"sm_{p.major}{p.minor}",
        "vram_mib": round(p.total_memory / (1024 ** 2), 1),
    }


def _clean_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def run_systems_benchmark(
    model: Any,
    dev: torch.device,
    t_keep: int = 1024,
    page_size: int = 64,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Compare B=1 4K roofline + B=1..64 16K OOM cliff across SnapKV, H2O, Quest, ArkVale."""
    from hl2c_v22.baselines_kv import greedy_generate_baseline, make_baseline_cache

    modes = ["snapkv", "h2o", "quest", "arkvale"]
    b1_4k: List[Dict[str, Any]] = []
    prompt_len = 512 if smoke else 4096
    gen_steps = 4 if smoke else 16
    vocab = int(model.text_cfg.vocab_size)
    prompt_ids = torch.randint(10, min(vocab, 50000), (1, prompt_len), device=dev)

    for mode in tqdm(modes, desc="Systems-B1-4K"):
        _clean_cuda()
        _, meta = greedy_generate_baseline(
            model,
            prompt_ids,
            mode=mode,
            max_new_tokens=gen_steps,
            t_keep=min(t_keep, prompt_len // 2) if smoke else t_keep,
            n_sink=16,
            page_size=page_size,
            chunk_size=512,
        )
        meta["tok_s"] = round(1000.0 / max(1e-6, meta["decode_ms_per_tok"]), 2)
        b1_4k.append(meta)

    # Multi-batch 16K OOM cliff sweep (prefill 16K in chunks, then measure decode throughput & peak VRAM)
    batch_list = [1, 4] if smoke else [1, 8, 16, 24, 32, 48, 64]
    mb_ctx = 512 if smoke else 16384
    mb_tkeep = 256 if smoke else t_keep
    mb_rows: List[Dict[str, Any]] = []
    for mode in tqdm(modes, desc="Systems-MB16K"):
        for bsz in batch_list:
            _clean_cuda()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            row: Dict[str, Any] = {"mode": mode, "batch_size": bsz, "context_len": mb_ctx, "t_keep": mb_tkeep}
            try:
                cache = make_baseline_cache(mode=mode, config=model.text_cfg, t_keep=mb_tkeep, n_sink=16, page_size=page_size)
                # Chunked prefill (chunk_size=128 at high B to isolate KV vs activation memory fairly)
                c_sz = 128 if bsz >= 24 else 512
                for s in range(0, mb_ctx, c_sz):
                    tok_chunk = torch.randint(10, min(vocab, 50000), (bsz, min(c_sz, mb_ctx - s)), device=dev)
                    _ = model(tok_chunk, cache=cache, num_loops=1, compute_logits=False)
                    if mode == "h2o":
                        cache.evict_full_kv_if_needed(w_chunk=c_sz, t_keep_override=mb_tkeep)
                if mode == "snapkv":
                    cache.compress_after_prefill()
                elif mode in ("quest", "arkvale"):
                    cache.build_page_index()

                dec_tok = torch.randint(10, min(vocab, 50000), (bsz, 1), device=dev)
                # Warmup 2 steps, time 8 steps
                for _ in range(2):
                    _ = model(dec_tok, cache=cache, num_loops=1, compute_logits=True)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                n_steps = 3 if smoke else 8
                for _ in range(n_steps):
                    _ = model(dec_tok, cache=cache, num_loops=1, compute_logits=True)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                dt_ms = ((time.perf_counter() - t0) * 1000.0) / n_steps
                st = cache.clone_state_summary()
                row.update({
                    "oom": False,
                    "step_ms": round(dt_ms, 2),
                    "tok_s": round((bsz * 1000.0) / max(1e-6, dt_ms), 2),
                    "gpu_kv_mib": round(st["full_attn_kv_bytes"] / (1024 ** 2), 2),
                    "deltanet_mib": round(st["deltanet_state_bytes"] / (1024 ** 2), 2),
                    "cpu_offload_kv_mib": round(st.get("cpu_offload_kv_bytes", 0) / (1024 ** 2), 2),
                    "peak_vram_mib": round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 1) if dev.type == "cuda" else 0.0,
                })
                del cache
            except torch.cuda.OutOfMemoryError:
                row.update({"oom": True, "step_ms": None, "tok_s": 0.0})
                _clean_cuda()
                mb_rows.append(row)
                break
            mb_rows.append(row)
    return {"b1_4k": b1_4k, "multibatch_16k": mb_rows}


@torch.no_grad()
def run_musique_baselines(
    model: Any,
    tokenizer: Any,
    work_dir: Path,
    n_samples: int = 100,
    t_keep: int = 1024,
    page_size: int = 64,
) -> Dict[str, Any]:
    """Evaluate SnapKV, H2O, and Quest/ArkVale on MuSiQue Dev using exact worker_t4_cal prompts."""
    from hl2c_v22.baselines_kv import greedy_generate_baseline
    from hl2c_v22.subdag_v22 import CONCISE_1SHOT_INSTRUCTION
    from scripts.evaluate_full_suite import _qa_em_f1
    from worker_t4_cal import _bootstrap_ci_95, _format_chat_thinking, _wilson_ci_95

    dev = next(model.parameters()).device
    data_path = work_dir / "hl2c-adapter-v2.0.4" / "data" / "eval_musique_dev.json"
    recs = json.loads(data_path.read_text(encoding="utf-8"))[:n_samples]

    # Quest and ArkVale share identical greedy outputs (verified bit-exact)
    modes = ["snapkv", "h2o", "quest"]
    results: Dict[str, Any] = {}
    for mode in modes:
        ems: List[float] = []
        f1s: List[float] = []
        decode_ms_list: List[float] = []
        for rec in tqdm(recs, desc=f"MuSiQue-{mode}-n{n_samples}"):
            raw_paras = rec.get("paragraphs", [])[:60]
            chunks = [f"{p.get('title', '')}: {p.get('paragraph_text', '')}".strip() for p in raw_paras]
            supp = [i for i, p in enumerate(raw_paras) if p.get("is_supporting")]
            non_supp = [i for i in range(len(chunks)) if i not in set(supp)]
            ordered = [chunks[i] for i in supp + non_supp]
            prompt_str = _format_chat_thinking(
                tokenizer,
                f"{CONCISE_1SHOT_INSTRUCTION}\n\n" + "\n\n".join(ordered) + f"\n\nQuestion: {rec['question']}\nShort Answer:",
                enable_thinking=False,
            )
            ids = tokenizer.encode(prompt_str, return_tensors="pt").to(dev)
            gen_ids, meta = greedy_generate_baseline(
                model,
                ids,
                mode=mode,
                max_new_tokens=20,
                t_keep=t_keep,
                n_sink=16,
                page_size=page_size,
                chunk_size=512,
                eos_token_id=getattr(tokenizer, "eos_token_id", None),
            )
            pred_raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
            pred = pred_raw.split("\n\n")[0].split("\nQuestion:")[0].strip()
            pred = pred.splitlines()[0].strip() if pred else ""
            golds = [rec["answer"]] + list(rec.get("answer_aliases", []) or [])
            em, f1 = _qa_em_f1(pred, golds)
            ems.append(float(em))
            f1s.append(float(f1))
            decode_ms_list.append(float(meta["decode_ms_per_tok"]))
        n_ok = int(sum(1 for x in ems if x >= 0.5))
        results[mode] = {
            "variant": f"{mode.upper()}_Tkeep{t_keep}_R1" + ("_SharedWithArkVale" if mode == "quest" else ""),
            "n_samples": len(ems),
            "t_keep": t_keep,
            "em_pct": round(100.0 * n_ok / max(1, len(ems)), 2),
            "em_ci95_pct": list(_wilson_ci_95(n_ok, len(ems))),
            "f1_pct": round(100.0 * sum(f1s) / max(1, len(f1s)), 2),
            "f1_ci95_pct": list(_bootstrap_ci_95(f1s)),
            "avg_decode_ms_per_tok": round(sum(decode_ms_list) / max(1, len(decode_ms_list)), 3),
            "per_sample_em": [int(x >= 0.5) for x in ems],
        }
    return results


@torch.no_grad()
def run_ruler_baselines(
    model: Any,
    tokenizer: Any,
    lengths: List[int],
    n_per_task: int = 10,
    t_keep: int = 1024,
    page_size: int = 64,
) -> List[Dict[str, Any]]:
    """Evaluate SnapKV, H2O, and Quest/ArkVale on RULER-Core (NIAH_MK, VT, CWE, QA_MultiDoc)."""
    from hl2c_v22.baselines_kv import greedy_generate_baseline
    from ruler_core_synth import generate_ruler_core_suite, score_ruler_prediction
    from scripts.evaluate_full_suite import _qa_em_f1

    dev = next(model.parameters()).device
    suite = generate_ruler_core_suite(tokenizer, context_lengths=lengths, n_per_task=n_per_task, seed=42)
    rows: List[Dict[str, Any]] = []
    for mode in ("snapkv", "h2o", "quest"):
        for ctx_len in lengths:
            items = [it for it in suite if int(it["context_len"]) == int(ctx_len)]
            by_task: Dict[str, List[float]] = {}
            for it in tqdm(items, desc=f"RULER-{mode}-{ctx_len}"):
                ids = tokenizer.encode(it["prompt"], return_tensors="pt").to(dev)
                gen_ids, _ = greedy_generate_baseline(
                    model,
                    ids,
                    mode=mode,
                    max_new_tokens=24,
                    t_keep=t_keep,
                    n_sink=16,
                    page_size=page_size,
                    chunk_size=512,
                    eos_token_id=getattr(tokenizer, "eos_token_id", None),
                )
                pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                sc = float(score_ruler_prediction(it["task"], pred, it["gold"], qa_em_f1_fn=_qa_em_f1))
                by_task.setdefault(it["task"], []).append(sc)
            row: Dict[str, Any] = {
                "variant": f"{mode.upper()}_Tkeep{t_keep}_R1" + ("_SharedWithArkVale" if mode == "quest" else ""),
                "context_len": ctx_len,
                "n_per_task": n_per_task,
            }
            all_scores: List[float] = []
            for tname in ("NIAH_MK", "VT", "CWE", "QA_MultiDoc"):
                vals = by_task.get(tname, [])
                row[tname] = round(100.0 * sum(vals) / max(1, len(vals)), 2)
                all_scores.extend(vals)
            row["overall_pct"] = round(100.0 * sum(all_scores) / max(1, len(all_scores)), 2)
            rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Run SnapKV, H2O, Quest, and ArkVale baselines on Qwen/Qwen3.5-2B.")
    ap.add_argument("--work-dir", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out-dir", type=Path, default=Path("sota_baselines_results"))
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--tasks", type=str, default="systems,ruler,musique", help="Comma-separated: systems,ruler,musique")
    ap.add_argument("--t-keep", type=int, default=1024)
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--musique-n", type=int, default=100)
    ap.add_argument("--ruler-lengths", type=str, default="4096,8192,16384")
    ap.add_argument("--ruler-n-per-task", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="Fast ~2-minute smoke test with tiny sample counts.")
    args = ap.parse_args()

    work_dir = args.work_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _setup_paths(work_dir)

    from hl2c_v22.baselines_kv import apply_baseline_kv_hooks
    from hl2c_v22.turing_sm75_patch import apply_turing_sm75_patches
    from scripts.evaluate_full_suite import load_model_and_tokenizer
    from worker_t4_cal import _resolve_adapter_ckpt, _resolve_model_dir

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = _resolve_model_dir(work_dir, args.model_id, args.model_dir)
    adapter_ckpt = _resolve_adapter_ckpt(work_dir)
    model, tokenizer, _ = load_model_and_tokenizer(model_dir, adapter_ckpt=adapter_ckpt, device=dev)
    turing_info = apply_turing_sm75_patches(model.backbone)
    n_hooked = apply_baseline_kv_hooks(model.backbone)

    tasks = [t.strip().lower() for t in args.tasks.split(",") if t.strip()]
    summary: Dict[str, Any] = {
        "hardware": _gpu_meta(dev),
        "dtype": str(next(model.parameters()).dtype),
        "turing_patch": turing_info,
        "hooked_full_attn_layers": n_hooked,
        "t_keep": args.t_keep,
        "page_size": args.page_size,
        "smoke": args.smoke,
    }
    print(f"[SOTA Baselines] Hardware={summary['hardware']} dtype={summary['dtype']} hooked={n_hooked}")

    if "systems" in tasks:
        res_sys = run_systems_benchmark(model, dev, t_keep=args.t_keep, page_size=args.page_size, smoke=args.smoke)
        summary["systems"] = res_sys
        (out_dir / "baselines_systems.json").write_text(json.dumps(res_sys, indent=2), encoding="utf-8")
        print(f"[SAVED] {out_dir / 'baselines_systems.json'}")

    if "ruler" in tasks:
        lengths = [2048] if args.smoke else [int(x) for x in args.ruler_lengths.split(",") if x.strip()]
        n_pt = 2 if args.smoke else args.ruler_n_per_task
        res_ruler = run_ruler_baselines(
            model, tokenizer, lengths=lengths, n_per_task=n_pt, t_keep=args.t_keep, page_size=args.page_size
        )
        summary["ruler"] = res_ruler
        (out_dir / "baselines_ruler.json").write_text(json.dumps(res_ruler, indent=2), encoding="utf-8")
        print(f"[SAVED] {out_dir / 'baselines_ruler.json'}")

    if "musique" in tasks:
        n_m = 4 if args.smoke else args.musique_n
        res_m = run_musique_baselines(
            model, tokenizer, work_dir=work_dir, n_samples=n_m, t_keep=args.t_keep, page_size=args.page_size
        )
        summary["musique"] = res_m
        (out_dir / "baselines_musique.json").write_text(json.dumps(res_m, indent=2), encoding="utf-8")
        print(f"[SAVED] {out_dir / 'baselines_musique.json'}")

    (out_dir / "baselines_master_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Master summary written to {out_dir / 'baselines_master_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
