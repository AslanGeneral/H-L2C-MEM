"""Quickstart: Attaching the H-L2C v2.2 Adapter to Qwen/Qwen3.5-2B (Hybrid 3:1).

Hardware supported:
  - CPU quick verification (--tiny-cpu): ~3 seconds, $0 GPU, no Hugging Face download.
  - Real Qwen/Qwen3.5-2B inference:
      * Tesla T4 (sm_75, 15 GiB)           -> automatic native torch.float16
      * NVIDIA L4 / RTX 3090 / 4090 (24GB) -> automatic native torch.bfloat16
      * NVIDIA A100 / H100 (80 GiB)        -> automatic native torch.bfloat16

Usage:
  1) Verify attachment pipeline on CPU (no model download):
       python3 examples/attach_adapter_to_qwen35.py --tiny-cpu

  2) Run real Qwen/Qwen3.5-2B with H-L2C v2.2 (KIVI-INT8, O(1) T_keep=1024, R=2):
       python3 examples/attach_adapter_to_qwen35.py \\
           --prompt "Summarize how Hybrid 3:1 Gated DeltaNet and Full-Attention caches differ." \\
           --mode hl2c_r2 --t-keep 1024 --kv-bits 8 --deltanet-dtype fp32

  3) Run any external KV baseline on the exact same loaded model:
       python3 examples/attach_adapter_to_qwen35.py --mode quest --t-keep 1024
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import torch


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in (here.parents[1], here.parents[2]):
        if (p / "hl2c-v2.2").is_dir() and (p / "hl2c-adapter-v2.0.4").is_dir():
            return p
    raise RuntimeError("Could not locate sibling hl2c-v2.2/ and hl2c-adapter-v2.0.4/ directories.")


def main() -> int:
    ap = argparse.ArgumentParser(description="Attach H-L2C v2.2 adapter to Qwen/Qwen3.5-2B and run inference.")
    ap.add_argument("--tiny-cpu", action="store_true", help="Run fast CPU smoke test on tiny_24l without downloading Qwen3.5-2B.")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--model-dir", type=Path, default=None, help="Optional local path to Qwen3.5-2B weights.")
    ap.add_argument("--adapter-ckpt", type=Path, default=None, help="Optional path to adapter_v204_fp16.pt.")
    ap.add_argument(
        "--mode",
        type=str,
        default="hl2c_r2",
        choices=["stock_r1", "hl2c_r2", "snapkv", "h2o", "quest", "arkvale"],
        help="Execution mode: stock_r1 (bit-exact kill switch), hl2c_r2 (FastKIVI O(1) R=2), or baseline.",
    )
    ap.add_argument("--t-keep", type=int, default=1024)
    ap.add_argument("--kv-bits", type=int, default=8, choices=[4, 8, 16])
    ap.add_argument("--deltanet-dtype", type=str, default="fp32", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--chunk-size", type=int, default=128, help="Use 128 on 15-16 GiB GPUs (Tesla T4) to save ~5.2 GiB peak VRAM at high batch.")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--prompt", type=str, default="Explain in two sentences why O(1) KV caching matters for long-context serving.")
    args = ap.parse_args()

    repo_root = _find_repo_root()
    sys.path.insert(0, str(repo_root / "hl2c-v2.2"))
    sys.path.insert(0, str(repo_root / "hl2c-adapter-v2.0.4"))
    sys.path.insert(0, str(repo_root / "hl2c-v2.2" / "kaggle"))

    from hl2c_adapter.adapter_pt import SubDAGLoopModel
    from hl2c_adapter.backbone_pt import HybridKVCache
    from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
    from hl2c_v22.baselines_kv import apply_baseline_kv_hooks, greedy_generate_baseline
    from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache
    from hl2c_v22.turing_sm75_patch import apply_turing_sm75_patches

    if args.tiny_cpu:
        torch.manual_seed(0)
        dev = torch.device("cpu")
        tc = Qwen35TextConfig.tiny_24l()
        ac = HL2CAdapterConfig.tiny_24l(mdag_slots=64)
        model = SubDAGLoopModel(tc, ac).eval()
        info = apply_turing_sm75_patches(model.backbone)
        n_hooked = apply_baseline_kv_hooks(model.backbone)
        ids = torch.randint(1, 200, (1, 96))

        # 1. Verify R=1 kill-switch vs R=2 FastContiguousKIVICache
        c_r1 = HybridKVCache(tc, n_sink=4, t_keep=64)
        out_r1 = model(ids, cache=c_r1, num_loops=1, compute_logits=True)
        c_r2 = FastContiguousKIVICache(
            tc, n_sink=4, t_keep=64, page_size=16, kv_bits=args.kv_bits, residual_len=16, deltanet_state_dtype="fp32"
        )
        out_r2 = model(ids, cache=c_r2, num_loops=2, compute_logits=True)
        c_r2.evict_full_kv_if_needed(w_chunk=16, t_keep_override=64)

        # 2. Verify Quest baseline on the exact same attached model
        toks_q, meta_q = greedy_generate_baseline(model, ids, mode="quest", max_new_tokens=4, t_keep=64, n_sink=4, page_size=16, chunk_size=32)
        assert torch.isfinite(out_r1.logits).all() and torch.isfinite(out_r2.logits).all()
        print(f"[TINY-CPU PASS] backend={info['active_sdpa_backend']} hooked_full_attn={n_hooked}")
        print(f"  R=1 logits shape={tuple(out_r1.logits.shape)} | R=2 cache={c_r2.clone_state_summary()}")
        print(f"  Quest baseline tokens={toks_q} | meta={meta_q}")
        return 0

    from scripts.evaluate_full_suite import load_model_and_tokenizer
    from worker_t4_cal import _resolve_adapter_ckpt, _resolve_model_dir

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = _resolve_model_dir(repo_root, args.model_id, args.model_dir)
    adapter_ckpt = args.adapter_ckpt or _resolve_adapter_ckpt(repo_root)

    print(f"[Load] Base model: {model_dir}")
    print(f"[Load] Adapter   : {adapter_ckpt}")
    model, tokenizer, load_stats = load_model_and_tokenizer(model_dir, adapter_ckpt=adapter_ckpt, device=dev)
    turing_info = apply_turing_sm75_patches(model.backbone)
    apply_baseline_kv_hooks(model.backbone)
    print(f"[Ready] device={dev} dtype={next(model.parameters()).dtype} sdpa={turing_info['active_sdpa_backend']} load_stats={load_stats}")

    prompt_ids = tokenizer.encode(args.prompt, return_tensors="pt").to(dev)
    t0 = time.perf_counter()

    if args.mode in ("snapkv", "h2o", "quest", "arkvale"):
        gen_ids, meta = greedy_generate_baseline(
            model,
            prompt_ids,
            mode=args.mode,
            max_new_tokens=args.max_new_tokens,
            t_keep=args.t_keep,
            chunk_size=args.chunk_size,
            eos_token_id=getattr(tokenizer, "eos_token_id", None),
        )
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        print(f"\n[{args.mode.upper()} Output]\n{text}\n")
        print(f"[Telemetry] {meta}")
        return 0

    # Stock R=1 or H-L2C v2.2 R=2
    if args.mode == "stock_r1":
        cache = HybridKVCache(model.text_cfg, n_sink=16, t_keep=16384)
        num_loops = 1
        do_evict = False
    else:
        cache = FastContiguousKIVICache(
            model.text_cfg,
            n_sink=16,
            t_keep=args.t_keep,
            page_size=64,
            kv_bits=args.kv_bits,
            residual_len=128,
            deltanet_state_dtype=args.deltanet_dtype,
        )
        num_loops = 2
        do_evict = True

    with torch.no_grad():
        seq_len = int(prompt_ids.shape[1])
        out = None
        for s in range(0, seq_len, args.chunk_size):
            c_ids = prompt_ids[:, s : min(s + args.chunk_size, seq_len)]
            out = model(c_ids, cache=cache, num_loops=num_loops, compute_logits=(s + args.chunk_size >= seq_len))
            if do_evict:
                cache.evict_full_kv_if_needed(w_chunk=64, t_keep_override=args.t_keep)
        assert out is not None
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_ids = []
        eos_id = getattr(tokenizer, "eos_token_id", None)
        for step in range(args.max_new_tokens):
            tid = int(next_tok.item())
            gen_ids.append(tid)
            if (eos_id is not None and tid == eos_id) or (step + 1 >= args.max_new_tokens):
                break
            out = model(next_tok, cache=cache, num_loops=num_loops, compute_logits=True)
            if do_evict:
                cache.evict_full_kv_if_needed(w_chunk=64, t_keep_override=args.t_keep)
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    dt = time.perf_counter() - t0
    print(f"\n[{args.mode.upper()} Output]\n{tokenizer.decode(gen_ids, skip_special_tokens=True)}\n")
    print(f"[Telemetry] elapsed={dt:.2f}s | generated={len(gen_ids)} tok | cache={cache.clone_state_summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
