"""CLI entrypoint for H-L2C v2.2 core inference and CPU smoke testing."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.backbone_pt import HybridKVCache
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache
from hl2c_v22.loader import generate_hl2c_v22, load_hl2c_v22
from hl2c_v22.turing_sm75_patch import apply_turing_sm75_patches


def _run_tiny_cpu(kv_bits: int, deltanet_dtype: str) -> int:
    torch.manual_seed(0)
    tc = Qwen35TextConfig.tiny_24l()
    ac = HL2CAdapterConfig.tiny_24l(mdag_slots=64)
    model = SubDAGLoopModel(tc, ac).eval()
    info = apply_turing_sm75_patches(model.backbone)

    ids = torch.randint(1, 200, (1, 96))
    with torch.no_grad():
        c_r1 = HybridKVCache(tc, n_sink=4, t_keep=128)
        out_r1 = model(ids, cache=c_r1, num_loops=1, compute_logits=True)

        c_r2 = FastContiguousKIVICache(
            tc,
            n_sink=4,
            t_keep=64,
            page_size=16,
            kv_bits=kv_bits,
            residual_len=16,
            deltanet_state_dtype=deltanet_dtype,
        )
        out_r2 = model(ids, cache=c_r2, num_loops=2, compute_logits=True)
        evicted = c_r2.evict_full_kv_if_needed(w_chunk=16, t_keep_override=64)

    assert torch.isfinite(out_r1.logits).all(), "Non-finite logits in R=1 smoke run."
    assert torch.isfinite(out_r2.logits).all(), "Non-finite logits in R=2 smoke run."
    print(f"[TINY-CPU PASS] backend={info['active_sdpa_backend']}")
    print(f"  R=1 logits shape={tuple(out_r1.logits.shape)} | cache={c_r1.clone_state_summary()}")
    print(f"  R=2 logits shape={tuple(out_r2.logits.shape)} | evicted={evicted} | cache={c_r2.clone_state_summary()}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Run H-L2C v2.2 adapter inference on Qwen/Qwen3.5-2B.")
    ap.add_argument("--tiny-cpu", action="store_true", help="Run fast CPU smoke test on tiny_24l without HF download.")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--model-dir", type=Path, default=None, help="Optional local path to Qwen3.5-2B weights.")
    ap.add_argument("--adapter-ckpt", type=Path, default=None, help="Optional path to adapter_v204_fp16.pt.")
    ap.add_argument(
        "--mode",
        type=str,
        default="hl2c_r2",
        choices=["hl2c_r2", "stock_r1"],
        help="Execution mode: hl2c_r2 (O(1) FastContiguousKIVICache, R=2) or stock_r1 (bit-exact kill-switch, R=1).",
    )
    ap.add_argument("--t-keep", type=int, default=1024)
    ap.add_argument("--kv-bits", type=int, default=8, choices=[4, 8, 16])
    ap.add_argument("--deltanet-dtype", type=str, default="fp32", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--chunk-size", type=int, default=128, help="Use 128 on 15-16 GB GPUs (e.g., Tesla T4) to cut peak VRAM.")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--chat-template", action="store_true", help="Format prompt with tokenizer chat template.")
    ap.add_argument("--prompt", type=str, default="Explain in two sentences why O(1) KV caching matters for long-context serving.")
    args = ap.parse_args()

    if args.tiny_cpu:
        return _run_tiny_cpu(kv_bits=args.kv_bits, deltanet_dtype=args.deltanet_dtype)

    model, tokenizer, info = load_hl2c_v22(
        model_id=args.model_id,
        model_dir=args.model_dir,
        adapter_ckpt=args.adapter_ckpt,
        load_adapter=(args.mode == "hl2c_r2"),
    )
    sdpa = info["turing_info"]["active_sdpa_backend"] if info["turing_info"] else "unpatched"
    print(f"[Ready] device={info['device']} dtype={info['dtype']} sdpa={sdpa} adapter={info['adapter_ckpt']}")

    res = generate_hl2c_v22(
        model,
        tokenizer,
        args.prompt,
        mode=args.mode,
        t_keep=args.t_keep,
        kv_bits=args.kv_bits,
        deltanet_dtype=args.deltanet_dtype,
        chunk_size=args.chunk_size,
        max_new_tokens=args.max_new_tokens,
        use_chat_template=args.chat_template,
    )
    print(f"\n[{args.mode.upper()} Output]\n{res['text']}\n")
    print(
        f"[Telemetry] elapsed={res['elapsed_s']:.2f}s | prompt={res['prompt_tokens']} tok | "
        f"generated={res['generated_tokens']} tok | cache={res['cache_summary']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
