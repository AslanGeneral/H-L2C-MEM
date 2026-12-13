"""Runnable Stage B Training CLI: Sub-DAG Compression, Eviction Recovery & DeltaNet Shortcut Fix.

Loads a Stage A checkpoint, applies MuSiQue dev/test leakage filtering when provided,
enforces BUG-05 explicit T_keep_train physical KV eviction, Stochastic DeltaNet State Decay/Reset,
4-6 slot working overflow simulation, 60-child batch equivalence, smooth L_ptr, and chunked Top-64 Self-KD.

Example (local smoke test):
  python scripts/train_stage_b.py --mode synthetic --steps 4 \\
      --stage-a-ckpt checkpoints/stage_a_smoke/adapter_stage_a_final.pt \\
      --out-dir checkpoints/stage_b_smoke
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_adapter.training.data import (
    build_real_stage_b_batch,
    filter_musique_leakage,
    load_musique_excluded_seeds,
    load_stage_b_records,
    make_synthetic_stage_b_batch,
)
from hl2c_adapter.training.losses import save_adapter_checkpoint
from hl2c_adapter.training.stage_b import StageBConfig, build_stage_b_optimizer, stage_b_train_step

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # type: ignore[assignment]


def _maybe_upload_hf_hub(local_path: str, repo_id: Optional[str]) -> None:
    if not repo_id:
        return
    from huggingface_hub import HfApi

    HfApi().upload_file(
        path_or_fileobj=local_path,
        path_in_repo=Path(local_path).name,
        repo_id=repo_id,
        repo_type="model",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="H-L2C-Adapter v2.0.4 Stage B Trainer")
    parser.add_argument("--mode", choices=["synthetic", "jsonl", "hf"], default="synthetic")
    parser.add_argument("--model-dir", type=str, default=None)
    parser.add_argument("--stage-a-ckpt", type=str, default=None, help="Optional Stage A checkpoint to initialize from")
    parser.add_argument("--train-data", type=str, default=None, help="Real MuSiQue JSON or long-doc JSONL training file")
    parser.add_argument("--musique-train-json", type=str, default=None, help="Alias for --train-data (MuSiQue JSON)")
    parser.add_argument("--musique-dev-test-seeds", type=str, default=None, help="Path to dev_test_singlehop_questions_v1.0.json")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=48)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--lm-chunk-size", type=int, default=128)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--t-keep-train", type=int, default=16, help="BUG-05: 1024-2048 for 4K-8K real runs; 16 for synthetic")
    parser.add_argument("--supervise-context-after", type=int, default=None, help="Optional token offset after which context tokens also get CE+KD supervision")
    parser.add_argument("--overflow-sim-slots", type=int, default=5)
    parser.add_argument("--deltanet-reset-prob", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--freeze-stage-a", action="store_true", help="Freeze OrthoInj + LoRA at Stage A weights to prevent forgetting on M_DAG-empty tasks")
    parser.add_argument("--general-jsonl", type=str, default=None, help="Optional general-text JSONL mixed into Stage B for general long-context eviction recovery")
    parser.add_argument("--general-evict-ratio", type=float, default=0.25)
    parser.add_argument("--lambda-kd", type=float, default=0.5)
    parser.add_argument("--lambda-ptr", type=float, default=0.5)
    parser.add_argument("--k-beam-warmup-steps", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--qualia-table", type=str, default=None, help="Optional Qualia runtime table name for live curves")
    parser.add_argument("--hf-upload-repo", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="checkpoints/stage_b")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Open Item #2: Load & apply MuSiQue leakage filter when real training data is supplied
    data_path = args.train_data or args.musique_train_json
    real_records = None
    leakage_stats = None
    if data_path:
        raw_train = load_stage_b_records(data_path)
        if args.musique_dev_test_seeds:
            ex_ids, ex_qs = load_musique_excluded_seeds(args.musique_dev_test_seeds)
            kept, dropped = filter_musique_leakage(raw_train, ex_ids, ex_qs)
            clean_path = out_dir / "musique_train_filtered.json"
            clean_path.write_text(json.dumps(kept), encoding="utf-8")
            leakage_stats = {"input_records": len(raw_train), "kept": len(kept), "dropped_leaked": dropped, "clean_path": str(clean_path)}
            print("MuSiQue leakage filter applied:", leakage_stats)
            real_records = kept
        else:
            real_records = raw_train

    encode_fn = None
    tokenizer = None
    pad_token_id = 0
    if args.mode in ("synthetic", "jsonl"):
        tc = Qwen35TextConfig.tiny_24l()
        ac = HL2CAdapterConfig.tiny_24l(mdag_slots=128)
        model = SubDAGLoopModel(tc, ac).to(device)
        encode_fn = lambda s: [max(1, byte % tc.vocab_size) for byte in s.encode("utf-8")] or [1]
    else:
        if not args.model_dir:
            raise ValueError("--model-dir is required in --mode hf")
        if not real_records:
            raise ValueError("--train-data (or --musique-train-json) is required in --mode hf")
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        model_dir = Path(args.model_dir)
        tc = Qwen35TextConfig.from_hf_json(model_dir / "config.json")
        ac = HL2CAdapterConfig(mdag_slots=128, t_keep_train=args.t_keep_train)
        model = SubDAGLoopModel(tc, ac)
        state = {}
        for sf in sorted(model_dir.glob("*.safetensors")):
            state.update(load_file(str(sf)))
        model.backbone.load_from_hf_state_dict(state, strict=True)
        dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        model = model.to(device=device, dtype=dtype)
        for name, p in model.named_parameters():
            if not name.startswith("backbone."):
                p.data = p.data.float()
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
        encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)

    if args.stage_a_ckpt:
        ckpt_data = torch.load(args.stage_a_ckpt, map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt_data["adapter_state_dict"], strict=False)
        non_backbone_missing = [k for k in missing if not k.startswith("backbone.")]
        if non_backbone_missing or unexpected:
            print(f"Stage A load note: non_backbone_missing={non_backbone_missing}, unexpected={unexpected}")

    sb_cfg = StageBConfig(
        lr_stage_b=args.lr,
        lr_stage_a_mult=(0.0 if args.freeze_stage_a else 0.2),
        chunk_size=args.chunk_size,
        t_keep_train=args.t_keep_train,
        overflow_sim_slots=args.overflow_sim_slots,
        deltanet_reset_prob=args.deltanet_reset_prob,
        lambda_kd=args.lambda_kd,
        lambda_ptr=args.lambda_ptr,
        k_beam_warmup_steps=args.k_beam_warmup_steps,
        lm_chunk_size=args.lm_chunk_size,
        use_grad_checkpointing=args.grad_checkpointing,
    )
    optimizer = build_stage_b_optimizer(model, sb_cfg)

    general_docs = None
    if args.general_jsonl and Path(args.general_jsonl).exists():
        general_docs = [
            json.loads(l)["text"]
            for l in Path(args.general_jsonl).read_text(encoding="utf-8").splitlines()
            if l.strip() and len(json.loads(l).get("text", "")) > 800
        ]
        print(f"Loaded {len(general_docs)} general long-context docs for Stage B eviction replay (ratio={args.general_evict_ratio})")

    # Cosine LR scheduler with 5% warmup (bug fix: original train_stage_b had no LR schedule)
    warmup = max(1, int(0.05 * args.steps))

    def _lr_scale(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = (step_idx - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_scale)

    q_tbl = None
    if args.qualia_table:
        try:
            import asyncio
            import qualia  # type: ignore[import-not-found]
            q_tbl = qualia.table(args.qualia_table, title="Stage B training metrics", replace_own=True)
        except Exception as exc:
            print(f"Skipping Qualia live table logging: {exc}")

    accum = max(1, args.grad_accum_steps)
    pbar = tqdm(range(args.steps), desc="StageB") if tqdm is not None else range(args.steps)
    history = []
    tokens_processed = 0
    rec_cursor = 0
    gen_cursor = 0
    for step in pbar:
        ce_acc, kd_acc, ptr_acc, ev_acc, gnorm, k_beam_val = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for micro in range(accum):
            use_general = bool(general_docs and random.random() < args.general_evict_ratio)
            if use_general and general_docs:
                # Build general long-context evicted batch (chunks -> M_DAG, supervise post-eviction tokens >= t_keep_train)
                g_recs = []
                for _ in range(args.batch_size):
                    doc = "\n\n".join(general_docs[(gen_cursor + k) % len(general_docs)] for k in range(3))
                    gen_cursor += 3
                    pieces = [doc[i : i + 450] for i in range(0, min(len(doc), 9000), 450) if doc[i : i + 450].strip()][:20]
                    g_recs.append({
                        "context_chunks": pieces[:-1] if len(pieces) > 1 else pieces,
                        "supporting_chunk_indices": [0],
                        "prompt": "",
                        "response": pieces[-1] if pieces else doc[:450],
                    })
                batch = build_real_stage_b_batch(
                    g_recs,
                    model=model,
                    encode_fn=encode_fn,
                    seq_len=args.seq_len,
                    num_parents=ac.num_static_parents,
                    children_per_parent=ac.max_children_per_parent,
                    device=device,
                    pad_token_id=pad_token_id,
                    supervise_context_after=args.t_keep_train,
                    tokenizer=None,
                )
                # General LM replay uses CE + Full-KV Self-KD (no artificial pointer target)
                batch["gt_parent_dist"].zero_()
                batch["gt_child_dist"].zero_()
                batch["gt_parent_slot"].fill_(-100)
                batch["gt_child_slot"].fill_(-100)
            elif real_records:
                recs = []
                for _ in range(args.batch_size):
                    recs.append(real_records[rec_cursor % len(real_records)])
                    rec_cursor += 1
                batch = build_real_stage_b_batch(
                    recs,
                    model=model,
                    encode_fn=encode_fn,
                    seq_len=args.seq_len,
                    num_parents=ac.num_static_parents,
                    children_per_parent=ac.max_children_per_parent,
                    device=device,
                    pad_token_id=pad_token_id,
                    supervise_context_after=args.supervise_context_after,
                    tokenizer=tokenizer,
                )
            else:
                batch = make_synthetic_stage_b_batch(
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    vocab_size=tc.vocab_size,
                    hidden_size=tc.hidden_size,
                    num_parents=ac.num_static_parents,
                    children_per_parent=ac.max_children_per_parent,
                    device=device,
                    seed=args.seed + step * accum + micro,
                )
            tokens_processed += int(batch["input_ids"].numel())
            m_micro = stage_b_train_step(
                model,
                optimizer,
                batch,
                step=step,
                cfg=sb_cfg,
                zero_grad=(micro == 0),
                do_step=(micro == accum - 1),
                loss_scale=1.0 / float(accum),
            )
            ce_acc += m_micro["loss_ce"] / float(accum)
            kd_acc += m_micro["loss_kd"] / float(accum)
            ptr_acc += m_micro["loss_ptr"] / float(accum)
            ev_acc += m_micro["evicted_tokens"] / float(accum)
            k_beam_val = m_micro["k_beam"]
            if micro == accum - 1:
                gnorm = m_micro["grad_norm"]

        scheduler.step()
        metrics = {
            "step": int(step + 1),
            "tokens_m": round(tokens_processed / 1e6, 4),
            "loss_ce": float(ce_acc),
            "loss_kd": float(kd_acc),
            "loss_ptr": float(ptr_acc),
            "k_beam": float(k_beam_val),
            "evicted_tokens": float(ev_acc),
            "grad_norm": float(gnorm),
            "lr": float(optimizer.param_groups[-2]["lr"] if len(optimizer.param_groups) >= 2 else optimizer.param_groups[0]["lr"]),
        }
        history.append(metrics)

        if q_tbl is not None and ((step + 1) % max(1, args.log_every) == 0 or step == 0 or step == args.steps - 1):
            try:
                import asyncio
                async def _write_row(row_d=metrics) -> None:
                    await q_tbl.write([row_d])
                    await q_tbl.flush()
                asyncio.run(_write_row())
            except Exception as exc:
                print(f"Qualia log warning at step {step+1}: {exc}")

        if tqdm is not None and hasattr(pbar, "set_postfix"):
            pbar.set_postfix(
                ce=f"{metrics['loss_ce']:.3f}",
                kd=f"{metrics['loss_kd']:.3f}",
                ptr=f"{metrics['loss_ptr']:.3f}",
                ev=int(metrics["evicted_tokens"]),
            )
        else:
            print(
                f"[Stage B step {step+1}/{args.steps}] ce={metrics['loss_ce']:.4f} "
                f"kd={metrics['loss_kd']:.4f} ptr={metrics['loss_ptr']:.4f} evicted={int(metrics['evicted_tokens'])} lr={metrics['lr']:.2e}"
            )

        if (step + 1) % args.save_every == 0:
            ckpt = save_adapter_checkpoint(
                model, optimizer, step + 1, out_dir / f"adapter_stage_b_step{step+1}.pt", extra_meta={"stage": "B"}
            )
            _maybe_upload_hf_hub(ckpt["path"], args.hf_upload_repo)

    final_ckpt = save_adapter_checkpoint(
        model, optimizer, args.steps, out_dir / "adapter_stage_b_final.pt", extra_meta={"stage": "B"}
    )
    _maybe_upload_hf_hub(final_ckpt["path"], args.hf_upload_repo)
    (out_dir / "stage_b_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    summary = {
        "stage": "B",
        "steps": args.steps,
        "tokens_processed": tokens_processed,
        "final_metrics": history[-1],
        "leakage_filter": leakage_stats,
        "checkpoint": final_ckpt,
    }
    (out_dir / "stage_b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
