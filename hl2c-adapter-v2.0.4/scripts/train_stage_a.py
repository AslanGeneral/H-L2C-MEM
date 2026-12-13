"""Runnable Stage A Training CLI: Loop & Shared-KV/State Alignment (OrthoInj + Pass-Gated LoRA).

Supports:
  - --mode synthetic : Instant local CPU verification using exact 24L tiny topology
  - --mode hf        : Real Qwen/Qwen3.5-2B on 1x L4 24GB / 1x A100 80GB / 1x H100 80GB (PyTorch BF16)

Example (local smoke test):
  python scripts/train_stage_a.py --mode synthetic --steps 5 --out-dir checkpoints/stage_a_smoke

Example (1x L4 / H100 real training):
  python scripts/train_stage_a.py --mode hf --model-dir /path/to/Qwen3.5-2B \\
      --reasoning-jsonl data/openr1_math.jsonl --general-jsonl data/fineweb_edu.jsonl \\
      --steps 4000 --seq-len 4096 --chunk-size 512 --out-dir checkpoints/stage_a
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
from typing import Iterator, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_adapter.training.data import StageAMixSpec
from hl2c_adapter.training.losses import save_adapter_checkpoint
from hl2c_adapter.training.stage_a import (
    StageAConfig,
    evaluate_gate_b_general_drift,
    get_stage_a_parameters,
    stage_a_train_step,
)

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # type: ignore[assignment]


def _iter_jsonl_token_chunks(
    reasoning_path: Path,
    general_path: Path,
    tokenizer: object,
    seq_len: int,
    batch_size: int,
    mix: StageAMixSpec,
    seed: int = 42,
    chat_template_reasoning: bool = False,
) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """Stream mixed 75% reasoning + 25% general language token chunks from JSONL files."""
    rng = random.Random(seed)

    def _read_texts(path: Path, apply_chat: bool = False) -> List[str]:
        texts: List[str] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                txt = obj.get("text") or obj.get("prompt", "") + "\n" + obj.get("response", "")
                if not txt.strip():
                    continue
                if apply_chat and "\nSolution:\n" in txt:
                    q_part, a_part = txt.split("\nSolution:\n", 1)
                    q_clean = q_part.replace("Question:", "", 1).strip()
                    txt = (
                        "<|im_start|>user\nSolve the math problem concisely in a few short steps, and write the final numeric answer on the last line as: #### <number>\n\n"
                        f"Question: {q_clean}<|im_end|>\n"
                        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                        f"{a_part.strip()}<|im_end|>\n"
                    )
                texts.append(txt)
        return texts

    r_texts = _read_texts(reasoning_path, apply_chat=chat_template_reasoning)
    g_texts = _read_texts(general_path, apply_chat=False)
    if not r_texts or not g_texts:
        raise ValueError("Both reasoning_jsonl and general_jsonl must contain non-empty records.")

    buf: List[int] = []
    need = batch_size * (seq_len + 1)
    while True:
        while len(buf) < need:
            src = r_texts if rng.random() < mix.reasoning_ratio else g_texts
            sample = src[rng.randrange(len(src))]
            ids = tokenizer.encode(sample, add_special_tokens=True)  # type: ignore[attr-defined]
            buf.extend(ids)
        chunk = buf[:need]
        buf = buf[need:]
        arr = torch.tensor(chunk, dtype=torch.long).view(batch_size, seq_len + 1)
        yield arr[:, :-1], arr[:, 1:]


def _maybe_upload_hf_hub(local_path: str, repo_id: Optional[str]) -> None:
    if not repo_id:
        return
    from huggingface_hub import HfApi

    api = HfApi()
    api.upload_file(
        path_or_fileobj=local_path,
        path_in_repo=Path(local_path).name,
        repo_id=repo_id,
        repo_type="model",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="H-L2C-Adapter v2.0.4 Stage A Trainer")
    parser.add_argument("--mode", choices=["synthetic", "hf"], default="synthetic")
    parser.add_argument("--model-dir", type=str, default=None, help="Local directory containing Qwen/Qwen3.5-2B config.json & safetensors")
    parser.add_argument("--reasoning-jsonl", type=str, default=None)
    parser.add_argument("--general-jsonl", type=str, default=None)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--lm-chunk-size", type=int, default=128)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lambda-kd", type=float, default=0.0)
    parser.add_argument("--general-ratio", type=float, default=0.25)
    parser.add_argument("--chat-template-reasoning", action="store_true", help="Format Stage A reasoning traces with Qwen3.5 chat template")
    parser.add_argument("--val-general-jsonl", type=str, default=None, help="Held-out general JSONL for Gate B drift check")
    parser.add_argument("--enable-coda-lora", action="store_true", help="Enable optional Gate B Coda #20,#21 LoRA fallback")
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--qualia-table", type=str, default=None, help="Optional Qualia runtime table name for live curves")
    parser.add_argument("--hf-upload-repo", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="checkpoints/stage_a")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    mix = StageAMixSpec(reasoning_ratio=1.0 - args.general_ratio, general_ratio=args.general_ratio)
    mix.validate()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        tc = Qwen35TextConfig.tiny_24l()
        ac = HL2CAdapterConfig.tiny_24l()
        ac.enable_coda_lora = args.enable_coda_lora
        model = SubDAGLoopModel(tc, ac).to(device)
        if args.reasoning_jsonl and args.general_jsonl:
            class _ByteTok:
                def encode(self, s: str, add_special_tokens: bool = True) -> List[int]:
                    return [max(1, b % tc.vocab_size) for b in s.encode("utf-8")] or [1]
            batch_iter = _iter_jsonl_token_chunks(
                Path(args.reasoning_jsonl),
                Path(args.general_jsonl),
                _ByteTok(),
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                mix=mix,
                seed=args.seed,
            )
        else:
            batch_iter = None
    else:
        if not args.model_dir:
            raise ValueError("--model-dir is required in --mode hf")
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        model_dir = Path(args.model_dir)
        tc = Qwen35TextConfig.from_hf_json(model_dir / "config.json")
        ac = HL2CAdapterConfig(enable_coda_lora=args.enable_coda_lora)
        model = SubDAGLoopModel(tc, ac)
        sf_files = sorted(model_dir.glob("*.safetensors"))
        if not sf_files:
            raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
        state = {}
        for sf in sf_files:
            state.update(load_file(str(sf)))
        stats = model.backbone.load_from_hf_state_dict(state, strict=True)
        print("Loaded frozen Qwen3.5-2B:", stats)
        dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        model = model.to(device=device, dtype=dtype)
        # Keep trainable adapter weights in FP32 master precision for stable AdamW updates
        for name, p in model.named_parameters():
            if not name.startswith("backbone."):
                p.data = p.data.float()

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        if not args.reasoning_jsonl or not args.general_jsonl:
            raise ValueError("--reasoning-jsonl and --general-jsonl are required in --mode hf")
        batch_iter = _iter_jsonl_token_chunks(
            Path(args.reasoning_jsonl),
            Path(args.general_jsonl),
            tokenizer,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            mix=mix,
            seed=args.seed,
            chat_template_reasoning=args.chat_template_reasoning,
        )

    sa_cfg = StageAConfig(
        lr=args.lr,
        chunk_size=args.chunk_size,
        lambda_kd=args.lambda_kd,
        lm_chunk_size=args.lm_chunk_size,
        use_grad_checkpointing=args.grad_checkpointing,
    )
    params = get_stage_a_parameters(model)
    optimizer = torch.optim.AdamW(params, lr=sa_cfg.lr, weight_decay=sa_cfg.weight_decay)

    # Cosine LR scheduler with 5% warmup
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
            q_tbl = qualia.table(args.qualia_table, title="Stage A training metrics", replace_own=True)
        except Exception as exc:
            print(f"Skipping Qualia live table logging: {exc}")

    accum = max(1, args.grad_accum_steps)
    pbar = tqdm(range(args.steps), desc="StageA") if tqdm is not None else range(args.steps)
    history = []
    tokens_processed = 0
    for step in pbar:
        ce_acc, kd_acc, gnorm = 0.0, 0.0, 0.0
        for micro in range(accum):
            if batch_iter is None:
                inp = torch.randint(0, tc.vocab_size, (args.batch_size, args.seq_len), device=device)
                tgt = torch.roll(inp, shifts=-1, dims=1)
                tgt[:, -1] = -100
            else:
                inp, tgt = next(batch_iter)
                inp, tgt = inp.to(device), tgt.to(device)
            tokens_processed += int(inp.numel())
            m_micro = stage_a_train_step(
                model,
                optimizer,
                inp,
                tgt,
                sa_cfg,
                zero_grad=(micro == 0),
                do_step=(micro == accum - 1),
                loss_scale=1.0 / float(accum),
            )
            ce_acc += m_micro["loss_ce"] / float(accum)
            kd_acc += m_micro["loss_kd"] / float(accum)
            if micro == accum - 1:
                gnorm = m_micro["grad_norm"]

        scheduler.step()
        metrics = {
            "step": int(step + 1),
            "tokens_m": round(tokens_processed / 1e6, 4),
            "loss_ce": float(ce_acc),
            "loss_kd": float(kd_acc),
            "grad_norm": float(gnorm),
            "lr": float(optimizer.param_groups[0]["lr"]),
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
            pbar.set_postfix(ce=f"{metrics['loss_ce']:.3f}", gnorm=f"{metrics['grad_norm']:.2f}")
        elif step % max(1, args.steps // 5) == 0 or step == args.steps - 1:
            print(f"[Stage A step {step+1}/{args.steps}] ce={metrics['loss_ce']:.4f} grad_norm={metrics['grad_norm']:.3f} lr={metrics['lr']:.2e}")

        if (step + 1) % args.save_every == 0:
            ckpt = save_adapter_checkpoint(
                model, optimizer, step + 1, out_dir / f"adapter_stage_a_step{step+1}.pt", extra_meta={"stage": "A"}
            )
            _maybe_upload_hf_hub(ckpt["path"], args.hf_upload_repo)

    # Gate B general-text drift check (prefer held-out general validation file when supplied)
    eval_len = min(args.chunk_size, args.seq_len)
    if args.val_general_jsonl and args.mode == "hf":
        val_texts = [json.loads(l).get("text", "") for l in Path(args.val_general_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
        val_ids = tokenizer.encode("\n".join(val_texts[:20]), add_special_tokens=True)[: eval_len + 1]
        val_t = torch.tensor([val_ids], dtype=torch.long, device=device)
        drift = evaluate_gate_b_general_drift(model, val_t[:, :-1], val_t[:, 1:])
    else:
        drift = evaluate_gate_b_general_drift(model, inp[:, :eval_len], tgt[:, :eval_len])
    final_ckpt = save_adapter_checkpoint(
        model,
        optimizer,
        args.steps,
        out_dir / "adapter_stage_a_final.pt",
        extra_meta={"stage": "A", "gate_b_drift": drift},
    )
    _maybe_upload_hf_hub(final_ckpt["path"], args.hf_upload_repo)
    (out_dir / "stage_a_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    summary = {
        "stage": "A",
        "steps": args.steps,
        "tokens_processed": tokens_processed,
        "trainable_params": sum(p.numel() for p in params),
        "final_loss_ce": history[-1]["loss_ce"],
        "gate_b_drift": drift,
        "trigger_coda_lora_fallback": bool(drift["delta_ppl"] > sa_cfg.max_general_delta_ppl),
        "checkpoint": final_ckpt,
    }
    (out_dir / "stage_a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
