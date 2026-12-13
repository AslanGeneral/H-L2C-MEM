"""Kaggle TPU v5e-8 ($0 Primary) Pure DP=8 Training Entrypoint (Full 24-Layer JAX + deltanet-tpu).

Run on Kaggle TPU v5e-8 (Python 3.12, 8 chips, 128 GiB HBM aggregate):
  pip install -r requirements-tpu.txt
  python scripts/train_tpu_v5e8.py \\
      --config /kaggle/input/qwen35-2b/config.json \\
      --safetensors /kaggle/input/qwen35-2b/model.safetensors-00001-of-00001.safetensors \\
      --data-jsonl /kaggle/input/hl2c-data/stage_a_mix.jsonl \\
      --stage A --steps 2000 --seq-len 4096 --chunk-size 512 \\
      --out-dir checkpoints/tpu_stage_a
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_adapter.jax_tpu.qwen35_nnx import (
    _HAS_DELTANET_TPU,
    _HAS_JAX,
    export_jax_adapter_to_pytorch_state_dict,
    init_adapter_params_jax,
    jax_chunked_ce_and_top64_kd,
    jax_rmsnorm,
    jax_subdag_24l_forward,
    load_qwen35_safetensors_to_jax_pytree,
    make_pure_dp8_train_step,
)


def _init_chunk_states(text_cfg: Qwen35TextConfig, bsz: int) -> tuple[dict, dict, dict]:
    import jax.numpy as jnp

    kv_cache: Dict[int, Any] = {}
    dn_conv: Dict[int, Any] = {}
    dn_rec: Dict[int, Any] = {}
    for idx, ltype in enumerate(text_cfg.layer_types):
        if ltype == "full_attention":
            kv_cache[idx] = None
        else:
            dn_conv[idx] = jnp.zeros((bsz, text_cfg.linear_conv_dim, text_cfg.linear_conv_kernel_dim), dtype=jnp.float32)
            dn_rec[idx] = jnp.zeros(
                (bsz, text_cfg.linear_num_value_heads, text_cfg.linear_key_head_dim, text_cfg.linear_value_head_dim),
                dtype=jnp.float32,
            )
    return kv_cache, dn_conv, dn_rec


def _evict_jax_kv(kv_cache: Dict[int, Any], n_sink: int, t_keep: int, w_chunk: int) -> Dict[int, Any]:
    import jax.numpy as jnp

    out = dict(kv_cache)
    for idx, pair in kv_cache.items():
        if pair is None:
            continue
        k, v = pair
        cur_len = k.shape[2]
        if cur_len > t_keep:
            evict = min(max(cur_len - t_keep, w_chunk), max(0, cur_len - n_sink - 1))
            if evict > 0:
                tail = n_sink + evict
                out[idx] = (
                    jnp.concatenate([k[:, :, :n_sink, :], k[:, :, tail:, :]], axis=2),
                    jnp.concatenate([v[:, :, :n_sink, :], v[:, :, tail:, :]], axis=2),
                )
    return out


def build_real_tpu_loss_fn(
    text_cfg: Qwen35TextConfig,
    adapter_cfg: HL2CAdapterConfig,
    stage: str,
    chunk_size: int,
    lambda_kd: float,
    lambda_ptr: float,
) -> Any:
    """Real 24-layer chunked JAX Stage A / Stage B objective (zero dummy stubs)."""
    import jax
    import jax.numpy as jnp

    def _loss_fn(adapter_params: Dict[str, Any], frozen_backbone: Dict[str, Any], batch: Dict[str, Any]) -> Any:
        input_ids = batch["input_ids"]    # [B, T]
        target_ids = batch["target_ids"]  # [B, T]
        bsz, seq_len = input_ids.shape
        lm_head_w = frozen_backbone["embed_tokens.weight"]

        kv_s, conv_s, rec_s = _init_chunk_states(text_cfg, bsz)
        kv_t, conv_t, rec_t = _init_chunk_states(text_cfg, bsz)

        # Stage B pre-compressed static Sub-DAG slots (128-slot Alt B)
        mdag_slots = None
        slot_valid = None
        if stage == "B" and "raw_parent_h11" in batch:
            comp = adapter_params["compressor"]
            p_comp = jax_rmsnorm(batch["raw_parent_h11"], comp["norm_static"], text_cfg.rms_norm_eps) @ comp["w_comp_static"].T
            c_comp = jax_rmsnorm(batch["raw_child_h11"], comp["norm_static"], text_cfg.rms_norm_eps) @ comp["w_comp_static"].T
            c_flat = c_comp.reshape(bsz, -1, adapter_cfg.d_dag)
            mdag_slots = jnp.zeros((bsz, adapter_cfg.mdag_slots, adapter_cfg.d_dag), dtype=jnp.float32)
            mdag_slots = mdag_slots.at[:, 1 : 1 + p_comp.shape[1], :].set(p_comp)
            mdag_slots = mdag_slots.at[:, 16 : 16 + c_flat.shape[1], :].set(c_flat)
            slot_valid = jnp.zeros((bsz, adapter_cfg.mdag_slots), dtype=jnp.bool_)
            slot_valid = slot_valid.at[:, 0].set(True)
            slot_valid = slot_valid.at[:, 1 : 1 + p_comp.shape[1]].set(True)
            slot_valid = slot_valid.at[:, 16 : 16 + c_flat.shape[1]].set(True)

        total_ce = jnp.array(0.0, dtype=jnp.float32)
        total_kd = jnp.array(0.0, dtype=jnp.float32)
        total_ptr = jnp.array(0.0, dtype=jnp.float32)
        n_chunks = max(1, (seq_len + chunk_size - 1) // chunk_size)

        for c in range(n_chunks):
            s, e = c * chunk_size, min((c + 1) * chunk_size, seq_len)
            inp_c = input_ids[:, s:e]
            tgt_c = target_ids[:, s:e]
            pos_c = jnp.broadcast_to(jnp.arange(s, e, dtype=jnp.int32)[None, :], (bsz, e - s))

            _, h23_s, ptr_list, kv_s, conv_s, rec_s = jax_subdag_24l_forward(
                inp_c, pos_c, frozen_backbone, adapter_params, text_cfg, adapter_cfg,
                kv_s, conv_s, rec_s, mdag_slots=mdag_slots, slot_valid=slot_valid, num_loops=2, k_beam=adapter_cfg.k_beam,
            )

            h23_t = None
            if stage == "B" and lambda_kd > 0.0:
                _, h23_t, _, kv_t, conv_t, rec_t = jax_subdag_24l_forward(
                    inp_c, pos_c, frozen_backbone, adapter_params, text_cfg, adapter_cfg,
                    kv_t, conv_t, rec_t, mdag_slots=None, slot_valid=None, num_loops=1,
                )
                h23_t = jax.lax.stop_gradient(h23_t)

            ce_c, kd_c = jax_chunked_ce_and_top64_kd(
                h23_s, h23_t, lm_head_w, tgt_c, chunk_size=chunk_size, lambda_kd=(lambda_kd if stage == "B" else 0.0)
            )
            total_ce = total_ce + ce_c
            total_kd = total_kd + kd_c

            if stage == "B" and ptr_list and "gt_parent_slot" in batch:
                lp0 = jax.nn.log_softmax(ptr_list[0], axis=-1)
                lp1 = jax.nn.log_softmax(ptr_list[1], axis=-1)
                gt_p = batch["gt_parent_slot"][:, s:e]
                gt_c = batch["gt_child_slot"][:, s:e]
                p0 = -jnp.mean(jnp.take_along_axis(lp0, gt_p[..., None], axis=-1))
                p1 = -jnp.mean(jnp.take_along_axis(lp1, gt_c[..., None], axis=-1))
                total_ptr = total_ptr + 0.5 * (p0 + p1)

            if stage == "B":
                # BUG-05 physical eviction + DeltaNet shortcut reset on odd chunks
                kv_s = _evict_jax_kv(kv_s, adapter_cfg.n_sink, adapter_cfg.t_keep_train, chunk_size)
                if c % 2 == 1:
                    rec_s = {idx: jnp.zeros_like(st) for idx, st in rec_s.items()}

        loss = (total_ce + (lambda_kd * total_kd if stage == "B" else 0.0) + (lambda_ptr * total_ptr if stage == "B" else 0.0)) / n_chunks
        return loss, {"ce": total_ce / n_chunks, "kd": total_kd / n_chunks, "ptr": total_ptr / n_chunks}

    return _loss_fn


def main() -> None:
    parser = argparse.ArgumentParser(description="H-L2C-Adapter v2.0.4 Kaggle TPU v5e-8 Pure DP=8 Trainer")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--safetensors", type=str, default=None)
    parser.add_argument("--data-jsonl", type=str, default=None, help="JSONL corpus with 'text' field")
    parser.add_argument("--stage", choices=["A", "B"], default="A")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--check-env", action="store_true")
    parser.add_argument("--out-dir", type=str, default="checkpoints/tpu_v5e8")
    args = parser.parse_args()

    env_report = {
        "has_jax": _HAS_JAX,
        "has_deltanet_tpu": _HAS_DELTANET_TPU,
        "devices": [],
        "backend": None,
    }
    if _HAS_JAX:
        import jax

        env_report["backend"] = jax.default_backend()
        env_report["devices"] = [str(d) for d in jax.devices()]
        env_report["device_count"] = jax.device_count()
    print(json.dumps(env_report, indent=2))
    if args.check_env:
        return

    if not _HAS_JAX:
        raise SystemExit("JAX is not installed. Run on Kaggle TPU v5e-8 with `pip install -r requirements-tpu.txt`.")
    if not args.config or not args.safetensors:
        raise ValueError("--config and --safetensors are required for TPU training.")

    import jax
    import jax.numpy as jnp
    import optax
    import torch

    tc = Qwen35TextConfig.from_hf_json(args.config)
    ac = HL2CAdapterConfig()
    frozen_backbone = load_qwen35_safetensors_to_jax_pytree(args.safetensors, tc, dtype_str="bfloat16")
    adapter_params = init_adapter_params_jax(tc, ac, seed=42)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=args.lr, weight_decay=0.01))
    opt_state = tx.init(adapter_params)

    loss_fn = build_real_tpu_loss_fn(tc, ac, args.stage, args.chunk_size, lambda_kd=0.5, lambda_ptr=0.5)
    dp_step = make_pure_dp8_train_step(loss_fn, tx.update)

    n_dev = jax.local_device_count()
    rep_params = jax.device_put_replicated(adapter_params, jax.local_devices())
    rep_opt = jax.device_put_replicated(opt_state, jax.local_devices())

    # Stream real tokenized text if --data-jsonl provided
    token_stream: List[int] = []
    if args.data_jsonl:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(Path(args.config).parent))
        for line in Path(args.data_jsonl).read_text(encoding="utf-8").splitlines():
            if line.strip():
                token_stream.extend(tok.encode(json.loads(line).get("text", ""), add_special_tokens=True))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cursor = 0
    need = n_dev * (args.seq_len + 1)

    for step in range(args.steps):
        if len(token_stream) >= need:
            if cursor + need > len(token_stream):
                cursor = 0
            arr = jnp.asarray(token_stream[cursor : cursor + need], dtype=jnp.int32).reshape(n_dev, 1, args.seq_len + 1)
            cursor += need
            inp_ids, tgt_ids = arr[:, :, :-1], arr[:, :, 1:]
        else:
            key = jax.random.PRNGKey(step)
            inp_ids = jax.random.randint(key, (n_dev, 1, args.seq_len), 1, tc.vocab_size, dtype=jnp.int32)
            tgt_ids = jnp.roll(inp_ids, shift=-1, axis=-1)

        batch: Dict[str, Any] = {"input_ids": inp_ids, "target_ids": tgt_ids}
        rep_params, rep_opt, (loss, metrics) = dp_step(rep_params, rep_opt, frozen_backbone, batch)
        if step % max(1, args.steps // 10) == 0 or step == args.steps - 1:
            print(f"[TPU DP={n_dev} Stage {args.stage} step {step+1}/{args.steps}] loss={float(loss[0]):.4f} ce={float(metrics['ce'][0]):.4f}")

        if (step + 1) % args.save_every == 0 or step == args.steps - 1:
            host_params = jax.tree_util.tree_map(lambda x: x[0], rep_params)
            pt_sd = export_jax_adapter_to_pytorch_state_dict(host_params)
            ckpt_path = out_dir / f"adapter_tpu_stage_{args.stage.lower()}_step{step+1}.pt"
            torch.save({"step": step + 1, "adapter_state_dict": pt_sd, "adapter_config": ac.__dict__}, ckpt_path)
            print(f"Saved PyTorch-compatible adapter checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
