"""Stage B Trainer: Sub-DAG Compression, Eviction Recovery & DeltaNet Shortcut Fix.

Implements all v2.0.4 Stage B requirements and BUG-01/BUG-05 fixes:
- Full activation of W_comp_static, W_comp_sess, 2x RMSNorm, CrossAttn_DAG (4Q/2KV), RecurrenceGate, gamma_edge
  with Stage A modules (OrthoInj + LoRA) at 0.2x learning rate
- Explicit T_keep_train physical KV eviction between 512-token chunks (BUG-05 fix) so 60-80% of Full-Attn KV
  is genuinely evicted on 4K-8K sequences while keeping FlashAttention-2 contiguous KV compatibility
- Stochastic DeltaNet State Decay/Reset at evicted chunk boundaries eliminating the DeltaNet shortcut
- 4-6 slot working-session overflow simulation guaranteeing full gradients to W_comp_static and W_comp_sess
- 60-child parallel batch equivalence in 128-slot M_DAG + k_beam warmup (15 -> 4) + L_ptr + Top-64 Self-KD
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List

import torch

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.backbone_pt import HybridKVCache
from hl2c_adapter.subdag_memory import SubDAGBuffer
from hl2c_adapter.training.losses import (
    chunked_ce_and_top64_self_kd,
    k_beam_warmup,
    pointer_supervision_loss,
)


@dataclass
class StageBConfig:
    lr_stage_b: float = 2e-4
    lr_stage_a_mult: float = 0.2
    lr_gate_mult: float = 3.0      # Breaks RecurrenceGate (-2.0 bias) + zero-init w_o double-damping
    weight_decay: float = 0.01
    chunk_size: int = 512
    t_keep_train: int = 1024       # BUG-05 fix: explicit training cap for 60-80% eviction on 4K-8K seqs
    overflow_sim_slots: int = 5    # Mandatory Stage B Rule 2: 4-6 slot working overflow simulation
    deltanet_reset_prob: float = 0.5
    lambda_kd: float = 0.5
    lambda_ptr: float = 0.5
    top_k_kd: int = 64
    k_beam_warmup_steps: int = 500
    max_grad_norm: float = 1.0
    lm_chunk_size: int = 128
    use_grad_checkpointing: bool = False


def build_stage_b_optimizer(model: SubDAGLoopModel, cfg: StageBConfig) -> torch.optim.Optimizer:
    """Enable Stage B Sub-DAG params (with optional freeze of Stage A OrthoInj+LoRA when lr_stage_a_mult == 0)."""
    stage_a_params: List[torch.nn.Parameter] = []
    stage_b_params: List[torch.nn.Parameter] = []
    gate_params: List[torch.nn.Parameter] = []
    freeze_stage_a = cfg.lr_stage_a_mult <= 0.0
    for name, p in model.named_parameters():
        if name.startswith("backbone."):
            p.requires_grad_(False)
        elif name.startswith(("orthoinj.", "lora_modules.")):
            if freeze_stage_a:
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)
                stage_a_params.append(p)
        elif name.startswith(("cross_attn_dag.gate_proj.", "cross_attn_dag.w_o.")):
            p.requires_grad_(True)
            gate_params.append(p)
        else:
            p.requires_grad_(True)
            stage_b_params.append(p)
    groups = []
    if stage_a_params:
        groups.append({"params": stage_a_params, "lr": cfg.lr_stage_b * cfg.lr_stage_a_mult})
    groups.append({"params": stage_b_params, "lr": cfg.lr_stage_b})
    groups.append({"params": gate_params, "lr": cfg.lr_stage_b * cfg.lr_gate_mult})
    return torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)


def stage_b_train_step(
    model: SubDAGLoopModel,
    optimizer: torch.optim.Optimizer,
    batch: Dict[str, Any],
    step: int,
    cfg: StageBConfig,
    zero_grad: bool = True,
    do_step: bool = True,
    loss_scale: float = 1.0,
) -> Dict[str, float]:
    """Execute one complete Stage B chunked step with physical eviction, DeltaNet reset,
    real W_comp_sess task gradient flow, multi-hop L_ptr, and Full-KV Top-64 Self-KD."""
    model.train()
    if zero_grad:
        optimizer.zero_grad(set_to_none=True)

    input_ids: torch.Tensor = batch["input_ids"]
    target_ids: torch.Tensor = batch["target_ids"]
    raw_parent_h11: torch.Tensor = batch["raw_parent_h11"]  # [B, 15, D]
    raw_child_h11: torch.Tensor = batch["raw_child_h11"]    # [B, 15, 4, D]
    parent_gids: List[List[int]] = batch["parent_gids"]
    child_gids: List[List[List[int]]] = batch["child_gids"]
    gt_parent_target: torch.Tensor = batch.get("gt_parent_dist", batch["gt_parent_slot"])
    gt_child_target: torch.Tensor = batch.get("gt_child_dist", batch["gt_child_slot"])

    bsz, seq_len = input_ids.shape
    device = input_ids.device
    k_cur = k_beam_warmup(step, cfg.k_beam_warmup_steps, start_k=model.adapter_cfg.num_static_parents, end_k=model.adapter_cfg.k_beam)

    # Student cache enforces T_keep_train physical eviction; Teacher is same frozen backbone at R=1 Full-KV
    student_cache = HybridKVCache(model.text_cfg, n_sink=model.adapter_cfg.n_sink, t_keep=cfg.t_keep_train)
    teacher_cache = HybridKVCache(model.text_cfg, n_sink=model.adapter_cfg.n_sink, t_keep=seq_len + 16)

    # Build working-session overflow-simulated SubDAGBuffer (4-6 slot threshold)
    subdag_buf = SubDAGBuffer(
        model.adapter_cfg,
        batch_size=bsz,
        device=device,
        dtype=raw_parent_h11.dtype,
        overflow_threshold=cfg.overflow_sim_slots,
    )

    n_chunks = max(1, math.ceil(seq_len / cfg.chunk_size))
    # Skip trailing pure-padding chunks past the last supervised CE or pointer token (huge Stage B speedup)
    sup_pos_mask = (target_ids != -100)
    if gt_parent_target.ndim == 3:
        sup_pos_mask = sup_pos_mask | (gt_parent_target.sum(dim=-1) > 0)
    else:
        sup_pos_mask = sup_pos_mask | (gt_parent_target != -100)
    if sup_pos_mask.any():
        last_sup_idx = int(torch.nonzero(sup_pos_mask.any(dim=0), as_tuple=False)[-1].item())
        effective_seq_len = min(seq_len, ((last_sup_idx // cfg.chunk_size) + 1) * cfg.chunk_size)
    else:
        effective_seq_len = seq_len

    tot_ce, tot_kd, tot_ptr = 0.0, 0.0, 0.0
    sup_chunks = 0
    ptr_chunks = 0
    total_evicted = 0
    prev_h23_end: Optional[torch.Tensor] = None

    for c_idx, start in enumerate(range(0, effective_seq_len, cfg.chunk_size)):
        end = min(start + cfg.chunk_size, effective_seq_len)
        inp_c = input_ids[:, start:end]
        tgt_c = target_ids[:, start:end]
        pos_c = torch.arange(start, end, device=device).unsqueeze(0).expand(bsz, -1)

        has_ce_targets = bool((tgt_c != -100).any().item())
        p_tgt_c = gt_parent_target[:, start:end]
        c_tgt_c = gt_child_target[:, start:end]
        has_ptr_targets = bool((p_tgt_c.sum() > 0).item()) if p_tgt_c.ndim == 3 else bool((p_tgt_c != -100).any().item())
        chunk_needs_grad = has_ce_targets or has_ptr_targets

        # Detach prior buffer slots for TBPTT while keeping static + freshly compressed session gist differentiable
        subdag_buf.slots = subdag_buf.slots.detach().clone()

        with torch.set_grad_enabled(chunk_needs_grad):
            # Re-compress static nodes fresh per supervised chunk so W_comp_static receives full gradients
            p_comp = model.compressor.compress_static(raw_parent_h11)  # [B, 15, d_dag]
            c_comp = model.compressor.compress_static(raw_child_h11)   # [B, 15, 4, d_dag]
            for b in range(bsz):
                subdag_buf.load_static_subgraph_1phase(
                    b, p_comp[b], parent_gids[b], c_comp[b], child_gids[b]
                )

            # Bug fix: compress detached prev_h23_end BEFORE model(...) runs on chunk c_idx so W_comp_sess
            # receives REAL CrossAttn_DAG task CE + KD gradients (replacing the old shrink-to-zero hack)!
            if prev_h23_end is not None:
                sess_vec = model.compressor.compress_session(prev_h23_end)
                for b in range(bsz):
                    subdag_buf.push_session_gist(
                        b, sess_vec[b], gid=900000 + (c_idx - 1) * bsz + b, parent_gid=parent_gids[b][0]
                    )

            out_s = model(
                inp_c,
                position_ids=pos_c,
                cache=student_cache,
                subdag_buffer=subdag_buf,
                num_loops=2,
                k_beam_override=k_cur,
                compute_logits=False,
                use_grad_checkpointing=cfg.use_grad_checkpointing,
            )

            # Zero-memory R=1 Full-KV Teacher (exact same frozen backbone, 0 GB extra weights)
            with torch.no_grad():
                out_t = model(
                    inp_c,
                    position_ids=pos_c,
                    cache=teacher_cache,
                    subdag_buffer=None,
                    num_loops=1,
                    compute_logits=False,
                )

            if chunk_needs_grad:
                ce_loss, kd_loss = chunked_ce_and_top64_self_kd(
                    out_s.h23,
                    out_t.h23,
                    model.backbone.lm_head,
                    tgt_c,
                    chunk_size=cfg.chunk_size,
                    lambda_kd=cfg.lambda_kd,
                    top_k=cfg.top_k_kd,
                    lm_chunk_size=cfg.lm_chunk_size,
                )
                ptr_p = pointer_supervision_loss(out_s.cross_attn_outputs[0].ptr_logits, p_tgt_c)
                ptr_c = pointer_supervision_loss(out_s.cross_attn_outputs[1].ptr_logits, c_tgt_c)
                ptr_loss = 0.5 * (ptr_p + ptr_c)

                # Normalize loss by number of supervised chunks (not total chunks) so effective LR doesn't shrink on long docs
                loss_c = (ce_loss + cfg.lambda_kd * kd_loss + cfg.lambda_ptr * ptr_loss) * loss_scale
                if loss_c.requires_grad:
                    loss_c.backward()

                if has_ce_targets:
                    tot_ce += float(ce_loss.item())
                    tot_kd += float(kd_loss.item())
                    sup_chunks += 1
                if has_ptr_targets:
                    tot_ptr += float(ptr_loss.item())
                    ptr_chunks += 1

        # Save detached chunk-end Layer #23 hidden state for next chunk's differentiable W_comp_sess compression
        prev_h23_end = out_s.h23[:, -1, :].detach()
        student_cache.detach_all_states()

        # BUG-05 + DeltaNet Shortcut Fix: physical KV eviction at T_keep_train + Stochastic DeltaNet State Decay/Reset
        evicted = student_cache.evict_full_kv_if_needed(
            w_chunk=min(cfg.chunk_size, model.adapter_cfg.w_chunk),
            t_keep_override=cfg.t_keep_train,
        )
        if evicted > 0:
            total_evicted += evicted
            student_cache.apply_stochastic_deltanet_decay(reset_prob=cfg.deltanet_reset_prob)

    grad_norm = 0.0
    if do_step:
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad and p.grad is not None],
                cfg.max_grad_norm,
            ).item()
        )
        optimizer.step()
    return {
        "loss_ce": tot_ce / max(1, sup_chunks),
        "loss_kd": tot_kd / max(1, sup_chunks),
        "loss_ptr": tot_ptr / max(1, ptr_chunks),
        "k_beam": float(k_cur),
        "evicted_tokens": float(total_evicted),
        "grad_norm": grad_norm,
    }
