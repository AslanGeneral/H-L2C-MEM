"""Stage A Trainer: Loop & Shared-KV/State Alignment (OrthoInj + Pass-Gated LoRA, M_DAG empty).

- Pure L_CE_next (lambda_kd = 0.0 default, or <= 0.05 light anchor)
- 70-80% reasoning + 20-30% general language anti-overfitting mixture
- Chunked outer execution (chunk_size=512) with exact 3-tap cross-chunk DeltaNet carry-over
- Gate B general-text delta-PPL monitor triggering optional Coda LoRA (#20, #21) fallback if drift appears
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.backbone_pt import HybridKVCache
from hl2c_adapter.training.losses import chunked_ce_and_top64_self_kd


@dataclass
class StageAConfig:
    lr: float = 2e-4
    weight_decay: float = 0.01
    chunk_size: int = 512
    lambda_kd: float = 0.0  # Pure L_CE_next by default (<= 0.05 optional anchor)
    max_grad_norm: float = 1.0
    num_loops: int = 2
    max_general_delta_ppl: float = 0.5  # Gate B drift threshold for optional Coda #20/#21 LoRA
    lm_chunk_size: int = 128
    use_grad_checkpointing: bool = False


def get_stage_a_parameters(model: SubDAGLoopModel) -> List[torch.nn.Parameter]:
    """Activate ONLY OrthoInj and Pass-Gated LoRA parameters during Stage A."""
    params: List[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if name.startswith(("orthoinj.", "lora_modules.")):
            p.requires_grad_(True)
            params.append(p)
        else:
            p.requires_grad_(False)
    return params


def stage_a_train_step(
    model: SubDAGLoopModel,
    optimizer: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    cfg: StageAConfig,
    zero_grad: bool = True,
    do_step: bool = True,
    loss_scale: float = 1.0,
) -> Dict[str, float]:
    """Run one chunked Stage A step with exact 3-tap cross-chunk carry-over and R=2 shared KV/State."""
    model.train()
    if zero_grad:
        optimizer.zero_grad(set_to_none=True)
    bsz, seq_len = input_ids.shape
    cache = HybridKVCache(model.text_cfg, n_sink=model.adapter_cfg.n_sink, t_keep=model.adapter_cfg.t_keep)
    teacher_cache = (
        HybridKVCache(model.text_cfg, n_sink=model.adapter_cfg.n_sink, t_keep=model.adapter_cfg.t_keep)
        if cfg.lambda_kd > 0.0
        else None
    )

    total_ce = 0.0
    total_kd = 0.0
    n_chunks = 0
    n_total_chunks = max(1, math.ceil(seq_len / cfg.chunk_size))

    for start in range(0, seq_len, cfg.chunk_size):
        end = min(start + cfg.chunk_size, seq_len)
        inp_c = input_ids[:, start:end]
        tgt_c = target_ids[:, start:end]
        pos_c = torch.arange(start, end, device=input_ids.device).unsqueeze(0).expand(bsz, -1)

        out_s = model(
            inp_c,
            position_ids=pos_c,
            cache=cache,
            subdag_buffer=None,  # M_DAG strictly empty in Stage A
            num_loops=cfg.num_loops,
            compute_logits=False,
            use_grad_checkpointing=cfg.use_grad_checkpointing,
        )

        teacher_h23 = None
        if cfg.lambda_kd > 0.0 and teacher_cache is not None:
            with torch.no_grad():
                out_t = model(
                    inp_c,
                    position_ids=pos_c,
                    cache=teacher_cache,
                    subdag_buffer=None,
                    num_loops=1,
                    compute_logits=False,
                )
                teacher_h23 = out_t.h23

        ce_loss, kd_loss = chunked_ce_and_top64_self_kd(
            out_s.h23,
            teacher_h23,
            model.backbone.lm_head,
            tgt_c,
            chunk_size=cfg.chunk_size,
            lambda_kd=cfg.lambda_kd,
            lm_chunk_size=cfg.lm_chunk_size,
        )
        chunk_loss = (ce_loss + cfg.lambda_kd * kd_loss) * (loss_scale / n_total_chunks)
        if chunk_loss.requires_grad:
            chunk_loss.backward()
        cache.detach_all_states()

        total_ce += float(ce_loss.item())
        total_kd += float(kd_loss.item())
        n_chunks += 1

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
        "loss_ce": total_ce / max(1, n_chunks),
        "loss_kd": total_kd / max(1, n_chunks),
        "grad_norm": grad_norm,
    }


@torch.no_grad()
def evaluate_gate_b_general_drift(
    model: SubDAGLoopModel,
    eval_ids: torch.Tensor,
    eval_targets: torch.Tensor,
) -> Dict[str, float]:
    """Compare R=1 Stock vs. R=2 Shared-KV/State general-text PPL to monitor Coda drift (Gate B)."""
    model.eval()
    out_r1 = model(eval_ids, num_loops=1, subdag_buffer=None)
    out_r2 = model(eval_ids, num_loops=2, subdag_buffer=None)
    nll_r1 = F.cross_entropy(out_r1.logits.reshape(-1, out_r1.logits.shape[-1]), eval_targets.reshape(-1), ignore_index=-100)
    nll_r2 = F.cross_entropy(out_r2.logits.reshape(-1, out_r2.logits.shape[-1]), eval_targets.reshape(-1), ignore_index=-100)
    ppl_r1 = float(torch.exp(nll_r1).item())
    ppl_r2 = float(torch.exp(nll_r2).item())
    return {
        "ppl_r1_stock": ppl_r1,
        "ppl_r2_shared": ppl_r2,
        "delta_ppl": ppl_r2 - ppl_r1,
    }
