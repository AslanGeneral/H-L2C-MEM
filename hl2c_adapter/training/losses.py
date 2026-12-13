"""Stage-decoupled losses, chunked 512-tok Top-64 Self-KD, pointer supervision, and checkpointing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hl2c_adapter.adapter_pt import SubDAGLoopModel


def chunked_ce_and_top64_self_kd(
    student_h23: torch.Tensor,          # [B, T, D]
    teacher_h23: Optional[torch.Tensor],# [B, T, D] detached R=1 Full-KV teacher (0 GB extra weights)
    lm_head: nn.Linear,
    target_ids: torch.Tensor,           # [B, T]
    chunk_size: int = 512,
    lambda_kd: float = 0.5,
    top_k: int = 64,
    ignore_index: int = -100,
    lm_chunk_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sub-chunked lm_head + CE + Top-64 forward KL Self-KD (caps peak FP32 logit VRAM on 248K vocab)."""
    bsz, seq_len, _ = student_h23.shape
    ce_sum = torch.zeros((), device=student_h23.device, dtype=torch.float32)
    kd_sum = torch.zeros((), device=student_h23.device, dtype=torch.float32)
    valid_tokens = 0
    step_c = min(max(1, chunk_size), max(1, lm_chunk_size))

    for start in range(0, seq_len, step_c):
        end = min(start + step_c, seq_len)
        hs = student_h23[:, start:end, :]
        tg = target_ids[:, start:end]
        mask = tg != ignore_index
        n_valid = int(mask.sum().item())
        if n_valid == 0:
            continue
        valid_tokens += n_valid

        logits_s = lm_head(hs.to(lm_head.weight.dtype)).float()  # [B, C, V]
        ce_chunk = F.cross_entropy(
            logits_s.reshape(-1, logits_s.shape[-1]),
            tg.reshape(-1),
            ignore_index=ignore_index,
            reduction="sum",
        )
        ce_sum = ce_sum + ce_chunk

        if teacher_h23 is not None and lambda_kd > 0.0:
            with torch.no_grad():
                ht = teacher_h23[:, start:end, :]
                logits_t = lm_head(ht.to(lm_head.weight.dtype)).float()
                k_eff = min(top_k, logits_t.shape[-1])
                top_vals, top_idx = torch.topk(logits_t, k=k_eff, dim=-1)
                p_t_top = F.softmax(top_vals, dim=-1)
                log_p_t_top = F.log_softmax(top_vals, dim=-1)

            s_top = torch.gather(logits_s, dim=-1, index=top_idx)
            log_p_s_top = F.log_softmax(s_top, dim=-1)
            kl_tok = (p_t_top * (log_p_t_top - log_p_s_top)).sum(dim=-1)  # [B, C]
            kd_sum = kd_sum + (kl_tok * mask.float()).sum()

    denom = max(1, valid_tokens)
    return ce_sum / denom, kd_sum / denom


def pointer_supervision_loss(
    attn_logits: torch.Tensor,   # [B, T, M_slots]
    target_slots: torch.Tensor,  # [B, T] integer slot indices OR [B, T, M_slots] multi-hop target distribution
    ignore_index: int = -100,
) -> torch.Tensor:
    """Eq. (12) L_ptr cross-entropy over CrossAttn_DAG routing logits (supports single-hop & multi-hop targets)."""
    m_slots = attn_logits.shape[-1]
    flat_logits = attn_logits.reshape(-1, m_slots).float()

    if target_slots.ndim == 3:
        # Multi-hop soft/multi-hot target distribution [B, T, M_slots]; rows summing to 0 are ignored
        flat_dist = target_slots.reshape(-1, m_slots).float()
        row_sums = flat_dist.sum(dim=-1)
        valid = row_sums > 0.0
        if not valid.any():
            return torch.zeros((), device=attn_logits.device, dtype=torch.float32)
        safe_logits = flat_logits[valid].clamp(min=-1e4)
        norm_targets = flat_dist[valid] / row_sums[valid].unsqueeze(-1)
        log_probs = F.log_softmax(safe_logits, dim=-1)
        return -(norm_targets * log_probs).sum(dim=-1).mean()

    flat_targets = target_slots.reshape(-1)
    valid = flat_targets != ignore_index
    if not valid.any():
        return torch.zeros((), device=attn_logits.device, dtype=torch.float32)
    # Guard against masked -inf on target slots due to dataset edge cases
    safe_logits = flat_logits[valid].clamp(min=-1e4)
    return F.cross_entropy(safe_logits, flat_targets[valid])


def k_beam_warmup(step: int, warmup_steps: int, start_k: int = 15, end_k: int = 4) -> int:
    """Linear k_beam warmup schedule (15 -> 4) for Stage B pointer convergence."""
    if warmup_steps <= 0 or step >= warmup_steps:
        return end_k
    frac = step / float(warmup_steps)
    return max(end_k, int(round(start_k - frac * (start_k - end_k))))


def save_adapter_checkpoint(
    model: SubDAGLoopModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    out_path: str | Path,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Save trainable adapter weights + AdamW optimizer state (~175.5 MB uncompressed at 12.54M scale)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trainable_state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if not k.startswith("backbone.")
    }
    payload = {
        "step": step,
        "adapter_state_dict": trainable_state,
        "optimizer_state_dict": optimizer.state_dict(),
        "adapter_config": model.adapter_cfg.__dict__,
        "meta": extra_meta or {},
    }
    torch.save(payload, out_path)
    size_mb = out_path.stat().st_size / 1e6
    return {"path": str(out_path), "size_mb": round(size_mb, 3), "step": step}
