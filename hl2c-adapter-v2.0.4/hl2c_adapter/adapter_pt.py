"""H-L2C-Adapter v2.0.4 trainable modules and 4-Stage SubDAGLoopModel.

Implements:
- OrthoInj / WorkspaceEntry (entry_rank=128, exact Parcae lambda=softplus(Delta)*alpha, alpha_inj=0.05; BUG-07 fix)
- Pass-Gated LoRA (r=16, B=0, gamma_{t=0}=0, gamma_{t>=1}=1.0 across 34 core gates; optional Coda #20/#21)
- CrossAttn_DAG (4Q/2KV default, RecurrenceGate, global-ID edge priority guarded to t>=1, V_sub=0 OOD guard; BUG-09 fix)
- DualCompressor (hard-split Layer #11 static vs Layer #23 session compression)
- Complete 4-State Truth Table (R in {1,2,3} x M_DAG in {empty, populated}) with bit-exact R=1 empty-MDAG bypass
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hl2c_adapter.backbone_pt import HybridKVCache, Qwen3_5RMSNorm, Qwen3_5TextBackbone
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_adapter.subdag_memory import SpecTempSimHash256, SubDAGBuffer


class OrthoInjWorkspaceEntry(nn.Module):
    """Eq. (1) Identity-Anchored OrthoInj with locked entry_rank=128 and Parcae (Delta, alpha).

    BUG-07 fix:
    - Parameterizes lambda = softplus(parcae_delta) * parcae_alpha with
      parcae_delta init = ln(e - 1) (so softplus(delta) = 1.0) and parcae_alpha init = 1/sqrt(5),
      matching Table 2's 4,096 Parcae params and lambda_i = 1/sqrt(5) exactly.
    - Hard-locks alpha_inj_init = 0.05 (> 0) so Step-0 gradients through h_t and lambda are non-zero.
    """

    def __init__(self, hidden_size: int, entry_rank: int = 128, alpha_inj_init: float = 0.05, eps: float = 1e-6) -> None:
        super().__init__()
        if alpha_inj_init <= 0.0:
            raise ValueError("alpha_inj_init must be strictly > 0 (BUG-07).")
        self.hidden_size = hidden_size
        self.entry_rank = entry_rank
        self.eps = eps

        self.a_in = nn.Parameter(torch.empty(entry_rank, hidden_size))
        self.b_in = nn.Parameter(torch.zeros(hidden_size, entry_rank))
        nn.init.kaiming_uniform_(self.a_in, a=math.sqrt(5))

        self.g_inj = nn.Parameter(torch.ones(hidden_size))
        # Parcae Delta, alpha (2 * hidden_size = 4,096 params at d=2048)
        inv_sp_1 = math.log(math.e - 1.0)
        self.parcae_delta = nn.Parameter(torch.full((hidden_size,), inv_sp_1))
        self.parcae_alpha = nn.Parameter(torch.full((hidden_size,), 1.0 / math.sqrt(5.0)))
        self.alpha_inj = nn.Parameter(torch.tensor(float(alpha_inj_init)))

    def forward(self, h11: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
        dtype = h11.dtype
        # Compute full OrthoInj in FP32 so BF16/FP16 frozen backbone + FP32 adapter works seamlessly
        h11_fp32 = h11.float()
        delta_in = F.linear(F.linear(h11_fp32, self.a_in.float()), self.b_in.float())
        q0_fp32 = h11_fp32 + self.g_inj.float() * delta_in

        # FP32 orthogonal projection (Eq. 1)
        lam = F.softplus(self.parcae_delta.float()) * self.parcae_alpha.float()
        v = lam * h_t.float()
        dot = (q0_fp32 * v).sum(dim=-1, keepdim=True)
        denom = (q0_fp32 * q0_fp32).sum(dim=-1, keepdim=True) + self.eps
        v_orth = v - (dot / denom) * q0_fp32
        zeta = q0_fp32 + self.alpha_inj.float() * v_orth
        return zeta.to(dtype)


class PassGatedLoRALinear(nn.Module):
    """Eq. (2) Pass-Gated LoRA: gamma_{t=0} === 0, B|_{init} = 0, gamma_{t>=1}|_{init} = 1.0."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 16,
        gamma_init: float = 1.0,
        untie_r3_gates: bool = False,
    ) -> None:
        super().__init__()
        if gamma_init == 0.0:
            raise ValueError("Cannot initialize B=0 and gamma_{t>=1}=0 simultaneously (saddle point).")
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.untie_r3_gates = untie_r3_gates

        self.lora_a = nn.Parameter(torch.empty(rank, in_features))
        self.lora_b = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        n_gates = 2 if untie_r3_gates else 1
        self.gamma = nn.Parameter(torch.full((n_gates,), float(gamma_init)))

    def forward(self, x: torch.Tensor, pass_idx: int) -> torch.Tensor:
        if pass_idx == 0:
            return torch.zeros((*x.shape[:-1], self.out_features), device=x.device, dtype=x.dtype)
        # Mixed-precision safe: run FP32 LoRA math even when frozen backbone activations are BF16/FP16
        gate_idx = min(pass_idx - 1, self.gamma.shape[0] - 1)
        h = F.linear(x.float(), self.lora_a.float())
        delta = F.linear(h, self.lora_b.float())
        return (self.gamma[gate_idx].float() * delta).to(x.dtype)


class DualCompressor(nn.Module):
    """Hard-split dual compression: Layer #11 static retrieval vs Layer #23 working-session gists."""

    def __init__(self, hidden_size: int = 2048, d_dag: int = 768, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm_static = Qwen3_5RMSNorm(hidden_size, eps=eps)
        self.w_comp_static = nn.Linear(hidden_size, d_dag, bias=False)

        self.norm_sess = Qwen3_5RMSNorm(hidden_size, eps=eps)
        self.w_comp_sess = nn.Linear(hidden_size, d_dag, bias=False)

        # Learnable null anchor u_null (slot 0) and scalar edge-priority bias gamma_edge (init 0)
        self.u_null = nn.Parameter(torch.zeros(d_dag))
        self.gamma_edge = nn.Parameter(torch.tensor(0.0))

    def compress_static(self, h11_pooled: torch.Tensor) -> torch.Tensor:
        w_dtype = self.w_comp_static.weight.dtype
        return self.w_comp_static(self.norm_static(h11_pooled.to(w_dtype)))

    def compress_session(self, h23_chunk_end: torch.Tensor) -> torch.Tensor:
        w_dtype = self.w_comp_sess.weight.dtype
        return self.w_comp_sess(self.norm_sess(h23_chunk_end.to(w_dtype)))


@dataclass
class CrossAttnStepOutput:
    hidden_states: torch.Tensor
    attn_logits: torch.Tensor          # [B, T, M_slots] head-averaged masked logits
    ptr_logits: torch.Tensor           # [B, T, M_slots] head-averaged valid-slot logits for smooth L_ptr
    attn_probs: torch.Tensor           # [B, T, M_slots] head-averaged probabilities
    selected_static_slots: torch.Tensor  # [B, T, k_beam] top-k static slot indices


class CrossAttnDAG(nn.Module):
    """Locked 4Q/2KV CrossAttn_DAG + pure-residual RecurrenceGate (solely after Layer #19)."""

    def __init__(self, text_cfg: Qwen35TextConfig, adapter_cfg: HL2CAdapterConfig) -> None:
        super().__init__()
        self.d = text_cfg.hidden_size
        self.d_dag = adapter_cfg.d_dag
        self.n_q = adapter_cfg.cross_attn_q_heads
        self.n_kv = adapter_cfg.cross_attn_kv_heads
        self.n_rep = self.n_q // self.n_kv
        self.d_h = adapter_cfg.cross_attn_head_dim
        self.cfg = adapter_cfg

        self.input_norm = Qwen3_5RMSNorm(self.d, eps=text_cfg.rms_norm_eps)
        self.w_q = nn.Linear(self.d, self.n_q * self.d_h, bias=False)
        self.w_k = nn.Linear(self.d_dag, self.n_kv * self.d_h, bias=False)
        self.w_v = nn.Linear(self.d_dag, self.n_kv * self.d_h, bias=False)
        self.w_o = nn.Linear(self.n_q * self.d_h, self.d, bias=False)
        nn.init.zeros_(self.w_o.weight)  # Pure residual identity at Step 0

        self.q_norm = Qwen3_5RMSNorm(self.d_h, eps=text_cfg.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.d_h, eps=text_cfg.rms_norm_eps)

        # Pure-residual RecurrenceGate: W_g in R^{1 x 2D}, b_g = -2.0
        self.gate_proj = nn.Linear(2 * self.d, 1, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, adapter_cfg.recurrence_gate_bias_init)

    def _build_candidate_mask(
        self,
        buffer: SubDAGBuffer,
        bsz: int,
        seq_len: int,
        pass_idx: int,
        prev_selected_slots: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Build Eq. (6)-(7) boolean candidate mask [B, T, M_slots] over static + S_active."""
        cfg = self.cfg
        m = cfg.mdag_slots
        device = buffer.slots.device
        allowed = torch.zeros((bsz, seq_len, m), device=device, dtype=torch.bool)

        # Working-session slots S_active are always unioned into C_t when valid
        sess_valid = buffer.slot_valid[:, cfg.session_slot_start : cfg.session_slot_end]  # [B, 24]
        allowed[:, :, cfg.session_slot_start : cfg.session_slot_end] = sess_valid.unsqueeze(1)

        for b in range(bsz):
            v_sub = int(buffer.v_sub_count[b].item())
            if v_sub == 0:
                # V_sub = 0 OOD guard (BUG-09): always unmask slot 0 (null anchor)
                allowed[b, :, 0] = True
            elif pass_idx == 0 or prev_selected_slots is None:
                p_valid = buffer.slot_valid[b, cfg.static_parent_start : cfg.static_parent_end]
                allowed[b, :, cfg.static_parent_start : cfg.static_parent_end] = p_valid.unsqueeze(0)
            else:
                # Pass t >= 1: C^{static}_{t,j} = U^{static}_{t-1,j} U Neighbors_static(U^{static}_{t-1,j})
                sel = prev_selected_slots[b]  # [T, k_beam]
                # Unmask selected parent slots themselves
                for k_i in range(sel.shape[1]):
                    p_slots = sel[:, k_i]  # [T]
                    valid_p = (p_slots >= cfg.static_parent_start) & (p_slots < cfg.static_parent_end)
                    if valid_p.any():
                        t_idx = torch.nonzero(valid_p, as_tuple=False).squeeze(-1)
                        ps = p_slots[t_idx]
                        allowed[b, t_idx, ps] = True
                        if cfg.mdag_slots >= 128:
                            # Alt B deterministic child offsets: parent slot p -> 16 + 4*(p-1) + {0..3}
                            base_c = cfg.static_child_start + (ps - 1) * cfg.max_children_per_parent
                            for off in range(cfg.max_children_per_parent):
                                cs = base_c + off
                                is_v = buffer.slot_valid[b, cs]
                                allowed[b, t_idx[is_v], cs[is_v]] = True
                        else:
                            # Legacy 64-slot mode: match children in slots 16..31 by parent_gid
                            sel_gids = buffer.slot_to_global_id[b, ps]  # [n_valid]
                            child_range = torch.arange(cfg.static_child_start, cfg.static_child_end, device=device)
                            child_pgids = buffer.slot_parent_gid[b, child_range]  # [16]
                            child_v = buffer.slot_valid[b, child_range]
                            match = (sel_gids.unsqueeze(1) == child_pgids.unsqueeze(0)) & child_v.unsqueeze(0)
                            # Scatter matched child slots into allowed[b, t_idx, child_range]
                            allowed[b, t_idx.unsqueeze(1), child_range.unsqueeze(0)] |= match

            # Ultimate NaN guard: ensure every token has at least one unmasked slot (slot 0)
            empty_rows = ~allowed[b].any(dim=-1)
            if empty_rows.any():
                allowed[b, empty_rows, 0] = True
        return allowed

    def forward(
        self,
        x: torch.Tensor,
        buffer: SubDAGBuffer,
        compressor: DualCompressor,
        pass_idx: int,
        prev_selected_slots: Optional[torch.Tensor] = None,
        k_beam_override: Optional[int] = None,
    ) -> CrossAttnStepOutput:
        orig_dtype = x.dtype
        w_dtype = self.w_q.weight.dtype
        xw = x.to(w_dtype)
        bsz, seq_len, _ = xw.shape
        m = self.cfg.mdag_slots
        k_beam = k_beam_override if k_beam_override is not None else self.cfg.k_beam

        # Inject learnable null anchor u_null into slot 0 without mutating buffer in-place for autograd safety
        mem = buffer.slots.to(w_dtype).clone()
        mem[:, 0, :] = compressor.u_null.to(w_dtype)

        normed = self.input_norm(xw)
        q = self.q_norm(self.w_q(normed).view(bsz, seq_len, self.n_q, self.d_h)).transpose(1, 2)  # [B, n_q, T, d_h]
        k = self.k_norm(self.w_k(mem).view(bsz, m, self.n_kv, self.d_h)).transpose(1, 2)          # [B, n_kv, M, d_h]
        v = self.w_v(mem).view(bsz, m, self.n_kv, self.d_h).transpose(1, 2).clone()               # [B, n_kv, M, d_h]
        # Enforce strict V_sub[0] = 0 for null abstention sink even when u_null key is learned non-zero
        v[:, :, 0, :] = 0.0

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # Eq. (5) scaled dot-product logits: [B, n_q, T, M]
        logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.d_h)

        # BUG-09 fix: Global-ID parent_id edge priority active strictly when pass_idx >= 1
        if pass_idx >= 1 and prev_selected_slots is not None:
            # prev_selected_slots: [B, T, k_beam] -> look up global IDs via slot_to_global_id[B, M]
            flat_sel = prev_selected_slots.clamp(min=0, max=m - 1)
            sel_gids = torch.gather(
                buffer.slot_to_global_id.unsqueeze(1).expand(bsz, seq_len, m),
                dim=2,
                index=flat_sel,
            )  # [B, T, k_beam]
            # Check membership for working-session slots S_active
            sess_start, sess_end = self.cfg.session_slot_start, self.cfg.session_slot_end
            sess_pgids = buffer.slot_parent_gid[:, sess_start:sess_end]  # [B, 24]
            sess_valid = buffer.slot_valid[:, sess_start:sess_end]       # [B, 24]
            # [B, T, 24, k_beam]
            hit = (
                (sess_pgids.unsqueeze(1).unsqueeze(-1) == sel_gids.unsqueeze(2))
                & (sess_pgids.unsqueeze(1).unsqueeze(-1) >= 0)
                & sess_valid.unsqueeze(1).unsqueeze(-1)
            ).any(dim=-1)  # [B, T, 24]
            edge_bonus = torch.zeros((bsz, seq_len, m), device=x.device, dtype=torch.float32)
            edge_bonus[:, :, sess_start:sess_end] = hit.float() * compressor.gamma_edge.float()
            logits = logits + edge_bonus.unsqueeze(1)

        cand_mask = self._build_candidate_mask(buffer, bsz, seq_len, pass_idx, prev_selected_slots)
        masked_logits = logits.masked_fill(~cand_mask.unsqueeze(1), float("-inf"))
        probs = F.softmax(masked_logits, dim=-1)  # [B, n_q, T, M]

        attn_out = torch.matmul(probs.to(v.dtype), v)  # [B, n_q, T, d_h]
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.n_q * self.d_h)
        delta_dag = self.w_o(attn_out)

        # Eq. (4) pure-residual RecurrenceGate (computed in adapter weight dtype, returned in backbone dtype)
        gate = torch.sigmoid(self.gate_proj(torch.cat([xw, delta_dag], dim=-1)))
        y = (xw + gate * delta_dag).to(orig_dtype)

        # Head-averaged routing probabilities for Eq. (7) Top-k_beam static selection & smooth L_ptr
        mean_logits = masked_logits.mean(dim=1)  # [B, T, M]
        # Valid-slot logits for L_ptr avoid -inf clamp cliffs before pass t=0 converges
        valid_mask = buffer.slot_valid.unsqueeze(1).expand(bsz, seq_len, m)
        ptr_logits = logits.mean(dim=1).masked_fill(~valid_mask, float("-inf"))
        mean_probs = probs.mean(dim=1)           # [B, T, M]

        # Restrict Top-k selection to static candidate slots C^{static}_{t,j}
        static_mask = cand_mask.clone()
        static_mask[:, :, self.cfg.session_slot_start : self.cfg.session_slot_end] = False
        static_scores = mean_probs.masked_fill(~static_mask, -1.0)
        k_eff = min(k_beam, m)
        _, top_slots = torch.topk(static_scores, k=k_eff, dim=-1)  # [B, T, k_eff]

        return CrossAttnStepOutput(
            hidden_states=y,
            attn_logits=mean_logits,
            ptr_logits=ptr_logits,
            attn_probs=mean_probs,
            selected_static_slots=top_slots,
        )


@dataclass
class SubDAGForwardOutput:
    logits: torch.Tensor
    h11: torch.Tensor
    h23: torch.Tensor
    cross_attn_outputs: List[CrossAttnStepOutput]


class SubDAGLoopModel(nn.Module):
    """Complete 4-Stage H-L2C-Adapter v2.0.4 over 100% Frozen Qwen/Qwen3.5-2B."""

    def __init__(self, text_cfg: Qwen35TextConfig, adapter_cfg: HL2CAdapterConfig) -> None:
        super().__init__()
        adapter_cfg.validate()
        self.text_cfg = text_cfg
        self.adapter_cfg = adapter_cfg

        # Frozen Stage 0/1/2/3 backbone
        self.backbone = Qwen3_5TextBackbone(text_cfg)
        self.backbone.freeze_backbone()

        # Trainable Module 1: OrthoInj / WorkspaceEntry before Layer #12
        self.orthoinj = OrthoInjWorkspaceEntry(
            hidden_size=text_cfg.hidden_size,
            entry_rank=adapter_cfg.entry_rank,
            alpha_inj_init=adapter_cfg.alpha_inj_init,
            eps=adapter_cfg.orthoinj_eps,
        )

        # Trainable Module 2: Pass-Gated LoRA (r=16) on Core [12..19] (+ optional Coda #20, #21)
        self.lora_modules = nn.ModuleDict()
        target_layers = list(range(adapter_cfg.core_start, adapter_cfg.core_end))
        if adapter_cfg.enable_coda_lora:
            target_layers.extend(adapter_cfg.coda_lora_layers)

        d = text_cfg.hidden_size
        dff = text_cfg.intermediate_size
        for idx in target_layers:
            ltype = text_cfg.layer_types[idx]
            layer_loras = nn.ModuleDict()
            if ltype == "full_attention":
                q_out = text_cfg.num_attention_heads * text_cfg.head_dim * (2 if text_cfg.attn_output_gate else 1)
                o_in = text_cfg.num_attention_heads * text_cfg.head_dim
                # K, V projections strictly banned
                layer_loras["q_proj"] = PassGatedLoRALinear(d, q_out, adapter_cfg.lora_rank, adapter_cfg.lora_gamma_init, adapter_cfg.untie_r3_gates)
                layer_loras["o_proj"] = PassGatedLoRALinear(o_in, d, adapter_cfg.lora_rank, adapter_cfg.lora_gamma_init, adapter_cfg.untie_r3_gates)
            else:
                # in_proj_kv, in_proj_a, in_proj_b strictly banned; in_proj_z frozen by default
                layer_loras["out_proj"] = PassGatedLoRALinear(text_cfg.linear_value_dim, d, adapter_cfg.lora_rank, adapter_cfg.lora_gamma_init, adapter_cfg.untie_r3_gates)
            layer_loras["gate_proj"] = PassGatedLoRALinear(d, dff, adapter_cfg.lora_rank, adapter_cfg.lora_gamma_init, adapter_cfg.untie_r3_gates)
            layer_loras["up_proj"] = PassGatedLoRALinear(d, dff, adapter_cfg.lora_rank, adapter_cfg.lora_gamma_init, adapter_cfg.untie_r3_gates)
            layer_loras["down_proj"] = PassGatedLoRALinear(dff, d, adapter_cfg.lora_rank, adapter_cfg.lora_gamma_init, adapter_cfg.untie_r3_gates)
            self.lora_modules[str(idx)] = layer_loras

        # Trainable Module 3: CrossAttn_DAG (4Q/2KV) + RecurrenceGate solely after Layer #19
        self.cross_attn_dag = CrossAttnDAG(text_cfg, adapter_cfg)

        # Trainable Module 4: Dual Compression (#11 static & #23 session) + u_null + gamma_edge
        self.compressor = DualCompressor(text_cfg.hidden_size, adapter_cfg.d_dag, eps=text_cfg.rms_norm_eps)

        # Frozen SpecTemp-SimHash256 (not trainable)
        self.lsh = SpecTempSimHash256(text_cfg.hidden_size, adapter_cfg.lsh_bits)

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _get_layer_lora_hooks(self, layer_idx: int) -> Optional[Dict[str, nn.Module]]:
        key = str(layer_idx)
        if key not in self.lora_modules:
            return None
        return dict(self.lora_modules[key].items())

    def forward_prelude(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        cache: Optional[HybridKVCache] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, HybridKVCache]:
        """Execute Stage 0 Frozen Prelude [0..11] and return (h11, cos, sin, cache).

        Enables boundary steps and prefill to run AVX2 1-Phase prefetch from Layer #11
        BEFORE Stage 1 Core Layer #19 CrossAttn_DAG executes.
        """
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        if cache is None:
            cache = HybridKVCache(self.text_cfg, n_sink=self.adapter_cfg.n_sink, t_keep=self.adapter_cfg.t_keep)
        if position_ids is None:
            start_pos = cache.total_seen_tokens
            position_ids = (
                torch.arange(start_pos, start_pos + seq_len, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bsz, -1)
            )
        h = self.backbone.embed_tokens(input_ids)
        cos, sin = self.backbone.rotary_emb(position_ids, h.dtype)
        # Prelude [0..11] is 100% frozen with discrete token inputs -> no autograd graph needed
        with torch.no_grad():
            for idx in range(0, self.adapter_cfg.prelude_end):
                h = self.backbone.layers[idx](h, cos, sin, cache, pass_idx=0)
        return h, cos, sin, cache

    def forward_core_and_coda(
        self,
        h11: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: HybridKVCache,
        subdag_buffer: Optional[SubDAGBuffer] = None,
        num_loops: Optional[int] = None,
        k_beam_override: Optional[int] = None,
        compute_logits: bool = True,
        use_grad_checkpointing: bool = False,
    ) -> SubDAGForwardOutput:
        """Execute Stage 1 Core [12..19] + Stage 2 Coda [20..23] + Stage 3 lm_head."""
        _, seq_len, _ = h11.shape
        device = h11.device
        R = self.adapter_cfg.default_loops if num_loops is None else num_loops
        if R < 1:
            raise ValueError(f"num_loops R must be >= 1, got {R}")

        mdag_populated = subdag_buffer is not None and subdag_buffer.is_populated()
        need_pass0_snapshot = (R >= 2) and (seq_len > 1)
        use_ckpt = bool(use_grad_checkpointing and self.training and torch.is_grad_enabled())

        # Stage 1: Wrapped Looped Core [12..19] governed by the 4-State Truth Table
        # State (R=1, M_DAG empty) completely bypasses OrthoInj, LoRA, and CrossAttn_DAG -> bit-exact max|dlogits|=0.0
        cross_outputs: List[CrossAttnStepOutput] = []
        prev_selected: Optional[torch.Tensor] = None
        h_core = h11

        for pass_idx in range(R):
            if pass_idx >= 1:
                h_in = self.orthoinj(h11, h_core)
            else:
                h_in = h11

            h_cur = h_in
            for idx in range(self.adapter_cfg.core_start, self.adapter_cfg.core_end):
                lora_hooks = self._get_layer_lora_hooks(idx) if pass_idx >= 1 else None
                post_mixer_hook = None
                if idx == self.adapter_cfg.core_end - 1 and mdag_populated:
                    assert subdag_buffer is not None

                    def _run_cross_attn(
                        h_post_mixer: torch.Tensor,
                        _p: int = pass_idx,
                        _prev: Optional[torch.Tensor] = prev_selected,
                    ) -> torch.Tensor:
                        ca_out = self.cross_attn_dag(
                            h_post_mixer,
                            subdag_buffer,
                            self.compressor,
                            pass_idx=_p,
                            prev_selected_slots=_prev,
                            k_beam_override=k_beam_override,
                        )
                        cross_outputs.append(ca_out)
                        return ca_out.hidden_states

                    post_mixer_hook = _run_cross_attn

                rec_snap = pass_idx == 0 and need_pass0_snapshot
                layer_mod = self.backbone.layers[idx]
                if pass_idx == 0 and post_mixer_hook is None and not h_cur.requires_grad:
                    # Pass 0 before Layer #19 has zero trainable modules -> skip autograd tape
                    with torch.no_grad():
                        h_cur = layer_mod(
                            h_cur,
                            cos,
                            sin,
                            cache,
                            pass_idx=pass_idx,
                            lora_hooks=None,
                            post_mixer_hook=None,
                            record_pass0_snapshot=rec_snap,
                        )
                elif use_ckpt and post_mixer_hook is None and pass_idx >= 1:
                    # Pass t>=1 is strictly read-only on cache -> safe to activation-checkpoint
                    def _ckpt_layer(
                        x_in: torch.Tensor,
                        _mod: nn.Module = layer_mod,
                        _p: int = pass_idx,
                        _lh: Optional[Dict[str, nn.Module]] = lora_hooks,
                    ) -> torch.Tensor:
                        return _mod(
                            x_in, cos, sin, cache, pass_idx=_p, lora_hooks=_lh, post_mixer_hook=None
                        )

                    h_cur = torch.utils.checkpoint.checkpoint(_ckpt_layer, h_cur, use_reentrant=False)
                else:
                    h_cur = layer_mod(
                        h_cur,
                        cos,
                        sin,
                        cache,
                        pass_idx=pass_idx,
                        lora_hooks=lora_hooks,
                        post_mixer_hook=post_mixer_hook,
                        record_pass0_snapshot=rec_snap,
                    )
            h_core = h_cur
            if cross_outputs and mdag_populated:
                prev_selected = cross_outputs[-1].selected_static_slots

        if need_pass0_snapshot and not use_ckpt:
            cache.clear_pass0_snapshots()

        # Stage 2: Frozen Vertical Coda [20..23] (always pass_idx=0 for state updates; optional Coda LoRA gated via lora_pass_idx)
        h_coda = h_core
        coda_lora_pass = 1 if (R >= 2 and self.adapter_cfg.enable_coda_lora) else 0
        for idx in range(self.adapter_cfg.core_end, self.text_cfg.num_hidden_layers):
            lora_hooks = self._get_layer_lora_hooks(idx) if coda_lora_pass >= 1 else None
            h_coda = self.backbone.layers[idx](
                h_coda, cos, sin, cache, pass_idx=0, lora_hooks=lora_hooks, lora_pass_idx=coda_lora_pass
            )

        h23 = self.backbone.norm(h_coda)
        cache.total_seen_tokens += seq_len

        # Stage 3: Native lm_head
        logits = self.backbone.lm_head(h23) if compute_logits else torch.empty(0, device=device)
        return SubDAGForwardOutput(
            logits=logits,
            h11=h11,
            h23=h23,
            cross_attn_outputs=cross_outputs,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        cache: Optional[HybridKVCache] = None,
        subdag_buffer: Optional[SubDAGBuffer] = None,
        num_loops: Optional[int] = None,
        k_beam_override: Optional[int] = None,
        compute_logits: bool = True,
        use_grad_checkpointing: bool = False,
    ) -> SubDAGForwardOutput:
        """Execute the 4-Stage SubDAG-Loop pipeline honoring the 4-State Truth Table."""
        h11, cos, sin, cache = self.forward_prelude(input_ids, position_ids=position_ids, cache=cache)
        return self.forward_core_and_coda(
            h11,
            cos,
            sin,
            cache,
            subdag_buffer=subdag_buffer,
            num_loops=num_loops,
            k_beam_override=k_beam_override,
            compute_logits=compute_logits,
            use_grad_checkpointing=use_grad_checkpointing,
        )
