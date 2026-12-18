"""Sub-DAG Memory Buffer (v2.0.4 Alt B 128-slot default), 2-Tier Tree Builder, and SpecTemp-SimHash256.

Closes:
- BUG-01: 128-slot M_DAG (192.5 KiB/req) holds 15 parents + all 60 children at deterministic offsets
  16 + 4*(p-1) + {0..3}, restoring 100% leaf coverage and steady-state train-decode parity.
- BUG-02: Pre-compressed 768-dim static corpus storage eliminates inference-time GPU W_comp_static GEMMs.
- BUG-03: Automatic VRAM-resident fast path when corpus fits in VRAM, 2-tier CPU offload for N=10^4..10^6.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hl2c_adapter.config import HL2CAdapterConfig


@dataclass
class StaticGraphNode:
    """Single node in the 2-tier hierarchical external/evicted Sub-DAG corpus."""

    global_id: int
    parent_gid: int               # -1 for parent super-nodes; parent's global_id for child leaves
    is_parent: bool
    vec_768: torch.Tensor         # [d_dag] pre-compressed 768-dim BF16/FP16/FP32 vector (BUG-02 fix)
    vec_raw: Optional[torch.Tensor] = None  # optional raw 2048-dim Layer #11 vector (for Stage B grad)
    lsh_bits: Optional[np.ndarray] = None   # uint64[4] (256-bit signature) for parents
    child_gids: List[int] = field(default_factory=list)


class SpecTempSimHash256(nn.Module):
    """Frozen 2048 -> 256 hyperplane LSH with SpecTemp whitening and InfoNCE * R_orth fallback."""

    def __init__(self, hidden_size: int = 2048, lsh_bits: int = 256, seed: int = 42) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.lsh_bits = lsh_bits
        gen = torch.Generator().manual_seed(seed)
        w = torch.randn(hidden_size, lsh_bits, generator=gen) / math.sqrt(hidden_size)
        self.register_buffer("weight", w)

    @torch.no_grad()
    def fit_spectemp(
        self,
        corpus_h11: torch.Tensor,
        gamma: Optional[float] = None,
        seed: int = 42,
    ) -> float:
        """Offline SpecTemp spectral tempering folded into frozen W_LSH (2048 x 256).

        Applies W_LSH = U S^{-gamma/2} U^T R_orth where gamma is chosen via knee-point
        eigenspectrum tempering (default automatic knee in [0.25, 0.75]) and R_orth
        is a Haar-random orthogonal matrix preventing variance collapse into top bits.
        """
        x = corpus_h11.float()
        x = x - x.mean(dim=0, keepdim=True)
        # Compact SVD on centered Layer #11 embeddings
        cov = (x.T @ x) / max(1, x.shape[0] - 1)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        eigvals = torch.clamp(eigvals, min=1e-6)

        if gamma is None:
            # Local log-spectrum slope heuristic for knee-point tempering in [0.3, 0.7]
            log_ev = torch.log(eigvals.flip(0))
            ratio = (log_ev[0] - log_ev[min(63, len(log_ev) - 1)]) / (log_ev[0] - log_ev[-1] + 1e-6)
            gamma = float(torch.clamp(ratio, 0.3, 0.7).item())

        scale = eigvals.pow(-0.5 * gamma)
        whitener = (eigvecs * scale.unsqueeze(0)) @ eigvecs.T  # [D, D]

        # Random Gaussian + QR orthogonalization for balanced 256-bit projections
        gen = torch.Generator(device=x.device).manual_seed(seed)
        if self.hidden_size >= self.lsh_bits:
            proj = torch.randn(self.hidden_size, self.lsh_bits, generator=gen, device=x.device)
            q_proj, _ = torch.linalg.qr(proj, mode="reduced")  # [D, lsh_bits] orthonormal columns
        else:
            # Tight-frame union of independent Haar-random orthogonal blocks when D < lsh_bits (tiny tests)
            blocks = []
            for _ in range(math.ceil(self.lsh_bits / self.hidden_size)):
                b_mat = torch.randn(self.hidden_size, self.hidden_size, generator=gen, device=x.device)
                q_b, _ = torch.linalg.qr(b_mat, mode="reduced")
                blocks.append(q_b)
            q_proj = torch.cat(blocks, dim=1)[:, : self.lsh_bits]
        w_folded = whitener @ q_proj
        w_folded = F.normalize(w_folded, dim=0)
        self.weight.copy_(w_folded.to(self.weight.dtype))
        return gamma

    def fit_infonce_with_orth_rotation(
        self,
        queries: torch.Tensor,
        positives: torch.Tensor,
        steps: int = 200,
        lr: float = 3e-3,
        temperature: float = 0.07,
        seed: int = 42,
    ) -> float:
        """Fail-Fast fallback: train W_InfoNCE (D x 256), right-multiply by R_orth in O(256), then freeze."""
        device = queries.device
        w_param = nn.Parameter(self.weight.detach().float().clone().to(device))
        opt = torch.optim.AdamW([w_param], lr=lr, weight_decay=1e-4)
        q_in = F.normalize(queries.float(), dim=-1)
        p_in = F.normalize(positives.float(), dim=-1)

        final_loss = 0.0
        for _ in range(steps):
            opt.zero_grad()
            zq = F.normalize(q_in @ w_param, dim=-1)
            zp = F.normalize(p_in @ w_param, dim=-1)
            logits = (zq @ zp.T) / temperature
            labels = torch.arange(logits.shape[0], device=device)
            loss_nce = F.cross_entropy(logits, labels)
            # Bit-balance + orthogonality regularization
            gram = w_param.T @ w_param
            loss_orth = F.mse_loss(gram, torch.eye(self.lsh_bits, device=device))
            loss = loss_nce + 0.05 * loss_orth
            loss.backward()
            opt.step()
            final_loss = float(loss_nce.item())

        # Right-multiply by Haar-random R_orth in O(256) so variance spreads uniformly across all 256 bits
        with torch.no_grad():
            gen = torch.Generator(device=device).manual_seed(seed)
            g_mat = torch.randn(self.lsh_bits, self.lsh_bits, generator=gen, device=device)
            r_orth, r_upper = torch.linalg.qr(g_mat)
            signs = torch.sign(torch.diag(r_upper))
            signs[signs == 0] = 1.0
            r_orth = r_orth * signs.unsqueeze(0)
            w_final = w_param.detach() @ r_orth
            self.weight.copy_(w_final.to(self.weight.dtype))
        return final_loss

    @torch.no_grad()
    def hash_bits_packed(self, h11_pooled: torch.Tensor) -> np.ndarray:
        """Project RMSNorm(h11_pooled) -> 256-bit signature packed as uint64[..., 4]."""
        x = h11_pooled.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        proj = x @ self.weight.to(x.device).float()  # [..., 256]
        bits = (proj >= 0).cpu().numpy().astype(np.uint8)
        orig_shape = bits.shape[:-1]
        bits_flat = bits.reshape(-1, self.lsh_bits)
        packed_bytes = np.packbits(bits_flat, axis=-1, bitorder="little")  # [N, 32]
        packed_u64 = packed_bytes.view(np.uint64).reshape(*orig_shape, self.lsh_bits // 64)
        return np.ascontiguousarray(packed_u64)


class SubDAGBuffer:
    """Per-request M_DAG buffer supporting Alt B 128-slot (default) and legacy 64-slot modes.

    128-slot layout (192.5 KiB/req in BF16):
      - Slot 0         : Null anchor u_null (V_sub=0 OOD guard)
      - Slots 1..15    : 15 static parent super-nodes
      - Slots 16..75   : 60 static child leaves (parent p -> 16 + 4*(p-1) + {0..3})
      - Slots 76..103  : 28 reserved expansion slots
      - Slots 104..127 : 24 active working-session gists S_active (Layer #23)
    """

    def __init__(
        self,
        cfg: HL2CAdapterConfig,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        overflow_threshold: Optional[int] = None,
    ) -> None:
        self.cfg = cfg
        self.batch_size = batch_size
        self.device = device or torch.device("cpu")
        self.dtype = dtype
        self.overflow_threshold = (
            overflow_threshold if overflow_threshold is not None else cfg.num_session_slots
        )

        self.slots = torch.zeros((batch_size, cfg.mdag_slots, cfg.d_dag), device=self.device, dtype=dtype)
        self.slot_to_global_id = torch.full((batch_size, cfg.mdag_slots), -1, device=self.device, dtype=torch.long)
        self.slot_parent_gid = torch.full((batch_size, cfg.mdag_slots), -1, device=self.device, dtype=torch.long)
        self.slot_valid = torch.zeros((batch_size, cfg.mdag_slots), device=self.device, dtype=torch.bool)
        # Slot 0 is always reserved for null anchor u_null
        self.slot_valid[:, 0] = True
        self.slot_to_global_id[:, 0] = 0

        # Track active working-session queue (LRU order of slot indices in [session_slot_start..end-1])
        self.session_queues: List[List[int]] = [[] for _ in range(batch_size)]
        self.v_sub_count = torch.zeros((batch_size,), device=self.device, dtype=torch.long)

    def is_populated(self) -> bool:
        has_static = bool((self.v_sub_count > 0).any().item())
        has_session = any(len(q) > 0 for q in self.session_queues)
        return has_static or has_session

    def get_allowed_bitmask_u64(self, batch_idx: int = 0) -> Tuple[int, int]:
        """Return 128-bit Allowed_Concept_Bitmask as (lo_u64, hi_u64)."""
        valid = self.slot_valid[batch_idx].cpu().tolist()
        lo, hi = 0, 0
        for i, flag in enumerate(valid):
            if not flag:
                continue
            if i < 64:
                lo |= 1 << i
            else:
                hi |= 1 << (i - 64)
        return lo, hi

    def load_static_subgraph_1phase(
        self,
        batch_idx: int,
        parent_vecs: torch.Tensor,        # [P<=15, d_dag] pre-compressed 768-dim
        parent_gids: List[int],
        child_vecs: torch.Tensor,         # [P, 4, d_dag] pre-compressed 768-dim
        child_gids: List[List[int]],      # [P][4] (-1 for missing child)
    ) -> None:
        """Alt B 1-Phase load into slots 1..15 (parents) and 16..75 (all 60 children)."""
        cfg = self.cfg
        # Clear previous static slots (out-of-place clone keeps autograd intact during Stage B training)
        if parent_vecs.requires_grad or child_vecs.requires_grad:
            self.slots = self.slots.clone()
        self.slots[batch_idx, cfg.static_parent_start : cfg.static_child_end] = 0.0
        self.slot_valid[batch_idx, cfg.static_parent_start : cfg.static_child_end] = False
        self.slot_to_global_id[batch_idx, cfg.static_parent_start : cfg.static_child_end] = -1
        self.slot_parent_gid[batch_idx, cfg.static_parent_start : cfg.static_child_end] = -1

        n_p = min(len(parent_gids), cfg.num_static_parents)
        self.v_sub_count[batch_idx] = n_p
        if n_p == 0:
            return

        self.slots[batch_idx, 1 : 1 + n_p] = parent_vecs[:n_p].to(self.device, self.dtype)
        for p_i in range(n_p):
            p_slot = 1 + p_i
            p_gid = int(parent_gids[p_i])
            self.slot_valid[batch_idx, p_slot] = True
            self.slot_to_global_id[batch_idx, p_slot] = p_gid
            self.slot_parent_gid[batch_idx, p_slot] = -1

            if cfg.mdag_slots >= 128:
                base_c = cfg.static_child_start + p_i * cfg.max_children_per_parent
                for c_k in range(min(len(child_gids[p_i]), cfg.max_children_per_parent)):
                    c_gid = int(child_gids[p_i][c_k])
                    if c_gid < 0:
                        continue
                    c_slot = base_c + c_k
                    self.slots[batch_idx, c_slot] = child_vecs[p_i, c_k].to(self.device, self.dtype)
                    self.slot_valid[batch_idx, c_slot] = True
                    self.slot_to_global_id[batch_idx, c_slot] = c_gid
                    self.slot_parent_gid[batch_idx, c_slot] = p_gid

    def load_legacy_phase2_children(
        self,
        batch_idx: int,
        selected_parent_slots: List[int],  # length <= 4, indices in 1..15
        child_vecs_16: torch.Tensor,       # [len(selected), 4, d_dag]
        child_gids_16: List[List[int]],
    ) -> None:
        """Legacy v2.0.3 64-slot Phase-2 loader (slots 16..31) for BUG-01 A/B verification."""
        cfg = self.cfg
        self.slots[batch_idx, cfg.static_child_start : cfg.static_child_end].zero_()
        self.slot_valid[batch_idx, cfg.static_child_start : cfg.static_child_end] = False
        self.slot_to_global_id[batch_idx, cfg.static_child_start : cfg.static_child_end] = -1
        self.slot_parent_gid[batch_idx, cfg.static_child_start : cfg.static_child_end] = -1

        for idx, p_slot in enumerate(selected_parent_slots[: cfg.k_beam]):
            p_gid = int(self.slot_to_global_id[batch_idx, p_slot].item())
            base_c = cfg.static_child_start + idx * cfg.max_children_per_parent
            for c_k in range(min(len(child_gids_16[idx]), cfg.max_children_per_parent)):
                c_gid = int(child_gids_16[idx][c_k])
                if c_gid < 0:
                    continue
                c_slot = base_c + c_k
                self.slots[batch_idx, c_slot] = child_vecs_16[idx, c_k].to(self.device, self.dtype)
                self.slot_valid[batch_idx, c_slot] = True
                self.slot_to_global_id[batch_idx, c_slot] = c_gid
                self.slot_parent_gid[batch_idx, c_slot] = p_gid

    def push_session_gist(
        self,
        batch_idx: int,
        gist_vec: torch.Tensor,
        gid: int,
        parent_gid: int,
    ) -> Optional[Tuple[int, int, torch.Tensor]]:
        """Append Layer #23 gist into S_active with exact v2.0.3/v2.0.4 overflow rule.

        At capacity (self.overflow_threshold, 24 at inference or 4..6 in Stage B):
        1. If two oldest gists in S_active share the same global parent_gid, mean-pool
           them in-place (never modifying static slots) to free one slot.
        2. Otherwise LRU-evict the oldest working gist and return (evicted_gid, parent_gid, vec)
           so the caller can index it into the CPU LSH static store.
        """
        cfg = self.cfg
        q = self.session_queues[batch_idx]
        evicted: Optional[Tuple[int, int, torch.Tensor]] = None

        if len(q) >= self.overflow_threshold:
            merged = False
            # Scan oldest pairs sharing the same valid parent_gid
            for i in range(len(q)):
                s_i = q[i]
                pg_i = int(self.slot_parent_gid[batch_idx, s_i].item())
                if pg_i < 0:
                    continue
                for j in range(i + 1, len(q)):
                    s_j = q[j]
                    if int(self.slot_parent_gid[batch_idx, s_j].item()) == pg_i:
                        # Mean-pool in-place into s_i and recycle s_j
                        self.slots[batch_idx, s_i] = 0.5 * (
                            self.slots[batch_idx, s_i] + self.slots[batch_idx, s_j]
                        )
                        q.pop(j)
                        free_slot = s_j
                        merged = True
                        break
                if merged:
                    break

            if not merged:
                free_slot = q.pop(0)
                evicted = (
                    int(self.slot_to_global_id[batch_idx, free_slot].item()),
                    int(self.slot_parent_gid[batch_idx, free_slot].item()),
                    self.slots[batch_idx, free_slot].detach().clone(),
                )
        else:
            used = set(q)
            free_slot = next(
                s for s in range(cfg.session_slot_start, cfg.session_slot_end) if s not in used
            )

        if gist_vec.requires_grad:
            self.slots = self.slots.clone()
        self.slots[batch_idx, free_slot] = gist_vec.to(self.device, self.dtype)
        self.slot_valid[batch_idx, free_slot] = True
        self.slot_to_global_id[batch_idx, free_slot] = gid
        self.slot_parent_gid[batch_idx, free_slot] = parent_gid
        q.append(free_slot)
        return evicted


def build_two_tier_tree_zero_flops(
    chunk_vecs_768: torch.Tensor,
    chunk_h11_raw: torch.Tensor,
    lsh: SpecTempSimHash256,
    max_children_per_parent: int = 4,
    gid_offset: int = 1000,
) -> Tuple[List[StaticGraphNode], List[StaticGraphNode]]:
    """Zero-LLM-FLOPs 2-level hierarchy: mean-pool every 4 consecutive evicted chunks into 1 parent."""
    n_chunks = chunk_vecs_768.shape[0]
    parents: List[StaticGraphNode] = []
    children: List[StaticGraphNode] = []

    parent_idx = 0
    for start in range(0, n_chunks, max_children_per_parent):
        end = min(start + max_children_per_parent, n_chunks)
        p_gid = gid_offset + parent_idx * 10
        p_vec_768 = chunk_vecs_768[start:end].mean(dim=0)
        p_h11 = chunk_h11_raw[start:end].mean(dim=0)
        p_bits = lsh.hash_bits_packed(p_h11.unsqueeze(0))[0]

        c_gids: List[int] = []
        for k, c_pos in enumerate(range(start, end)):
            c_gid = p_gid + 1 + k
            c_gids.append(c_gid)
            children.append(
                StaticGraphNode(
                    global_id=c_gid,
                    parent_gid=p_gid,
                    is_parent=False,
                    vec_768=chunk_vecs_768[c_pos],
                    vec_raw=chunk_h11_raw[c_pos],
                )
            )
        parents.append(
            StaticGraphNode(
                global_id=p_gid,
                parent_gid=-1,
                is_parent=True,
                vec_768=p_vec_768,
                vec_raw=p_h11,
                lsh_bits=p_bits,
                child_gids=c_gids,
            )
        )
        parent_idx += 1
    return parents, children


class DFlashBoundaryFlushGuard:
    """Optional Stage 3 Track: enforces single-token M=1 flush on chunk_evict or session_close."""

    def __init__(self, w_chunk: int = 512) -> None:
        self.w_chunk = w_chunk

    def split_verify_block(
        self,
        tokens_since_evict: int,
        accepted_count: int,
        session_closing: bool = False,
    ) -> Tuple[int, bool]:
        """Return (tokens_allowed_in_block, requires_m1_flush)."""
        remaining_to_boundary = self.w_chunk - (tokens_since_evict % self.w_chunk)
        if session_closing or accepted_count >= remaining_to_boundary:
            # Truncate verify block at exact boundary and trigger 1 single-token M=1 flush
            return min(accepted_count, max(1, remaining_to_boundary - 1)), True
        return accepted_count, False
