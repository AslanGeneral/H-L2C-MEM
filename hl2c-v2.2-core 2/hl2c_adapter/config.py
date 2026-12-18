"""Configuration dataclasses and exact parameter accounting for H-L2C-Adapter v2.0.4."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _default_qwen35_2b_layer_types() -> List[str]:
    """3:1 Gated DeltaNet to Full Softmax GQA interleaving across 24 layers."""
    return [
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
        for i in range(24)
    ]


@dataclass
class Qwen35TextConfig:
    """Exact text-only config matching Qwen/Qwen3.5-2B (transformers==5.23.0)."""

    vocab_size: int = 248320
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 24
    layer_types: List[str] = field(default_factory=_default_qwen35_2b_layer_types)

    # Full softmax GQA attention (#3, #7, #11, #15, #19, #23)
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 256
    attn_output_gate: bool = True
    attention_bias: bool = False
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    max_position_embeddings: int = 262144

    # Linear attention (Qwen3_5GatedDeltaNet, 18 layers)
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_num_value_heads: int = 16
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4

    # Norms and tying
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True

    @property
    def linear_key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def linear_value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def linear_conv_dim(self) -> int:
        return 2 * self.linear_key_dim + self.linear_value_dim

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def num_full_attn_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == "full_attention")

    @property
    def num_linear_attn_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == "linear_attention")

    @classmethod
    def from_hf_json(cls, path: str | Path) -> "Qwen35TextConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        tc = raw.get("text_config", raw)
        rope = tc.get("rope_parameters", {})
        return cls(
            vocab_size=tc["vocab_size"],
            hidden_size=tc["hidden_size"],
            intermediate_size=tc["intermediate_size"],
            num_hidden_layers=tc["num_hidden_layers"],
            layer_types=list(tc["layer_types"]),
            num_attention_heads=tc["num_attention_heads"],
            num_key_value_heads=tc["num_key_value_heads"],
            head_dim=tc["head_dim"],
            attn_output_gate=tc.get("attn_output_gate", True),
            attention_bias=tc.get("attention_bias", False),
            partial_rotary_factor=rope.get("partial_rotary_factor", 0.25),
            rope_theta=float(rope.get("rope_theta", 10_000_000.0)),
            max_position_embeddings=tc.get("max_position_embeddings", 262144),
            linear_num_key_heads=tc["linear_num_key_heads"],
            linear_key_head_dim=tc["linear_key_head_dim"],
            linear_num_value_heads=tc["linear_num_value_heads"],
            linear_value_head_dim=tc["linear_value_head_dim"],
            linear_conv_kernel_dim=tc["linear_conv_kernel_dim"],
            rms_norm_eps=tc.get("rms_norm_eps", 1e-6),
            tie_word_embeddings=tc.get("tie_word_embeddings", True),
        )

    @classmethod
    def tiny_24l(cls) -> "Qwen35TextConfig":
        """Exact 24-layer 3:1 topology (18 DeltaNet + 6 Full Attn) at tiny width for CPU Gate D tests."""
        return cls(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=192,
            num_hidden_layers=24,
            layer_types=_default_qwen35_2b_layer_types(),
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            attn_output_gate=True,
            partial_rotary_factor=0.25,
            rope_theta=10_000_000.0,
            max_position_embeddings=8192,
            linear_num_key_heads=4,
            linear_key_head_dim=16,
            linear_num_value_heads=4,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            rms_norm_eps=1e-6,
            tie_word_embeddings=True,
        )

    def count_text_params(self) -> int:
        d = self.hidden_size
        dff = self.intermediate_size
        fa_one = (
            d * (self.num_attention_heads * self.head_dim * (2 if self.attn_output_gate else 1))
            + d * (self.num_key_value_heads * self.head_dim) * 2
            + (self.num_attention_heads * self.head_dim) * d
            + 2 * self.head_dim
            + 3 * d * dff
            + 2 * d
        )
        dn_one = (
            d * self.linear_conv_dim
            + d * self.linear_value_dim
            + 2 * d * self.linear_num_value_heads
            + self.linear_conv_dim * self.linear_conv_kernel_dim
            + 2 * self.linear_num_value_heads
            + self.linear_value_head_dim
            + self.linear_value_dim * d
            + 3 * d * dff
            + 2 * d
        )
        embed = self.vocab_size * d
        lm_head = 0 if self.tie_word_embeddings else self.vocab_size * d
        return (
            embed
            + lm_head
            + d
            + self.num_full_attn_layers * fa_one
            + self.num_linear_attn_layers * dn_one
        )


@dataclass
class HL2CAdapterConfig:
    """Locked v2.0.4 H-L2C-Adapter configuration closing BUG-01 through BUG-10."""

    # Partition: Prelude [0..11], Core [12..19], Coda [20..23]
    prelude_end: int = 12
    core_start: int = 12
    core_end: int = 20  # exclusive -> layers 12..19
    default_loops: int = 2

    # OrthoInj / WorkspaceEntry (BUG-07: locked entry_rank=128, alpha_inj=0.05 > 0)
    entry_rank: int = 128
    alpha_inj_init: float = 0.05
    orthoinj_eps: float = 1e-6

    # Pass-Gated LoRA (r=16, B=0, gamma_{t>=1}=1.0, K/V/in_proj_kv/a/b banned)
    lora_rank: int = 16
    lora_gamma_init: float = 1.0
    untie_r3_gates: bool = False
    enable_coda_lora: bool = False  # Optional Gate B fallback on #20, #21
    coda_lora_layers: Tuple[int, ...] = (20, 21)

    # CrossAttn_DAG (4Q/2KV default, solely after layer #19)
    d_dag: int = 768
    cross_attn_q_heads: int = 4
    cross_attn_kv_heads: int = 2
    cross_attn_head_dim: int = 256
    recurrence_gate_bias_init: float = -2.0
    k_beam: int = 4

    # Sub-DAG Memory Buffer (BUG-01 & BUG-02: Alt B 128-slot pre-compressed default)
    mdag_slots: int = 128
    num_static_parents: int = 15
    max_children_per_parent: int = 4
    num_session_slots: int = 24
    precompress_static: bool = True

    # Attention Sink & Eviction (BUG-05: explicit T_keep_train for Stage B FA2)
    n_sink: int = 16
    t_keep: int = 4096
    t_keep_train: int = 1024
    w_chunk: int = 512

    # SpecTemp-SimHash256 LSH
    lsh_bits: int = 256
    lsh_max_bucket_keys: int = 256

    # Quantization policy (BUG-04: lock in_proj_a/b in FP16)
    keep_in_proj_ab_fp16: bool = True

    @property
    def static_parent_start(self) -> int:
        return 1

    @property
    def static_parent_end(self) -> int:
        return 1 + self.num_static_parents  # 16 (slots 1..15)

    @property
    def static_child_start(self) -> int:
        return self.static_parent_end  # 16

    @property
    def static_child_count(self) -> int:
        if self.mdag_slots >= 128:
            return self.num_static_parents * self.max_children_per_parent  # 60 (slots 16..75)
        return self.k_beam * self.max_children_per_parent  # Legacy 64-slot mode: 16 (slots 16..31)

    @property
    def static_child_end(self) -> int:
        return self.static_child_start + self.static_child_count

    @property
    def session_slot_start(self) -> int:
        return self.mdag_slots - self.num_session_slots  # 104 for 128-slot, 40 for 64-slot

    @property
    def session_slot_end(self) -> int:
        return self.mdag_slots  # 128 or 64

    def validate(self) -> None:
        if self.alpha_inj_init <= 0.0:
            raise ValueError("BUG-07 violation: alpha_inj_init must be > 0 (recommended 0.05) to avoid zero Step-0 gradients into h_t.")
        if self.lora_gamma_init == 0.0:
            raise ValueError("Saddle-point violation: lora_gamma_init must be non-zero when B is zero-initialized.")
        if self.static_child_end > self.session_slot_start:
            raise ValueError(
                f"M_DAG slot overlap: static children end at {self.static_child_end} > session start {self.session_slot_start}."
            )
        if self.n_sink >= self.t_keep or self.n_sink >= self.t_keep_train:
            raise ValueError("n_sink must be strictly smaller than both t_keep and t_keep_train.")

    @classmethod
    def tiny_24l(cls, mdag_slots: int = 128) -> "HL2CAdapterConfig":
        """Matching tiny adapter config for Qwen35TextConfig.tiny_24l()."""
        return cls(
            prelude_end=12,
            core_start=12,
            core_end=20,
            default_loops=2,
            entry_rank=8,
            alpha_inj_init=0.05,
            lora_rank=4,
            lora_gamma_init=1.0,
            d_dag=32,
            cross_attn_q_heads=4,
            cross_attn_kv_heads=2,
            cross_attn_head_dim=16,
            k_beam=4,
            mdag_slots=mdag_slots,
            num_static_parents=15,
            max_children_per_parent=4,
            num_session_slots=24,
            n_sink=4,
            t_keep=32,
            t_keep_train=16,
            w_chunk=8,
            lsh_bits=256,
        )

    def expected_trainable_params(self, text_cfg: Qwen35TextConfig) -> Dict[str, int]:
        d = text_cfg.hidden_size
        dff = text_cfg.intermediate_size
        r = self.lora_rank

        orthoinj = 2 * self.entry_rank * d + d + 2 * d + 1

        fa_core = sum(
            1 for i in range(self.core_start, self.core_end) if text_cfg.layer_types[i] == "full_attention"
        )
        dn_core = (self.core_end - self.core_start) - fa_core
        q_out = text_cfg.num_attention_heads * text_cfg.head_dim * (2 if text_cfg.attn_output_gate else 1)
        o_in = text_cfg.num_attention_heads * text_cfg.head_dim
        fa_lora_one = r * (d + q_out) + r * (o_in + d) + 3 * r * (d + dff)
        dn_lora_one = r * (text_cfg.linear_value_dim + d) + 3 * r * (d + dff)
        n_gates = fa_core * 5 + dn_core * 4
        gate_mult = 2 if self.untie_r3_gates else 1
        lora_core = fa_core * fa_lora_one + dn_core * dn_lora_one + gate_mult * n_gates

        coda_lora = 0
        if self.enable_coda_lora:
            for idx in self.coda_lora_layers:
                if text_cfg.layer_types[idx] == "full_attention":
                    coda_lora += fa_lora_one + 5 * gate_mult
                else:
                    coda_lora += dn_lora_one + 4 * gate_mult

        q_dim = self.cross_attn_q_heads * self.cross_attn_head_dim
        kv_dim = self.cross_attn_kv_heads * self.cross_attn_head_dim
        crossattn = (
            d * q_dim
            + q_dim * d
            + 2 * (self.d_dag * kv_dim)
            + d
            + 2 * self.cross_attn_head_dim
            + (2 * d + 1)
        )
        dual_comp = 2 * (d + d * self.d_dag) + self.d_dag + 1
        total = orthoinj + lora_core + coda_lora + crossattn + dual_comp
        return {
            "orthoinj": orthoinj,
            "lora_core": lora_core,
            "coda_lora": coda_lora,
            "crossattn_dag": crossattn,
            "dual_compression": dual_comp,
            "total": total,
        }
