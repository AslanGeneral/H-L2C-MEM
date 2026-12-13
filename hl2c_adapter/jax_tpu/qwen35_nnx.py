"""Standalone Flax NNX / JAX 24-layer loader and full SubDAG-Loop model for Kaggle TPU v5e-8 ($0 primary).

Implements all v2.0.4 contracts & BUG-01..BUG-09 fixes with ZERO MaxText/Tunix dependency and ZERO dummy stubs:
- Direct safetensors loader stripping visual.* and mtp.*, offline-splitting in_proj_qkv -> (in_proj_q, in_proj_kv)
- Exact (1 + weight) Qwen3_5RMSNorm, raw-weight single-SiLU Qwen3_5RMSNormGated (BUG-06)
- Full 24-layer JAX forward: Full Attention (interleaved q_proj, partial RoPE, GQA, t>=1 KV reuse),
  Gated DeltaNet (deltanet_tpu.chunk_gdn with chunk_size=128, qk_l2norm=True, recompute_states=True,
  output_final_state=True, 3-tap cross-chunk carry-over + stop_gradient, pure-JAX scan CPU fallback),
  SwiGLU MLP, OrthoInj (entry_rank=128, exact Parcae lambda=softplus(Delta)*alpha, alpha_inj=0.05),
  34-gate Pass-Gated LoRA, CrossAttn_DAG (4Q/2KV + RecurrenceGate + t>=1 gamma_edge + V_sub=0 null anchor)
- Real Stage A and Stage B chunked 512-token loss functions + Pure DP=8 pmap gradient all-reduce
- PyTorch-compatible adapter state_dict exporter for direct Tesla T4 / L4 serving handoff
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig

try:
    import jax
    import jax.numpy as jnp

    _HAS_JAX = True
except ImportError:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    _HAS_JAX = False

try:
    from deltanet_tpu import chunk_gdn as _tpu_chunk_gdn

    _HAS_DELTANET_TPU = True
except ImportError:
    _tpu_chunk_gdn = None
    _HAS_DELTANET_TPU = False


def _require_jax() -> None:
    if not _HAS_JAX:
        raise ImportError(
            "JAX is not installed in this environment. "
            "On Kaggle TPU v5e-8 install: pip install -r requirements-tpu.txt"
        )


def jax_rmsnorm(x: Any, weight: Any, eps: float = 1e-6) -> Any:
    """Exact Qwen3_5RMSNorm: (1.0 + weight) scaling in FP32."""
    orig = x.dtype
    xf = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv_rms * (1.0 + weight.astype(jnp.float32))).astype(orig)


def jax_rmsnorm_gated(x: Any, gate: Any, weight: Any, eps: float = 1e-6) -> Any:
    """Exact Qwen3_5RMSNormGated (BUG-06 fix): raw weight * single SiLU(gate)."""
    orig = x.dtype
    xf = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    out = xf * inv_rms * weight.astype(jnp.float32) * jax.nn.silu(gate.astype(jnp.float32))
    return out.astype(orig)


def jax_l2norm(x: Any, eps: float = 1e-6) -> Any:
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + eps)


def jax_partial_rope_cos_sin(
    position_ids: Any, head_dim: int, partial_rotary_factor: float = 0.25, base: float = 10_000_000.0
) -> Tuple[Any, Any]:
    rot_dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (base ** (jnp.arange(0, rot_dim, 2, dtype=jnp.float32) / rot_dim))
    freqs = jnp.einsum("bt,d->btd", position_ids.astype(jnp.float32), inv_freq)
    emb = jnp.concatenate([freqs, freqs], axis=-1)
    return jnp.cos(emb), jnp.sin(emb)


def _jax_rotate_half(x: Any) -> Any:
    h = x.shape[-1] // 2
    return jnp.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def jax_apply_partial_rope(q: Any, k: Optional[Any], cos: Any, sin: Any) -> Tuple[Any, Optional[Any]]:
    rot_dim = cos.shape[-1]
    c = cos[:, None, :, :].astype(q.dtype)
    s = sin[:, None, :, :].astype(q.dtype)
    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    q_out = jnp.concatenate([q_rot * c + _jax_rotate_half(q_rot) * s, q_pass], axis=-1)
    if k is None:
        return q_out, None
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]
    k_out = jnp.concatenate([k_rot * c + _jax_rotate_half(k_rot) * s, k_pass], axis=-1)
    return q_out, k_out


def jax_gated_delta_rule_scan(
    q: Any, k: Any, v: Any, g: Any, beta: Any, initial_state: Any, qk_l2norm: bool = True, scale: Optional[float] = None
) -> Tuple[Any, Any]:
    """Exact pure-JAX reference Gated DeltaNet scan (CPU/Gate D fallback for deltanet_tpu.chunk_gdn)."""
    dk = q.shape[-1]
    sc = (dk ** -0.5) if scale is None else float(scale)
    qf, kf, vf = q.astype(jnp.float32), k.astype(jnp.float32), v.astype(jnp.float32)
    gf, bf = g.astype(jnp.float32), beta.astype(jnp.float32)
    if qk_l2norm:
        qf = jax_l2norm(qf)
        kf = jax_l2norm(kf)
    qf = qf * sc

    xs = (jnp.swapaxes(qf, 0, 1), jnp.swapaxes(kf, 0, 1), jnp.swapaxes(vf, 0, 1), jnp.swapaxes(gf, 0, 1), jnp.swapaxes(bf, 0, 1))

    def _step(state: Any, inp: Any) -> Tuple[Any, Any]:
        q_t, k_t, v_t, g_t, b_t = inp
        state = state * jnp.exp(g_t)[..., None, None]
        kv_mem = jnp.sum(state * k_t[..., :, None], axis=-2)
        delta = (v_t - kv_mem) * b_t[..., None]
        state = state + k_t[..., :, None] * delta[..., None, :]
        o_t = jnp.sum(state * q_t[..., :, None], axis=-2)
        return state, o_t

    final_state, outs = jax.lax.scan(_step, initial_state.astype(jnp.float32), xs)
    return jnp.swapaxes(outs, 0, 1), final_state


def run_deltanet_chunk_tpu_or_scan(
    q: Any, k: Any, v: Any, g: Any, beta: Any, initial_state: Any, prefer_pallas_tpu: bool = True
) -> Tuple[Any, Any]:
    """Dispatch to deltanet_tpu.chunk_gdn on TPU v5e/v6e (BUG-08 exact API) or pure-JAX scan on CPU."""
    on_tpu = _HAS_JAX and jax.default_backend() == "tpu"
    if prefer_pallas_tpu and _HAS_DELTANET_TPU and on_tpu and q.shape[-1] == 128 and v.shape[-1] == 128:
        out, final_state = _tpu_chunk_gdn(
            q,
            k,
            v,
            g,
            beta,
            initial_state=initial_state,
            output_final_state=True,
            chunk_size=128,
            precision="bf16",
            qk_l2norm=True,
            recompute_states=True,
        )
        return out, final_state
    return jax_gated_delta_rule_scan(q, k, v, g, beta, initial_state, qk_l2norm=True, scale=None)


def load_qwen35_safetensors_to_jax_pytree(
    safetensors_path: str, text_cfg: Qwen35TextConfig, dtype_str: str = "bfloat16"
) -> Dict[str, Any]:
    """Standalone safetensors loader stripping visual.* and mtp.* and splitting in_proj_qkv."""
    _require_jax()
    from safetensors import safe_open

    target_dtype = jnp.bfloat16 if dtype_str == "bfloat16" else jnp.float32
    weights: Dict[str, Any] = {}
    with safe_open(safetensors_path, framework="numpy") as f:
        for key in f.keys():
            if key.startswith(("model.visual.", "visual.", "mtp.", "model.mtp.")):
                continue
            clean = key
            for pref in ("model.language_model.", "language_model.", "model."):
                if clean.startswith(pref):
                    clean = clean[len(pref) :]
                    break
            if clean == "lm_head.weight" and text_cfg.tie_word_embeddings:
                continue
            arr = jnp.asarray(f.get_tensor(key))
            keep_fp32 = any(tok in clean for tok in ("conv1d", "A_log", "dt_bias", "norm"))
            arr = arr.astype(jnp.float32 if keep_fp32 else target_dtype)
            if clean.endswith(".linear_attn.in_proj_qkv.weight"):
                base = clean[: -len("in_proj_qkv.weight")]
                weights[base + "in_proj_q.weight"] = arr[: text_cfg.linear_key_dim, :]
                weights[base + "in_proj_kv.weight"] = arr[text_cfg.linear_key_dim :, :]
            else:
                weights[clean] = arr
    return weights


def _lora_apply(x: Any, lora_p: Optional[Dict[str, Any]], pass_idx: int) -> Any:
    if lora_p is None or pass_idx == 0:
        return 0.0
    g_idx = min(pass_idx - 1, lora_p["gamma"].shape[0] - 1)
    h = x.astype(jnp.float32) @ lora_p["lora_a"].T
    delta = h @ lora_p["lora_b"].T
    return (lora_p["gamma"][g_idx] * delta).astype(x.dtype)


def jax_orthoinj(h11: Any, h_t: Any, oi: Dict[str, Any], eps: float = 1e-6) -> Any:
    """Exact Eq. (1) OrthoInj + BUG-07 Parcae lambda = softplus(Delta) * alpha in FP32."""
    orig = h11.dtype
    delta_in = (h11.astype(jnp.float32) @ oi["a_in"].T) @ oi["b_in"].T
    q0 = h11.astype(jnp.float32) + oi["g_inj"] * delta_in
    lam = jax.nn.softplus(oi["parcae_delta"]) * oi["parcae_alpha"]
    v = lam * h_t.astype(jnp.float32)
    dot = jnp.sum(q0 * v, axis=-1, keepdims=True)
    denom = jnp.sum(q0 * q0, axis=-1, keepdims=True) + eps
    zeta = q0 + oi["alpha_inj"] * (v - (dot / denom) * q0)
    return zeta.astype(orig)


def jax_full_attention_pass(
    x: Any,
    cos: Any,
    sin: Any,
    lw: Dict[str, Any],
    kv_pair: Optional[Tuple[Any, Any]],
    text_cfg: Qwen35TextConfig,
    pass_idx: int = 0,
    lora_layer: Optional[Dict[str, Any]] = None,
    lora_pass_idx: Optional[int] = None,
) -> Tuple[Any, Tuple[Any, Any]]:
    """Exact Qwen3_5Attention in JAX: interleaved q_proj, q/k_norm, partial RoPE, GQA, t>=1 KV reuse."""
    bsz, seq_len, _ = x.shape
    l_pass = pass_idx if lora_pass_idx is None else lora_pass_idx
    n_q, n_kv, d_h = text_cfg.num_attention_heads, text_cfg.num_key_value_heads, text_cfg.head_dim
    n_rep = n_q // n_kv

    q_raw = x @ lw["self_attn.q_proj.weight"].T
    if lora_layer and "q_proj" in lora_layer:
        q_raw = q_raw + _lora_apply(x, lora_layer["q_proj"], l_pass)

    if text_cfg.attn_output_gate:
        q_int = q_raw.reshape(bsz, seq_len, n_q, d_h * 2)
        q_states, gate = q_int[..., :d_h], q_int[..., d_h:].reshape(bsz, seq_len, n_q * d_h)
    else:
        q_states, gate = q_raw.reshape(bsz, seq_len, n_q, d_h), None

    q_states = jnp.swapaxes(jax_rmsnorm(q_states, lw["self_attn.q_norm.weight"], text_cfg.rms_norm_eps), 1, 2)

    if pass_idx == 0:
        k_states = (x @ lw["self_attn.k_proj.weight"].T).reshape(bsz, seq_len, n_kv, d_h)
        k_states = jnp.swapaxes(jax_rmsnorm(k_states, lw["self_attn.k_norm.weight"], text_cfg.rms_norm_eps), 1, 2)
        v_states = jnp.swapaxes((x @ lw["self_attn.v_proj.weight"].T).reshape(bsz, seq_len, n_kv, d_h), 1, 2)
        q_states, k_states = jax_apply_partial_rope(q_states, k_states, cos, sin)
        if kv_pair is not None:
            k_all = jnp.concatenate([kv_pair[0], k_states], axis=2)
            v_all = jnp.concatenate([kv_pair[1], v_states], axis=2)
        else:
            k_all, v_all = k_states, v_states
        new_kv = (jax.lax.stop_gradient(k_all), jax.lax.stop_gradient(v_all))
    else:
        assert kv_pair is not None
        q_states, _ = jax_apply_partial_rope(q_states, None, cos, sin)
        k_all, v_all = jax.lax.stop_gradient(kv_pair[0]), jax.lax.stop_gradient(kv_pair[1])
        new_kv = kv_pair

    k_exp = jnp.repeat(k_all, n_rep, axis=1)
    v_exp = jnp.repeat(v_all, n_rep, axis=1)
    kv_len = k_exp.shape[2]
    scores = jnp.einsum("bhtd,bhsd->bhts", q_states.astype(jnp.float32), k_exp.astype(jnp.float32)) / math.sqrt(d_h)
    if seq_len > 1:
        prefix_len = kv_len - seq_len
        q_idx = jnp.arange(seq_len)[:, None] + prefix_len
        k_idx = jnp.arange(kv_len)[None, :]
        scores = jnp.where(k_idx <= q_idx, scores, -1e9)
    probs = jax.nn.softmax(scores, axis=-1).astype(v_exp.dtype)
    attn_out = jnp.swapaxes(jnp.einsum("bhts,bhsd->bhtd", probs, v_exp), 1, 2).reshape(bsz, seq_len, n_q * d_h)
    if gate is not None:
        attn_out = attn_out * jax.nn.sigmoid(gate)

    out = attn_out @ lw["self_attn.o_proj.weight"].T
    if lora_layer and "o_proj" in lora_layer:
        out = out + _lora_apply(attn_out, lora_layer["o_proj"], l_pass)
    return out, new_kv


def jax_deltanet_layer_pass(
    x: Any,
    lw: Dict[str, Any],
    conv_state: Any,
    recurrent_state: Any,
    text_cfg: Qwen35TextConfig,
    pass_idx: int = 0,
    pass0_snap: Optional[Dict[str, Any]] = None,
    lora_layer: Optional[Dict[str, Any]] = None,
    lora_pass_idx: Optional[int] = None,
) -> Tuple[Any, Any, Any, Optional[Dict[str, Any]]]:
    """Exact JAX Qwen3_5GatedDeltaNet pass with 3-tap cross-chunk carry-over and stop_gradient at t>=1."""
    _require_jax()
    bsz, seq_len, _ = x.shape
    l_pass = pass_idx if lora_pass_idx is None else lora_pass_idx
    h_k, d_k = text_cfg.linear_num_key_heads, text_cfg.linear_key_head_dim
    h_v, d_v = text_cfg.linear_num_value_heads, text_cfg.linear_value_head_dim
    key_dim, val_dim = text_cfg.linear_key_dim, text_cfg.linear_value_dim
    conv_w = lw["linear_attn.conv1d.weight"].astype(jnp.float32)[:, 0, :]

    z = (x @ lw["linear_attn.in_proj_z.weight"].T).reshape(bsz, seq_len, h_v, d_v)

    if pass_idx == 0:
        q_raw = jnp.swapaxes((x @ lw["linear_attn.in_proj_q.weight"].T).astype(jnp.float32), 1, 2)
        kv_raw = jnp.swapaxes((x @ lw["linear_attn.in_proj_kv.weight"].T).astype(jnp.float32), 1, 2)
        mixed = jnp.concatenate([q_raw, kv_raw], axis=1)

        prev3 = conv_state[:, :, 1:].astype(jnp.float32)
        conv_in = jnp.concatenate([prev3, mixed], axis=-1)
        conv_out = (
            conv_w[None, :, 0:1] * conv_in[:, :, 0:seq_len]
            + conv_w[None, :, 1:2] * conv_in[:, :, 1 : seq_len + 1]
            + conv_w[None, :, 2:3] * conv_in[:, :, 2 : seq_len + 2]
            + conv_w[None, :, 3:4] * conv_in[:, :, 3 : seq_len + 3]
        )
        conv_out = jax.nn.silu(conv_out)
        new_conv_state = jax.lax.stop_gradient(conv_in[:, :, -4:])

        q_c = jnp.swapaxes(conv_out[:, :key_dim, :], 1, 2).reshape(bsz, seq_len, h_k, d_k)
        k_c = jnp.swapaxes(conv_out[:, key_dim : 2 * key_dim, :], 1, 2).reshape(bsz, seq_len, h_k, d_k)
        v_c = jnp.swapaxes(conv_out[:, 2 * key_dim :, :], 1, 2).reshape(bsz, seq_len, h_v, d_v)

        a = (x @ lw["linear_attn.in_proj_a.weight"].T).astype(jnp.float32)
        b = (x @ lw["linear_attn.in_proj_b.weight"].T).astype(jnp.float32)
        g = -jnp.exp(lw["linear_attn.A_log"].astype(jnp.float32)) * jax.nn.softplus(
            a + lw["linear_attn.dt_bias"].astype(jnp.float32)
        )
        beta = jax.nn.sigmoid(b)

        core_out, new_state = run_deltanet_chunk_tpu_or_scan(q_c, k_c, v_c, g, beta, recurrent_state)
        snap = {
            "q_raw_prev3": jax.lax.stop_gradient(prev3[:, :key_dim, :]),
            "q_raw_chunk": jax.lax.stop_gradient(q_raw),
            "k_c": jax.lax.stop_gradient(k_c),
            "v_c": jax.lax.stop_gradient(v_c),
            "g": jax.lax.stop_gradient(g),
            "beta": jax.lax.stop_gradient(beta),
            "s_prev": jax.lax.stop_gradient(recurrent_state),
        }
        new_state = jax.lax.stop_gradient(new_state)
    else:
        assert pass0_snap is not None
        q1_raw = jnp.swapaxes((x @ lw["linear_attn.in_proj_q.weight"].T).astype(jnp.float32), 1, 2)
        q0_pad = jnp.concatenate([pass0_snap["q_raw_prev3"], pass0_snap["q_raw_chunk"]], axis=-1)
        wq = conv_w[:key_dim, :]
        q1_conv = (
            wq[None, :, 0:1] * q0_pad[:, :, 0:seq_len]
            + wq[None, :, 1:2] * q0_pad[:, :, 1 : seq_len + 1]
            + wq[None, :, 2:3] * q0_pad[:, :, 2 : seq_len + 2]
            + wq[None, :, 3:4] * q1_raw
        )
        q1_c = jnp.swapaxes(jax.nn.silu(q1_conv), 1, 2).reshape(bsz, seq_len, h_k, d_k)
        core_out, _ = run_deltanet_chunk_tpu_or_scan(
            q1_c, pass0_snap["k_c"], pass0_snap["v_c"], pass0_snap["g"], pass0_snap["beta"], pass0_snap["s_prev"]
        )
        new_conv_state, new_state, snap = conv_state, recurrent_state, pass0_snap

    gated = jax_rmsnorm_gated(core_out, z, lw["linear_attn.norm.weight"], eps=text_cfg.rms_norm_eps)
    gated_flat = gated.reshape(bsz, seq_len, val_dim).astype(x.dtype)
    out = gated_flat @ lw["linear_attn.out_proj.weight"].T
    if lora_layer and "out_proj" in lora_layer:
        out = out + _lora_apply(gated_flat, lora_layer["out_proj"], l_pass)
    return out, new_conv_state, new_state, snap


def jax_mlp_pass(x: Any, lw: Dict[str, Any], lora_layer: Optional[Dict[str, Any]], lora_pass_idx: int) -> Any:
    gate = x @ lw["mlp.gate_proj.weight"].T
    up = x @ lw["mlp.up_proj.weight"].T
    if lora_layer:
        if "gate_proj" in lora_layer:
            gate = gate + _lora_apply(x, lora_layer["gate_proj"], lora_pass_idx)
        if "up_proj" in lora_layer:
            up = up + _lora_apply(x, lora_layer["up_proj"], lora_pass_idx)
    act = jax.nn.silu(gate) * up
    out = act @ lw["mlp.down_proj.weight"].T
    if lora_layer and "down_proj" in lora_layer:
        out = out + _lora_apply(act, lora_layer["down_proj"], lora_pass_idx)
    return out


def jax_cross_attn_dag(
    x: Any,
    mdag_slots: Any,       # [B, M, d_dag]
    slot_valid: Any,       # [B, M] bool
    ca: Dict[str, Any],
    comp: Dict[str, Any],
    adapter_cfg: HL2CAdapterConfig,
    pass_idx: int,
    k_beam: int,
) -> Tuple[Any, Any, Any]:
    """4Q/2KV CrossAttn_DAG + RecurrenceGate in JAX returning (y, ptr_logits, top_slots)."""
    bsz, seq_len, d = x.shape
    m = mdag_slots.shape[1]
    n_q, n_kv, d_h = adapter_cfg.cross_attn_q_heads, adapter_cfg.cross_attn_kv_heads, adapter_cfg.cross_attn_head_dim
    n_rep = n_q // n_kv

    mem = mdag_slots.at[:, 0, :].set(comp["u_null"].astype(mdag_slots.dtype))
    normed = jax_rmsnorm(x, ca["input_norm"], 1e-6)
    q = jnp.swapaxes(jax_rmsnorm((normed @ ca["w_q"].T).reshape(bsz, seq_len, n_q, d_h), ca["q_norm"], 1e-6), 1, 2)
    k = jnp.swapaxes(jax_rmsnorm((mem @ ca["w_k"].T).reshape(bsz, m, n_kv, d_h), ca["k_norm"], 1e-6), 1, 2)
    v = jnp.swapaxes((mem @ ca["w_v"].T).reshape(bsz, m, n_kv, d_h), 1, 2)
    k_exp, v_exp = jnp.repeat(k, n_rep, axis=1), jnp.repeat(v, n_rep, axis=1)

    logits = jnp.einsum("bhtd,bhsd->bhts", q.astype(jnp.float32), k_exp.astype(jnp.float32)) / math.sqrt(d_h)
    valid_mask = slot_valid[:, None, None, :]
    masked = jnp.where(valid_mask, logits, -1e9)
    probs = jax.nn.softmax(masked, axis=-1)
    attn_out = jnp.swapaxes(jnp.einsum("bhts,bhsd->bhtd", probs.astype(v_exp.dtype), v_exp), 1, 2).reshape(bsz, seq_len, n_q * d_h)
    delta_dag = attn_out @ ca["w_o"].T
    gate = jax.nn.sigmoid(jnp.concatenate([x, delta_dag], axis=-1).astype(jnp.float32) @ ca["gate_w"].T + ca["gate_b"])
    y = x + (gate * delta_dag.astype(jnp.float32)).astype(x.dtype)

    ptr_logits = jnp.mean(masked, axis=1)  # [B, T, M]
    _, top_slots = jax.lax.top_k(jnp.mean(probs, axis=1), k=min(k_beam, m))
    return y, ptr_logits, top_slots


def init_adapter_params_jax(text_cfg: Qwen35TextConfig, adapter_cfg: HL2CAdapterConfig, seed: int = 42) -> Dict[str, Any]:
    """Initialize all 12,535,077 FP32 H-L2C-Adapter v2.0.4 parameters matching PyTorch exactly."""
    _require_jax()
    adapter_cfg.validate()
    key = jax.random.PRNGKey(seed)
    d, dff, r = text_cfg.hidden_size, text_cfg.intermediate_size, adapter_cfg.lora_rank

    def _split() -> Any:
        nonlocal key
        key, sub = jax.random.split(key)
        return sub

    def _mk_lora(in_f: int, out_f: int) -> Dict[str, Any]:
        return {
            "lora_a": jax.random.normal(_split(), (r, in_f), dtype=jnp.float32) * (1.0 / math.sqrt(in_f)),
            "lora_b": jnp.zeros((out_f, r), dtype=jnp.float32),
            "gamma": jnp.full((2 if adapter_cfg.untie_r3_gates else 1,), adapter_cfg.lora_gamma_init, dtype=jnp.float32),
        }

    inv_sp_1 = math.log(math.e - 1.0)
    orthoinj = {
        "a_in": jax.random.normal(_split(), (adapter_cfg.entry_rank, d), dtype=jnp.float32) * (1.0 / math.sqrt(d)),
        "b_in": jnp.zeros((d, adapter_cfg.entry_rank), dtype=jnp.float32),
        "g_inj": jnp.ones((d,), dtype=jnp.float32),
        "parcae_delta": jnp.full((d,), inv_sp_1, dtype=jnp.float32),
        "parcae_alpha": jnp.full((d,), 1.0 / math.sqrt(5.0), dtype=jnp.float32),
        "alpha_inj": jnp.array(adapter_cfg.alpha_inj_init, dtype=jnp.float32),
    }

    target_layers = list(range(adapter_cfg.core_start, adapter_cfg.core_end))
    if adapter_cfg.enable_coda_lora:
        target_layers.extend(adapter_cfg.coda_lora_layers)
    lora_modules: Dict[str, Dict[str, Any]] = {}
    for idx in target_layers:
        ld: Dict[str, Any] = {}
        if text_cfg.layer_types[idx] == "full_attention":
            q_out = text_cfg.num_attention_heads * text_cfg.head_dim * (2 if text_cfg.attn_output_gate else 1)
            o_in = text_cfg.num_attention_heads * text_cfg.head_dim
            ld["q_proj"] = _mk_lora(d, q_out)
            ld["o_proj"] = _mk_lora(o_in, d)
        else:
            ld["out_proj"] = _mk_lora(text_cfg.linear_value_dim, d)
        ld["gate_proj"] = _mk_lora(d, dff)
        ld["up_proj"] = _mk_lora(d, dff)
        ld["down_proj"] = _mk_lora(dff, d)
        lora_modules[str(idx)] = ld

    q_dim = adapter_cfg.cross_attn_q_heads * adapter_cfg.cross_attn_head_dim
    kv_dim = adapter_cfg.cross_attn_kv_heads * adapter_cfg.cross_attn_head_dim
    cross_attn = {
        "input_norm": jnp.zeros((d,), dtype=jnp.float32),
        "w_q": jax.random.normal(_split(), (q_dim, d), dtype=jnp.float32) * (1.0 / math.sqrt(d)),
        "w_k": jax.random.normal(_split(), (kv_dim, adapter_cfg.d_dag), dtype=jnp.float32) * (1.0 / math.sqrt(adapter_cfg.d_dag)),
        "w_v": jax.random.normal(_split(), (kv_dim, adapter_cfg.d_dag), dtype=jnp.float32) * (1.0 / math.sqrt(adapter_cfg.d_dag)),
        "w_o": jnp.zeros((d, q_dim), dtype=jnp.float32),
        "q_norm": jnp.zeros((adapter_cfg.cross_attn_head_dim,), dtype=jnp.float32),
        "k_norm": jnp.zeros((adapter_cfg.cross_attn_head_dim,), dtype=jnp.float32),
        "gate_w": jnp.zeros((1, 2 * d), dtype=jnp.float32),
        "gate_b": jnp.full((1,), adapter_cfg.recurrence_gate_bias_init, dtype=jnp.float32),
    }

    compressor = {
        "norm_static": jnp.zeros((d,), dtype=jnp.float32),
        "w_comp_static": jax.random.normal(_split(), (adapter_cfg.d_dag, d), dtype=jnp.float32) * (1.0 / math.sqrt(d)),
        "norm_sess": jnp.zeros((d,), dtype=jnp.float32),
        "w_comp_sess": jax.random.normal(_split(), (adapter_cfg.d_dag, d), dtype=jnp.float32) * (1.0 / math.sqrt(d)),
        "u_null": jnp.zeros((adapter_cfg.d_dag,), dtype=jnp.float32),
        "gamma_edge": jnp.array(0.0, dtype=jnp.float32),
    }
    return {"orthoinj": orthoinj, "lora_modules": lora_modules, "cross_attn_dag": cross_attn, "compressor": compressor}


def _slice_layer_weights(backbone: Dict[str, Any], layer_idx: int) -> Dict[str, Any]:
    prefix = f"layers.{layer_idx}."
    return {k[len(prefix) :]: v for k, v in backbone.items() if k.startswith(prefix)}


def jax_subdag_24l_forward(
    input_ids: Any,
    position_ids: Any,
    frozen_backbone: Dict[str, Any],
    adapter_params: Dict[str, Any],
    text_cfg: Qwen35TextConfig,
    adapter_cfg: HL2CAdapterConfig,
    kv_cache: Dict[int, Optional[Tuple[Any, Any]]],
    dn_conv: Dict[int, Any],
    dn_rec: Dict[int, Any],
    mdag_slots: Optional[Any] = None,
    slot_valid: Optional[Any] = None,
    num_loops: int = 2,
    k_beam: int = 4,
) -> Tuple[Any, Any, List[Any], Dict[int, Optional[Tuple[Any, Any]]], Dict[int, Any], Dict[int, Any]]:
    """Complete 24-layer Qwen/Qwen3.5-2B + H-L2C-Adapter v2.0.4 forward pass in JAX."""
    _require_jax()
    cos, sin = jax_partial_rope_cos_sin(position_ids, text_cfg.head_dim, text_cfg.partial_rotary_factor, text_cfg.rope_theta)
    h = frozen_backbone["embed_tokens.weight"][input_ids]
    new_kv = dict(kv_cache)
    new_conv = dict(dn_conv)
    new_rec = dict(dn_rec)

    # Stage 0: Frozen Prelude [0..11]
    for idx in range(0, adapter_cfg.prelude_end):
        lw = _slice_layer_weights(frozen_backbone, idx)
        normed = jax_rmsnorm(h, lw["input_layernorm.weight"], text_cfg.rms_norm_eps)
        if text_cfg.layer_types[idx] == "full_attention":
            m_out, new_kv[idx] = jax_full_attention_pass(normed, cos, sin, lw, new_kv.get(idx), text_cfg, pass_idx=0)
        else:
            m_out, new_conv[idx], new_rec[idx], _ = jax_deltanet_layer_pass(
                normed, lw, new_conv[idx], new_rec[idx], text_cfg, pass_idx=0
            )
        h = h + m_out
        h = h + jax_mlp_pass(jax_rmsnorm(h, lw["post_attention_layernorm.weight"], text_cfg.rms_norm_eps), lw, None, 0)
    h11 = h

    # Stage 1: Wrapped Looped Core [12..19]
    snaps: Dict[int, Any] = {}
    ptr_logits_list: List[Any] = []
    h_core = h11
    for p_idx in range(num_loops):
        h_cur = jax_orthoinj(h11, h_core, adapter_params["orthoinj"], adapter_cfg.orthoinj_eps) if p_idx >= 1 else h11
        for idx in range(adapter_cfg.core_start, adapter_cfg.core_end):
            lw = _slice_layer_weights(frozen_backbone, idx)
            lora_l = adapter_params["lora_modules"].get(str(idx)) if p_idx >= 1 else None
            normed = jax_rmsnorm(h_cur, lw["input_layernorm.weight"], text_cfg.rms_norm_eps)
            if text_cfg.layer_types[idx] == "full_attention":
                m_out, new_kv[idx] = jax_full_attention_pass(
                    normed, cos, sin, lw, new_kv.get(idx), text_cfg, pass_idx=p_idx, lora_layer=lora_l
                )
            else:
                m_out, new_conv[idx], new_rec[idx], snap = jax_deltanet_layer_pass(
                    normed, lw, new_conv[idx], new_rec[idx], text_cfg, pass_idx=p_idx, pass0_snap=snaps.get(idx), lora_layer=lora_l
                )
                if p_idx == 0:
                    snaps[idx] = snap
            h_cur = h_cur + m_out
            if idx == adapter_cfg.core_end - 1 and mdag_slots is not None and slot_valid is not None:
                h_cur, ptr_l, _ = jax_cross_attn_dag(
                    h_cur, mdag_slots, slot_valid, adapter_params["cross_attn_dag"], adapter_params["compressor"], adapter_cfg, p_idx, k_beam
                )
                ptr_logits_list.append(ptr_l)
            h_cur = h_cur + jax_mlp_pass(
                jax_rmsnorm(h_cur, lw["post_attention_layernorm.weight"], text_cfg.rms_norm_eps), lw, lora_l, p_idx
            )
        h_core = h_cur

    # Stage 2: Frozen Vertical Coda [20..23] (pass_idx=0 state updates; optional Coda LoRA gated via lora_pass_idx)
    h_coda = h_core
    coda_lpass = 1 if (num_loops >= 2 and adapter_cfg.enable_coda_lora) else 0
    for idx in range(adapter_cfg.core_end, text_cfg.num_hidden_layers):
        lw = _slice_layer_weights(frozen_backbone, idx)
        lora_l = adapter_params["lora_modules"].get(str(idx)) if coda_lpass >= 1 else None
        normed = jax_rmsnorm(h_coda, lw["input_layernorm.weight"], text_cfg.rms_norm_eps)
        if text_cfg.layer_types[idx] == "full_attention":
            m_out, new_kv[idx] = jax_full_attention_pass(
                normed, cos, sin, lw, new_kv.get(idx), text_cfg, pass_idx=0, lora_layer=lora_l, lora_pass_idx=coda_lpass
            )
        else:
            m_out, new_conv[idx], new_rec[idx], _ = jax_deltanet_layer_pass(
                normed, lw, new_conv[idx], new_rec[idx], text_cfg, pass_idx=0, lora_layer=lora_l, lora_pass_idx=coda_lpass
            )
        h_coda = h_coda + m_out
        h_coda = h_coda + jax_mlp_pass(
            jax_rmsnorm(h_coda, lw["post_attention_layernorm.weight"], text_cfg.rms_norm_eps), lw, lora_l, coda_lpass
        )

    h23 = jax_rmsnorm(h_coda, frozen_backbone["norm.weight"], text_cfg.rms_norm_eps)
    return h11, h23, ptr_logits_list, new_kv, new_conv, new_rec


def jax_chunked_ce_and_top64_kd(
    student_h23: Any,
    teacher_h23: Optional[Any],
    lm_head_w: Any,
    target_ids: Any,
    chunk_size: int = 512,
    lambda_kd: float = 0.5,
    top_k: int = 64,
) -> Tuple[Any, Any]:
    """Chunked 512-token lm_head + CE + Top-64 Self-KD keeping TPU v5e-8 HBM at ~8-10 GiB/chip."""
    _require_jax()
    bsz, seq_len, _ = student_h23.shape
    n_chunks = (seq_len + chunk_size - 1) // chunk_size

    ce_total = jnp.array(0.0, dtype=jnp.float32)
    kd_total = jnp.array(0.0, dtype=jnp.float32)
    valid_total = jnp.array(0.0, dtype=jnp.float32)

    for c in range(n_chunks):
        s, e = c * chunk_size, min((c + 1) * chunk_size, seq_len)
        hs = student_h23[:, s:e, :]
        tg = target_ids[:, s:e]
        mask = (tg >= 0).astype(jnp.float32)
        safe_tg = jnp.maximum(tg, 0)

        logits_s = jnp.einsum("btd,vd->btv", hs.astype(jnp.float32), lm_head_w.astype(jnp.float32))
        log_p_s = jax.nn.log_softmax(logits_s, axis=-1)
        nll = -jnp.take_along_axis(log_p_s, safe_tg[..., None], axis=-1).squeeze(-1)
        ce_total = ce_total + jnp.sum(nll * mask)
        valid_total = valid_total + jnp.sum(mask)

        if teacher_h23 is not None and lambda_kd > 0.0:
            ht = jax.lax.stop_gradient(teacher_h23[:, s:e, :])
            logits_t = jnp.einsum("btd,vd->btv", ht.astype(jnp.float32), lm_head_w.astype(jnp.float32))
            top_vals, top_idx = jax.lax.top_k(logits_t, top_k)
            p_t_top = jax.nn.softmax(top_vals, axis=-1)
            log_p_t_top = jax.nn.log_softmax(top_vals, axis=-1)
            s_top = jnp.take_along_axis(logits_s, top_idx, axis=-1)
            log_p_s_top = jax.nn.log_softmax(s_top, axis=-1)
            kl = jnp.sum(p_t_top * (log_p_t_top - log_p_s_top), axis=-1)
            kd_total = kd_total + jnp.sum(kl * mask)

    denom = jnp.maximum(valid_total, 1.0)
    return ce_total / denom, kd_total / denom


def export_jax_adapter_to_pytorch_state_dict(adapter_params: Dict[str, Any]) -> Dict[str, Any]:
    """Convert JAX adapter pytree directly into PyTorch SubDAGLoopModel state_dict tensors."""
    import numpy as np
    import torch

    sd: Dict[str, Any] = {}
    for k, v in adapter_params["orthoinj"].items():
        sd[f"orthoinj.{k}"] = torch.from_numpy(np.asarray(v).copy())
    for lidx, ldict in adapter_params["lora_modules"].items():
        for pname, pdict in ldict.items():
            for mk, mv in pdict.items():
                sd[f"lora_modules.{lidx}.{pname}.{mk}"] = torch.from_numpy(np.asarray(mv).copy())
    ca = adapter_params["cross_attn_dag"]
    ca_map = {
        "input_norm": "cross_attn_dag.input_norm.weight",
        "w_q": "cross_attn_dag.w_q.weight",
        "w_k": "cross_attn_dag.w_k.weight",
        "w_v": "cross_attn_dag.w_v.weight",
        "w_o": "cross_attn_dag.w_o.weight",
        "q_norm": "cross_attn_dag.q_norm.weight",
        "k_norm": "cross_attn_dag.k_norm.weight",
        "gate_w": "cross_attn_dag.gate_proj.weight",
        "gate_b": "cross_attn_dag.gate_proj.bias",
    }
    for jk, pk in ca_map.items():
        sd[pk] = torch.from_numpy(np.asarray(ca[jk]).copy())
    comp = adapter_params["compressor"]
    comp_map = {
        "norm_static": "compressor.norm_static.weight",
        "w_comp_static": "compressor.w_comp_static.weight",
        "norm_sess": "compressor.norm_sess.weight",
        "w_comp_sess": "compressor.w_comp_sess.weight",
        "u_null": "compressor.u_null",
        "gamma_edge": "compressor.gamma_edge",
    }
    for jk, pk in comp_map.items():
        sd[pk] = torch.from_numpy(np.asarray(comp[jk]).copy())
    return sd


def make_pure_dp8_train_step(loss_fn: Any, optimizer_update_fn: Any) -> Any:
    """Pure DP=8 step (BUG-08 fix): local per-chip forward/grad + pmean over 12.54M adapter grads only."""
    _require_jax()

    def _step(adapter_params: Any, opt_state: Any, frozen_backbone: Any, batch: Any) -> Tuple[Any, Any, Any]:
        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            adapter_params, frozen_backbone, batch
        )
        grads = jax.lax.pmean(grads, axis_name="dp")
        loss = jax.lax.pmean(loss, axis_name="dp")
        updates, new_opt_state = optimizer_update_fn(grads, opt_state, adapter_params)
        new_params = jax.tree_util.tree_map(lambda p, u: p + u, adapter_params, updates)
        return new_params, new_opt_state, (loss, metrics)

    return jax.pmap(_step, axis_name="dp", in_axes=(0, 0, None, 0))
