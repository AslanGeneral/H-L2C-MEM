"""Standalone model loader and O(1) inference helper for H-L2C v2.2."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from hl2c_adapter.adapter_pt import SubDAGLoopModel
from hl2c_adapter.backbone_pt import HybridKVCache
from hl2c_adapter.config import HL2CAdapterConfig, Qwen35TextConfig
from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache
from hl2c_v22.turing_sm75_patch import apply_turing_sm75_patches


def default_repo_root() -> Path:
    """Return the root directory of the H-L2C v2.2 core repository."""
    return Path(__file__).resolve().parents[1]


def resolve_adapter_ckpt(
    adapter_ckpt: Optional[str | Path] = None,
    repo_root: Optional[Path] = None,
) -> Path:
    """Locate the pre-trained H-L2C FP16 adapter checkpoint."""
    if adapter_ckpt is not None:
        p = Path(adapter_ckpt).expanduser().resolve()
        if p.exists():
            return p
        raise FileNotFoundError(f"Adapter checkpoint not found: {p}")

    root = Path(repo_root).resolve() if repo_root is not None else default_repo_root()
    candidates = [
        root / "weights" / "adapter_v204_fp16.pt",
        root / "hl2c-adapter-v2.0.4" / "artifacts" / "production_release" / "adapter_v204_fp16.pt",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Adapter checkpoint not found in: {candidates}")


def resolve_model_dir(
    model_id: str = "Qwen/Qwen3.5-2B",
    model_dir: Optional[str | Path] = None,
    repo_root: Optional[Path] = None,
) -> Path:
    """Locate local Hugging Face weights or download them into hf_cache/."""
    root = Path(repo_root).resolve() if repo_root is not None else default_repo_root()
    candidates: List[Path] = []
    if model_dir is not None:
        candidates.append(Path(model_dir).expanduser().resolve())
    candidates.extend([
        root / "hf_cache" / "Qwen3.5-2B",
        root / "models" / "Qwen3.5-2B",
    ])
    for cand in candidates:
        if (cand / "config.json").exists() and list(cand.glob("*.safetensors")):
            return cand

    from huggingface_hub import snapshot_download

    target = Path(model_dir).expanduser().resolve() if model_dir is not None else (root / "hf_cache" / "Qwen3.5-2B")
    target.mkdir(parents=True, exist_ok=True)
    print(f"[HF] Downloading {model_id} into {target} ...")
    snapshot_download(
        repo_id=model_id,
        local_dir=str(target),
        allow_patterns=["*.safetensors", "*.json", "tokenizer*", "vocab*", "merges*"],
    )
    return target


def load_hl2c_v22(
    model_id: str = "Qwen/Qwen3.5-2B",
    model_dir: Optional[str | Path] = None,
    adapter_ckpt: Optional[str | Path] = None,
    load_adapter: bool = True,
    device: Optional[torch.device | str] = None,
    apply_patches: bool = True,
    enable_coda_lora: bool = False,
    mdag_slots: int = 128,
) -> Tuple[SubDAGLoopModel, Any, Dict[str, Any]]:
    """Load Qwen/Qwen3.5-2B, attach the H-L2C v2.2 adapter, and apply hardware patches."""
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, torch.device):
        dev = device
    else:
        dev = torch.device(device)

    resolved_model_dir = resolve_model_dir(model_id=model_id, model_dir=model_dir)
    tc = Qwen35TextConfig.from_hf_json(resolved_model_dir / "config.json")
    ac = HL2CAdapterConfig(mdag_slots=mdag_slots, enable_coda_lora=enable_coda_lora)
    model = SubDAGLoopModel(tc, ac)

    state: Dict[str, torch.Tensor] = {}
    for sf in sorted(resolved_model_dir.glob("*.safetensors")):
        state.update(load_file(str(sf)))
    load_stats = model.backbone.load_from_hf_state_dict(state, strict=True)

    # Guard against PyTorch 2.11 reporting emulated BF16 support on Turing sm_75 GPUs.
    has_native_bf16 = (
        dev.type == "cuda"
        and torch.cuda.get_device_capability(dev)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    dtype = torch.bfloat16 if has_native_bf16 else (torch.float16 if dev.type == "cuda" else torch.float32)
    model = model.to(device=dev, dtype=dtype).eval()

    adapter_info: Dict[str, Any] = {"loaded": False, "path": None}
    if load_adapter:
        resolved_adapter = resolve_adapter_ckpt(adapter_ckpt=adapter_ckpt)
        ckpt = torch.load(resolved_adapter, map_location=dev, weights_only=False)
        sd = ckpt.get("adapter_state_dict", ckpt)
        sd_cast = {
            k: (
                v.to(device=dev, dtype=dtype)
                if isinstance(v, torch.Tensor) and v.is_floating_point()
                else (v.to(device=dev) if isinstance(v, torch.Tensor) else v)
            )
            for k, v in sd.items()
        }
        missing, unexpected = model.load_state_dict(sd_cast, strict=False)
        nb_miss = [k for k in missing if not k.startswith("backbone.") and not k.startswith("lsh.")]
        if nb_miss or unexpected:
            print(f"[load note] non_backbone_missing={nb_miss[:5]}, unexpected={unexpected[:5]}")
        adapter_info = {
            "loaded": True,
            "path": str(resolved_adapter),
            "non_backbone_missing": nb_miss,
            "unexpected": unexpected,
        }

    tokenizer = AutoTokenizer.from_pretrained(str(resolved_model_dir))
    turing_info: Optional[Dict[str, Any]] = None
    if apply_patches:
        turing_info = apply_turing_sm75_patches(model.backbone)

    info: Dict[str, Any] = {
        "device": str(dev),
        "dtype": str(dtype),
        "model_dir": str(resolved_model_dir),
        "adapter_ckpt": adapter_info["path"],
        "adapter": adapter_info,
        "load_stats": load_stats,
        "turing_info": turing_info,
    }
    return model, tokenizer, info


def generate_hl2c_v22(
    model: SubDAGLoopModel,
    tokenizer: Any,
    prompt: str,
    *,
    mode: str = "hl2c_r2",
    t_keep: int = 1024,
    kv_bits: int = 8,
    deltanet_dtype: str = "fp32",
    chunk_size: int = 128,
    n_sink: int = 16,
    page_size: int = 64,
    residual_len: int = 128,
    max_new_tokens: int = 128,
    use_chat_template: bool = False,
) -> Dict[str, Any]:
    """Run chunked prefill and O(1) greedy generation in hl2c_r2 or stock_r1 mode."""
    if mode not in ("hl2c_r2", "stock_r1"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'hl2c_r2' or 'stock_r1'.")

    prompt_text = prompt
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        try:
            prompt_text = str(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        except Exception:
            prompt_text = prompt

    dev = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt_text, return_tensors="pt").to(dev)
    seq_len = int(prompt_ids.shape[1])
    if seq_len == 0:
        raise ValueError("Prompt tokenized to 0 tokens.")

    if mode == "stock_r1":
        cache: HybridKVCache = HybridKVCache(model.text_cfg, n_sink=n_sink, t_keep=max(t_keep, 16384))
        num_loops = 1
        do_evict = False
    else:
        cache = FastContiguousKIVICache(
            model.text_cfg,
            n_sink=n_sink,
            t_keep=t_keep,
            page_size=page_size,
            kv_bits=kv_bits,
            residual_len=residual_len,
            deltanet_state_dtype=deltanet_dtype,
        )
        num_loops = 2
        do_evict = True

    t0 = time.perf_counter()
    with torch.no_grad():
        out = None
        for s in range(0, seq_len, chunk_size):
            c_ids = prompt_ids[:, s : min(s + chunk_size, seq_len)]
            out = model(c_ids, cache=cache, num_loops=num_loops, compute_logits=(s + chunk_size >= seq_len))
            if do_evict:
                cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)
        assert out is not None

        eos_id = getattr(tokenizer, "eos_token_id", None)
        gen_ids: List[int] = []
        if max_new_tokens > 0:
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            for step in range(max_new_tokens):
                tid = int(next_tok.item())
                if eos_id is not None and tid == eos_id:
                    break
                gen_ids.append(tid)
                if step + 1 >= max_new_tokens:
                    break
                out = model(next_tok, cache=cache, num_loops=num_loops, compute_logits=True)
                if do_evict:
                    cache.evict_full_kv_if_needed(w_chunk=page_size, t_keep_override=t_keep)
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)

    return {
        "text": text,
        "gen_ids": gen_ids,
        "prompt_tokens": seq_len,
        "generated_tokens": len(gen_ids),
        "elapsed_s": elapsed_s,
        "cache_summary": cache.clone_state_summary(),
    }
