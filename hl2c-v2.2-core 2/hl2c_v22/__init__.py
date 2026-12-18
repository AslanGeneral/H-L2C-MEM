"""H-L2C v2.2 core runtime, O(1) KIVI KV cache, Sub-DAG router, and model loader."""

from hl2c_v22.kv_cache_v22 import KIVIHybridKVCache
from hl2c_v22.kv_cache_v22_fast import FastContiguousKIVICache
from hl2c_v22.loader import (
    generate_hl2c_v22,
    load_hl2c_v22,
    resolve_adapter_ckpt,
    resolve_model_dir,
)
from hl2c_v22.subdag_v22 import CenterRadiusParentIndex, SubDAGv22Router
from hl2c_v22.turing_sm75_patch import apply_turing_sm75_patches, batched_greedy_generate_exact

__version__ = "2.2.0"

__all__ = [
    "__version__",
    "FastContiguousKIVICache",
    "KIVIHybridKVCache",
    "SubDAGv22Router",
    "CenterRadiusParentIndex",
    "apply_turing_sm75_patches",
    "batched_greedy_generate_exact",
    "load_hl2c_v22",
    "generate_hl2c_v22",
    "resolve_adapter_ckpt",
    "resolve_model_dir",
]
