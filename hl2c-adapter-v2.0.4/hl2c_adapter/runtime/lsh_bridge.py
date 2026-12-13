"""Python ctypes bridge to the compiled C++17 AVX2 (VPSHUFB + VPSADBW) LSH & 1-Phase gather engine."""

from __future__ import annotations

import ctypes
from pathlib import Path
import subprocess
from typing import Optional, Tuple

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[2]
_CPP_SRC = _REPO_ROOT / "cpp" / "avx2_lsh_index.cpp"
_SO_PATH = _REPO_ROOT / "cpp" / "libhl2c_avx2_lsh.so"


def compile_avx2_shared_lib(force: bool = False) -> Path:
    """Compile cpp/avx2_lsh_index.cpp with -O3 -mavx2 -mbmi2 into libhl2c_avx2_lsh.so."""
    if _SO_PATH.exists() and not force:
        return _SO_PATH
    cmd = [
        "g++",
        "-O3",
        "-std=c++17",
        "-mavx2",
        "-mbmi2",
        "-fopenmp",
        "-fPIC",
        "-shared",
        str(_CPP_SRC),
        "-o",
        str(_SO_PATH),
    ]
    subprocess.run(cmd, check=True)
    return _SO_PATH


class AVX2SubDAGIndex:
    """Out-of-GIL C++17 AVX2 256-bit multi-index LSH scanner & Alt B 1-Phase 15P+60C gatherer."""

    def __init__(
        self,
        d_dag: int = 768,
        max_children: int = 4,
        num_tables: int = 16,
        max_bucket_keys: int = 256,
    ) -> None:
        self.d_dag = d_dag
        self.max_children = max_children
        self.num_tables = num_tables
        self.max_bucket_keys = max_bucket_keys

        so_path = compile_avx2_shared_lib(force=False)
        self._lib = ctypes.CDLL(str(so_path))
        self._bind_signatures()
        self._handle = self._lib.hl2c_avx2_create(d_dag, max_children, num_tables, max_bucket_keys)
        if not self._handle:
            raise RuntimeError("Failed to allocate HL2CAVX2Index")
        self.n_parents = 0

    def _bind_signatures(self) -> None:
        c_void_p = ctypes.c_void_p
        c_i32 = ctypes.c_int32
        c_u64_p = ctypes.POINTER(ctypes.c_uint64)
        c_u16_p = ctypes.POINTER(ctypes.c_uint16)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)

        self._lib.hl2c_avx2_is_hardware_accelerated.restype = c_i32
        self._lib.hl2c_avx2_create.argtypes = [c_i32, c_i32, c_i32, c_i32]
        self._lib.hl2c_avx2_create.restype = c_void_p
        self._lib.hl2c_avx2_destroy.argtypes = [c_void_p]
        self._lib.hl2c_avx2_destroy.restype = None

        self._lib.hl2c_avx2_build.argtypes = [
            c_void_p, c_i32, c_u64_p, c_u16_p, c_i64_p, c_u16_p, c_i64_p
        ]
        self._lib.hl2c_avx2_build.restype = c_i32

        self._lib.hl2c_avx2_query_exact.argtypes = [
            c_void_p, c_i32, c_u64_p, c_i32, c_i32_p, c_i32_p
        ]
        self._lib.hl2c_avx2_query_exact.restype = c_i32

        self._lib.hl2c_avx2_query_multi_index.argtypes = [
            c_void_p, c_i32, c_u64_p, c_i32, c_i32_p, c_i32_p
        ]
        self._lib.hl2c_avx2_query_multi_index.restype = c_i32

        self._lib.hl2c_avx2_query_and_gather_1phase.argtypes = [
            c_void_p, c_i32, c_u64_p, c_i32, c_i32, c_u16_p, c_i64_p, c_i64_p, c_i32_p
        ]
        self._lib.hl2c_avx2_query_and_gather_1phase.restype = ctypes.c_double

    @property
    def hardware_avx2(self) -> bool:
        return bool(self._lib.hl2c_avx2_is_hardware_accelerated())

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.hl2c_avx2_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def build(
        self,
        parent_bits_u64: np.ndarray,
        parent_vecs_fp16: np.ndarray,
        parent_gids: np.ndarray,
        child_vecs_fp16: np.ndarray,
        child_gids: np.ndarray,
    ) -> int:
        p_bits = np.ascontiguousarray(parent_bits_u64, dtype=np.uint64)
        p_vecs = np.ascontiguousarray(parent_vecs_fp16, dtype=np.float16).view(np.uint16)
        p_gids = np.ascontiguousarray(parent_gids, dtype=np.int64)
        c_vecs = np.ascontiguousarray(child_vecs_fp16, dtype=np.float16).view(np.uint16)
        c_gids = np.ascontiguousarray(child_gids, dtype=np.int64)

        n = int(p_bits.shape[0])
        assert p_bits.shape == (n, 4)
        assert p_vecs.shape == (n, self.d_dag)
        assert c_vecs.shape == (n, self.max_children, self.d_dag)
        assert c_gids.shape == (n, self.max_children)

        rc = self._lib.hl2c_avx2_build(
            self._handle,
            n,
            p_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            p_vecs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            p_gids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            c_vecs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            c_gids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        if rc < 0:
            raise RuntimeError(f"hl2c_avx2_build failed with code {rc}")
        self.n_parents = n
        return rc

    def query(
        self,
        query_bits_u64: np.ndarray,
        k: int = 15,
        use_multi_index: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        q = np.ascontiguousarray(query_bits_u64, dtype=np.uint64)
        if q.ndim == 1:
            q = q[None, :]
        bsz = int(q.shape[0])
        out_idx = np.empty((bsz, k), dtype=np.int32)
        out_dist = np.empty((bsz, k), dtype=np.int32)
        fn = self._lib.hl2c_avx2_query_multi_index if use_multi_index else self._lib.hl2c_avx2_query_exact
        scanned = fn(
            self._handle,
            bsz,
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            k,
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_dist.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out_idx, out_dist, int(scanned)

    def query_and_gather_1phase(
        self,
        query_bits_u64: np.ndarray,
        k: int = 15,
        use_multi_index: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Execute AVX2 LSH + Alt B 1-Phase 15P+60C gather into a single contiguous staging array.

        Returns (parent_vecs_fp16 [B,k,d], child_vecs_fp16 [B,k,4,d], parent_gids [B,k],
                 child_gids [B,k,4], dists [B,k], elapsed_us).
        """
        q = np.ascontiguousarray(query_bits_u64, dtype=np.uint64)
        if q.ndim == 1:
            q = q[None, :]
        bsz = int(q.shape[0])
        total_nodes = k + k * self.max_children
        packed_u16 = np.empty((bsz, total_nodes, self.d_dag), dtype=np.uint16)
        out_pgids = np.empty((bsz, k), dtype=np.int64)
        out_cgids = np.empty((bsz, k, self.max_children), dtype=np.int64)
        out_dists = np.empty((bsz, k), dtype=np.int32)

        elapsed_us = float(
            self._lib.hl2c_avx2_query_and_gather_1phase(
                self._handle,
                bsz,
                q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                k,
                1 if use_multi_index else 0,
                packed_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                out_pgids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_cgids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_dists.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
        )
        packed_fp16 = packed_u16.view(np.float16)
        p_vecs = packed_fp16[:, :k, :]
        c_vecs = packed_fp16[:, k:, :].reshape(bsz, k, self.max_children, self.d_dag)
        return p_vecs, c_vecs, out_pgids, out_cgids, out_dists, elapsed_us
