#pragma once

#include <cstdint>
#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle for the AVX2 256-bit multi-index LSH & 1-Phase 15P+60C gather engine
typedef struct HL2CAVX2Index HL2CAVX2Index;

// Create a new index.
// d_dag: compressed vector dim (default 768, stored as uint16_t FP16/BF16 elements)
// max_children: children per parent (default 4)
// num_tables: multi-index band tables (default 16, each 16 bits over 256-bit signature)
// max_bucket_keys: cap per bucket to guarantee bounded O(1) scan latency (default 256)
HL2CAVX2Index* hl2c_avx2_create(
    int32_t d_dag,
    int32_t max_children,
    int32_t num_tables,
    int32_t max_bucket_keys
);

void hl2c_avx2_destroy(HL2CAVX2Index* idx);

// Populate the static corpus in host CPU RAM (pre-compressed 768-dim FP16/BF16, BUG-02 fix).
// n_parents: number of parent super-nodes (N = 10^4 .. 10^6)
// parent_bits_u64: [n_parents, 4] packed 256-bit LSH signatures
// parent_vecs_u16: [n_parents, d_dag] pre-compressed FP16/BF16 parent vectors
// parent_gids:     [n_parents] global parent IDs
// child_vecs_u16:  [n_parents, max_children, d_dag] pre-compressed child vectors
// child_gids:      [n_parents, max_children] global child IDs (-1 for empty)
int32_t hl2c_avx2_build(
    HL2CAVX2Index* idx,
    int32_t n_parents,
    const uint64_t* parent_bits_u64,
    const uint16_t* parent_vecs_u16,
    const int64_t* parent_gids,
    const uint16_t* child_vecs_u16,
    const int64_t* child_gids
);

// Exact full-corpus AVX2 (VPSHUFB + VPSADBW) Hamming top-k scan for a batch of B queries.
// out_indices: [B, k] parent indices
// out_dists:   [B, k] exact Hamming distances in [0..256]
int32_t hl2c_avx2_query_exact(
    const HL2CAVX2Index* idx,
    int32_t batch_size,
    const uint64_t* query_bits_u64,
    int32_t k,
    int32_t* out_indices,
    int32_t* out_dists
);

// Multi-index LSH bucketed AVX2 scan (<= max_bucket_keys per table) with candidate dedup.
// Returns number of unique candidates scanned across batch (or negative on error).
int32_t hl2c_avx2_query_multi_index(
    const HL2CAVX2Index* idx,
    int32_t batch_size,
    const uint64_t* query_bits_u64,
    int32_t k,
    int32_t* out_indices,
    int32_t* out_dists
);

// Alt B 1-Phase Pre-Compressed Gather (BUG-01 & BUG-02 fix):
// Runs AVX2 LSH scan (multi_index=1 or exact=0) and packs all k parents + k*max_children
// pre-compressed 768-dim vectors directly into contiguous staging buffers ready for
// a single cudaMemcpyHtoDAsync (113.0 KiB @ B=1, 7.06 MiB @ B=64).
// out_packed_u16: [B, k + k*max_children, d_dag] (slots 1..15 followed by slots 16..75)
// out_parent_gids: [B, k]
// out_child_gids:  [B, k, max_children]
double hl2c_avx2_query_and_gather_1phase(
    const HL2CAVX2Index* idx,
    int32_t batch_size,
    const uint64_t* query_bits_u64,
    int32_t k,
    int32_t use_multi_index,
    uint16_t* out_packed_u16,
    int64_t* out_parent_gids,
    int64_t* out_child_gids,
    int32_t* out_dists
);

// Returns 1 if compiled with AVX2 hardware intrinsics, 0 if scalar fallback.
int32_t hl2c_avx2_is_hardware_accelerated(void);

#ifdef __cplusplus
}
#endif
