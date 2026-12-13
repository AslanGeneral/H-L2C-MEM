#include "avx2_lsh_index.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

struct HL2CAVX2Index {
    int32_t d_dag = 768;
    int32_t max_children = 4;
    int32_t num_tables = 16;
    int32_t max_bucket_keys = 256;
    int32_t n_parents = 0;

    // 32-byte aligned 256-bit parent keys: [n_parents, 4] uint64
    std::vector<uint64_t> parent_bits;
    // Pre-compressed 768-dim FP16/BF16 vectors in host CPU RAM (BUG-02 fix)
    std::vector<uint16_t> parent_vecs;   // [n_parents * d_dag]
    std::vector<int64_t> parent_gids;    // [n_parents]
    std::vector<uint16_t> child_vecs;    // [n_parents * max_children * d_dag]
    std::vector<int64_t> child_gids;     // [n_parents * max_children]

    // Adaptive multi-index LSH CSR tables: 10-bit bands (1024 buckets) for N<32K, 12-bit (4096) for N>=32K
    int32_t band_bits = 12;
    int32_t buckets_per_table = 4096;
    std::vector<uint32_t> bucket_offsets;
    std::vector<int32_t> bucket_entries;
};

static inline uint32_t extract_band(const uint64_t* bits_u64, int32_t table_idx, int32_t band_bits) {
    const int32_t bit_off = table_idx * 16;
    const int32_t word_idx = bit_off >> 6;
    const int32_t shift = bit_off & 63;
    const uint64_t mask = (1ULL << band_bits) - 1ULL;
    return static_cast<uint32_t>((bits_u64[word_idx] >> shift) & mask);
}

static inline int32_t hamming_256_avx2(const uint64_t* a, const uint64_t* b) {
#if defined(__AVX2__)
    // Mula, Kurz & Lemire (arXiv:1611.07612): VPSHUFB + VPSADBW 256-bit popcount
    const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
    const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
    const __m256i x = _mm256_xor_si256(va, vb);

    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
    );
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();

    const __m256i lo = _mm256_and_si256(x, low_mask);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), low_mask);
    const __m256i pop_bytes = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
    const __m256i sad = _mm256_sad_epu8(pop_bytes, zero);

    // Sum the four 64-bit horizontal partial sums
    const __m128i lo128 = _mm256_castsi256_si128(sad);
    const __m128i hi128 = _mm256_extracti128_si256(sad, 1);
    const __m128i sum128 = _mm_add_epi64(lo128, hi128);
    const uint64_t lane0 = static_cast<uint64_t>(_mm_cvtsi128_si64(sum128));
    const uint64_t lane1 = static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_srli_si128(sum128, 8)));
    return static_cast<int32_t>(lane0 + lane1);
#else
    int32_t d = 0;
    for (int i = 0; i < 4; ++i) {
        d += __builtin_popcountll(a[i] ^ b[i]);
    }
    return d;
#endif
}

struct DistIdx {
    int32_t dist;
    int32_t idx;
};

static inline void topk_insert(DistIdx* heap, int32_t k, int32_t dist, int32_t idx) {
    // Simple insertion-maintained sorted tiny array (k=15 fits in 2 cache lines)
    if (dist >= heap[k - 1].dist) {
        return;
    }
    int32_t pos = k - 1;
    while (pos > 0 && dist < heap[pos - 1].dist) {
        heap[pos] = heap[pos - 1];
        --pos;
    }
    heap[pos] = {dist, idx};
}

extern "C" {

int32_t hl2c_avx2_is_hardware_accelerated(void) {
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

HL2CAVX2Index* hl2c_avx2_create(
    int32_t d_dag,
    int32_t max_children,
    int32_t num_tables,
    int32_t max_bucket_keys
) {
    auto* idx = new HL2CAVX2Index();
    idx->d_dag = d_dag;
    idx->max_children = max_children;
    idx->num_tables = std::max(1, std::min(16, num_tables));
    idx->max_bucket_keys = std::max(1, max_bucket_keys);
    return idx;
}

void hl2c_avx2_destroy(HL2CAVX2Index* idx) {
    delete idx;
}

int32_t hl2c_avx2_build(
    HL2CAVX2Index* idx,
    int32_t n_parents,
    const uint64_t* parent_bits_u64,
    const uint16_t* parent_vecs_u16,
    const int64_t* parent_gids,
    const uint16_t* child_vecs_u16,
    const int64_t* child_gids
) {
    if (!idx || n_parents < 0) return -1;
    idx->n_parents = n_parents;

    idx->parent_bits.assign(parent_bits_u64, parent_bits_u64 + static_cast<size_t>(n_parents) * 4);
    idx->parent_vecs.assign(parent_vecs_u16, parent_vecs_u16 + static_cast<size_t>(n_parents) * idx->d_dag);
    idx->parent_gids.assign(parent_gids, parent_gids + n_parents);
    idx->child_vecs.assign(
        child_vecs_u16,
        child_vecs_u16 + static_cast<size_t>(n_parents) * idx->max_children * idx->d_dag
    );
    idx->child_gids.assign(
        child_gids,
        child_gids + static_cast<size_t>(n_parents) * idx->max_children
    );

    // Adaptive band width: 10-bit (1024 buckets) for N < 32K, 12-bit (4096 buckets) for N >= 32K
    idx->band_bits = (n_parents < 32768) ? 10 : 12;
    idx->buckets_per_table = 1 << idx->band_bits;
    const int32_t T = idx->num_tables;
    const int32_t B = idx->buckets_per_table;
    std::vector<uint32_t> counts(static_cast<size_t>(T) * B, 0);

    for (int32_t i = 0; i < n_parents; ++i) {
        const uint64_t* bits_ptr = &idx->parent_bits[static_cast<size_t>(i) * 4];
        for (int32_t t = 0; t < T; ++t) {
            const uint32_t band = extract_band(bits_ptr, t, idx->band_bits);
            uint32_t& c = counts[static_cast<size_t>(t) * B + band];
            if (c < static_cast<uint32_t>(idx->max_bucket_keys)) {
                ++c;
            }
        }
    }

    idx->bucket_offsets.resize(static_cast<size_t>(T) * B + 1);
    uint32_t running = 0;
    for (size_t b = 0; b < static_cast<size_t>(T) * B; ++b) {
        idx->bucket_offsets[b] = running;
        running += counts[b];
    }
    idx->bucket_offsets[static_cast<size_t>(T) * B] = running;

    idx->bucket_entries.resize(running);
    std::vector<uint32_t> cursor = idx->bucket_offsets;

    for (int32_t i = 0; i < n_parents; ++i) {
        const uint64_t* bits_ptr = &idx->parent_bits[static_cast<size_t>(i) * 4];
        for (int32_t t = 0; t < T; ++t) {
            const uint32_t band = extract_band(bits_ptr, t, idx->band_bits);
            const size_t slot = static_cast<size_t>(t) * B + band;
            if (cursor[slot] < idx->bucket_offsets[slot + 1]) {
                idx->bucket_entries[cursor[slot]++] = i;
            }
        }
    }
    return n_parents;
}

int32_t hl2c_avx2_query_exact(
    const HL2CAVX2Index* idx,
    int32_t batch_size,
    const uint64_t* query_bits_u64,
    int32_t k,
    int32_t* out_indices,
    int32_t* out_dists
) {
    if (!idx || batch_size <= 0 || k <= 0) return -1;
    const int32_t n = idx->n_parents;
    const int32_t k_eff = std::min(k, n);
    std::vector<DistIdx> topk(static_cast<size_t>(k));

    for (int32_t b = 0; b < batch_size; ++b) {
        for (int32_t i = 0; i < k; ++i) {
            topk[i] = {std::numeric_limits<int32_t>::max(), -1};
        }
        const uint64_t* q = query_bits_u64 + static_cast<size_t>(b) * 4;
        const uint64_t* keys = idx->parent_bits.data();
        for (int32_t i = 0; i < n; ++i) {
            const int32_t d = hamming_256_avx2(q, keys + static_cast<size_t>(i) * 4);
            topk_insert(topk.data(), k_eff, d, i);
        }
        for (int32_t i = 0; i < k; ++i) {
            out_indices[static_cast<size_t>(b) * k + i] = topk[i].idx;
            out_dists[static_cast<size_t>(b) * k + i] = topk[i].dist;
        }
    }
    return batch_size * n;
}

int32_t hl2c_avx2_query_multi_index(
    const HL2CAVX2Index* idx,
    int32_t batch_size,
    const uint64_t* query_bits_u64,
    int32_t k,
    int32_t* out_indices,
    int32_t* out_dists
) {
    if (!idx || batch_size <= 0 || k <= 0) return -1;
    const int32_t n = idx->n_parents;
    const int32_t T = idx->num_tables;
    const int32_t B = idx->buckets_per_table;
    const int32_t bb = idx->band_bits;
    const int32_t k_eff = std::min(k, n);

    int32_t total_scanned = 0;

#pragma omp parallel if(batch_size >= 4) reduction(+:total_scanned)
    {
        // Zero-allocation reusable per-thread stamp buffer eliminates heap/page-fault p99 spikes
        thread_local std::vector<uint32_t> visited;
        thread_local uint32_t stamp = 1;
        if (visited.size() < static_cast<size_t>(n)) {
            visited.assign(static_cast<size_t>(n), 0);
            stamp = 1;
        }
        std::vector<DistIdx> topk(static_cast<size_t>(k));

#pragma omp for schedule(static)
        for (int32_t b = 0; b < batch_size; ++b) {
            if (stamp == std::numeric_limits<uint32_t>::max()) {
                std::fill(visited.begin(), visited.end(), 0);
                stamp = 1;
            }
            for (int32_t i = 0; i < k; ++i) {
                topk[i] = {std::numeric_limits<int32_t>::max(), -1};
            }
            const uint64_t* q = query_bits_u64 + static_cast<size_t>(b) * 4;
            const uint64_t* keys = idx->parent_bits.data();

            int32_t found = 0;
            for (int32_t t = 0; t < T; ++t) {
                const uint32_t band = extract_band(q, t, bb);
                const size_t slot = static_cast<size_t>(t) * B + band;
                const uint32_t start = idx->bucket_offsets[slot];
                const uint32_t end = idx->bucket_offsets[slot + 1];
                for (uint32_t pos = start; pos < end; ++pos) {
                    const int32_t cand = idx->bucket_entries[pos];
                    if (visited[cand] == stamp) continue;
                    visited[cand] = stamp;
                    ++found;
                    const int32_t d = hamming_256_avx2(q, keys + static_cast<size_t>(cand) * 4);
                    topk_insert(topk.data(), k_eff, d, cand);
                }
            }
            if (found < k_eff) {
                for (int32_t cand = 0; cand < n; ++cand) {
                    if (visited[cand] == stamp) continue;
                    visited[cand] = stamp;
                    ++found;
                    const int32_t d = hamming_256_avx2(q, keys + static_cast<size_t>(cand) * 4);
                    topk_insert(topk.data(), k_eff, d, cand);
                }
            }
            total_scanned += found;
            ++stamp;

            for (int32_t i = 0; i < k; ++i) {
                out_indices[static_cast<size_t>(b) * k + i] = topk[i].idx;
                out_dists[static_cast<size_t>(b) * k + i] = topk[i].dist;
            }
        }
    }
    return total_scanned;
}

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
) {
    if (!idx || batch_size <= 0 || k <= 0) return -1.0;
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<int32_t> indices(static_cast<size_t>(batch_size) * k, -1);
    if (use_multi_index) {
        hl2c_avx2_query_multi_index(idx, batch_size, query_bits_u64, k, indices.data(), out_dists);
    } else {
        hl2c_avx2_query_exact(idx, batch_size, query_bits_u64, k, indices.data(), out_dists);
    }

    const int32_t d = idx->d_dag;
    const int32_t mc = idx->max_children;
    const int32_t stride_req = (k + k * mc) * d;
    const size_t parent_bytes = static_cast<size_t>(d) * sizeof(uint16_t);
    const size_t children_bytes = static_cast<size_t>(mc) * d * sizeof(uint16_t);

#pragma omp parallel for if(batch_size >= 4) schedule(static)
    for (int32_t b = 0; b < batch_size; ++b) {
        uint16_t* dst_parents = out_packed_u16 + static_cast<size_t>(b) * stride_req;
        uint16_t* dst_children = dst_parents + static_cast<size_t>(k) * d;
        int64_t* dst_pgids = out_parent_gids + static_cast<size_t>(b) * k;
        int64_t* dst_cgids = out_child_gids + static_cast<size_t>(b) * k * mc;

        for (int32_t p = 0; p < k; ++p) {
            const int32_t node = indices[static_cast<size_t>(b) * k + p];
            if (node < 0) {
                dst_pgids[p] = -1;
                std::memset(dst_parents + static_cast<size_t>(p) * d, 0, parent_bytes);
                std::memset(dst_children + static_cast<size_t>(p) * mc * d, 0, children_bytes);
                for (int32_t c = 0; c < mc; ++c) dst_cgids[p * mc + c] = -1;
                continue;
            }
            dst_pgids[p] = idx->parent_gids[node];
            std::memcpy(
                dst_parents + static_cast<size_t>(p) * d,
                idx->parent_vecs.data() + static_cast<size_t>(node) * d,
                parent_bytes
            );
            std::memcpy(
                dst_children + static_cast<size_t>(p) * mc * d,
                idx->child_vecs.data() + static_cast<size_t>(node) * mc * d,
                children_bytes
            );
            std::memcpy(
                dst_cgids + static_cast<size_t>(p) * mc,
                idx->child_gids.data() + static_cast<size_t>(node) * mc,
                static_cast<size_t>(mc) * sizeof(int64_t)
            );
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

}  // extern "C"
