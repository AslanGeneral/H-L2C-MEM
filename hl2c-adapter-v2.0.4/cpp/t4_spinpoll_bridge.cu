// H-L2C-Adapter v2.0.4 Tesla T4 (sm_75, PCIe 3.0 x16) Out-of-GIL Spin-Poll Bridge
//
// Default Mode (v2.0.4 Alt B 1-Phase Pre-Compressed, closing BUG-01 & BUG-02):
//   - 99% steady-state steps: 1 Monolithic CUDA Graph (zero CPU polling, zero H2D)
//   - Boundary steps: 2 Static CUDA Graphs (Graph_Prelude [0..11], Graph_Core_And_Coda [12..23])
//     + 1 out-of-GIL C++ spin-poll thread watching cudaHostAllocMapped.
//   - Transfers all 15 parents + 60 pre-compressed 768-dim children in a SINGLE
//     cudaMemcpyHtoDAsync (113.0 KiB @ B=1; 7.06 MiB @ B=64) directly into M_DAG[1..75]
//     hidden behind Core #12..#18 (t=0), with ZERO GPU W_comp_static GEMM, ZERO mid-loop
//     host sync, and ZERO TU104 64 KiB SMEM carveout contention.
//
// Compile on T4 CUDA host:
//   nvcc -O3 -arch=sm_75 -Xcompiler "-mavx2 -mbmi2 -fPIC -pthread" -shared \
//        cpp/avx2_lsh_index.cpp cpp/t4_spinpoll_bridge.cu -o cpp/libhl2c_t4_bridge.so

#include "avx2_lsh_index.hpp"

#include <atomic>
#include <cstdint>
#include <thread>
#include <cuda_runtime.h>

namespace hl2c {

struct MappedSyncBlock {
    volatile uint32_t step_seq;      // Written by Graph_Prelude after __threadfence_system()
    uint32_t batch_size;
    uint32_t use_multi_index;
    uint32_t reserved;
    uint64_t query_bits[64 * 4];     // Up to B=64 256-bit signatures
};

// Device kernel called at the end of Graph_Prelude [0..11] to publish z_hash to host RAM.
// Must launch with a single CTA (gridDim.x == 1, blockDim.x == 256) so __syncthreads()
// strictly orders all <=256 words (B<=64 x 4 uint64) before step_seq flips.
__global__ void publish_zhash_to_host_kernel(
    const uint64_t* __restrict__ d_query_bits,
    MappedSyncBlock* __restrict__ mapped,
    uint32_t batch_size,
    uint32_t step_seq,
    uint32_t use_multi_index
) {
    const uint32_t total_words = batch_size * 4;
    for (uint32_t idx = threadIdx.x; idx < total_words; idx += blockDim.x) {
        mapped->query_bits[idx] = d_query_bits[idx];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        mapped->batch_size = batch_size;
        mapped->use_multi_index = use_multi_index;
        __threadfence_system();  // Guarantees PCIe visibility of z_hash before step_seq flips
        mapped->step_seq = step_seq;
        __threadfence_system();
    }
}

#ifdef HL2C_LEGACY_2PHASE_64SLOT
// Legacy v2.0.3 TU104 DeltaNet read-only kernel constraints for Nsight A/B ablation only:
// <= 4 KiB SMEM/CTA, 4 warps = 128 threads, <= 64 regs/thread, 64 KiB SMEM carveout.
__global__ __launch_bounds__(128, 4) void legacy_deltanet_readonly_kernel(
    const float* __restrict__ q_scaled,
    const float* __restrict__ state_s0,
    float* __restrict__ out,
    int32_t num_heads,
    int32_t dk,
    int32_t dv
) {
    extern __shared__ float smem_q[];
    const int32_t bh = blockIdx.x;
    const int32_t tid = threadIdx.x;
    if (tid < dk) {
        smem_q[tid] = q_scaled[bh * dk + tid];
    }
    __syncthreads();
    if (tid < dv) {
        float acc = 0.0f;
        const float* s_ptr = state_s0 + static_cast<size_t>(bh) * dk * dv + tid;
        for (int32_t k = 0; k < dk; ++k) {
            acc += smem_q[k] * s_ptr[k * dv];
        }
        out[bh * dv + tid] = acc;
    }
}
#endif

class T4SpinPollBridge {
public:
    T4SpinPollBridge(HL2CAVX2Index* index, int32_t max_batch = 64, int32_t k_parents = 15, int32_t d_dag = 768)
        : index_(index), max_batch_(max_batch), k_parents_(k_parents), d_dag_(d_dag) {
        cudaHostAlloc(&mapped_host_, sizeof(MappedSyncBlock), cudaHostAllocMapped);
        cudaHostGetDevicePointer(&mapped_dev_, mapped_host_, 0);
        mapped_host_->step_seq = 0;
        mapped_host_->batch_size = 0;
        mapped_host_->use_multi_index = 1;
        mapped_host_->reserved = 0;

        // Pinned staging buffer for Alt B 1-Phase 15P+60C (75 * 768 * 2 B = 115,200 B/req)
        const size_t elems_per_req = static_cast<size_t>(k_parents_ * 5) * d_dag_;
        cudaHostAlloc(&pinned_stage_u16_, static_cast<size_t>(max_batch_) * elems_per_req * sizeof(uint16_t), cudaHostAllocDefault);
        cudaHostAlloc(&pinned_pgids_, static_cast<size_t>(max_batch_) * k_parents_ * sizeof(int64_t), cudaHostAllocDefault);
        cudaHostAlloc(&pinned_cgids_, static_cast<size_t>(max_batch_) * k_parents_ * 4 * sizeof(int64_t), cudaHostAllocDefault);
        cudaHostAlloc(&pinned_dists_, static_cast<size_t>(max_batch_) * k_parents_ * sizeof(int32_t), cudaHostAllocDefault);

        // High-priority H2D Copy-Engine stream (zero SM preemption since W_comp_static is eliminated in Alt B!)
        int lo_prio = 0, hi_prio = 0;
        cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);
        cudaStreamCreateWithPriority(&stream_h2d_, cudaStreamNonBlocking, hi_prio);
        cudaEventCreateWithFlags(&h2d_ready_event_, cudaEventDisableTiming);
    }

    ~T4SpinPollBridge() {
        stop();
        if (h2d_ready_event_) cudaEventDestroy(h2d_ready_event_);
        if (stream_h2d_) cudaStreamDestroy(stream_h2d_);
        if (pinned_dists_) cudaFreeHost(pinned_dists_);
        if (pinned_cgids_) cudaFreeHost(pinned_cgids_);
        if (pinned_pgids_) cudaFreeHost(pinned_pgids_);
        if (pinned_stage_u16_) cudaFreeHost(pinned_stage_u16_);
        if (mapped_host_) cudaFreeHost(mapped_host_);
    }

    void start(uint16_t* d_mdag_static_slots, size_t mdag_slot_stride_elems) {
        d_mdag_static_slots_ = d_mdag_static_slots;
        mdag_slot_stride_elems_ = mdag_slot_stride_elems;
        running_.store(true, std::memory_order_release);
        worker_ = std::thread([this]() { this->spin_loop(); });
    }

    void stop() {
        running_.store(false, std::memory_order_release);
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    cudaStream_t stream_h2d() const { return stream_h2d_; }
    cudaEvent_t ready_event() const { return h2d_ready_event_; }
    MappedSyncBlock* mapped_device_ptr() const { return mapped_dev_; }

private:
    void spin_loop() {
        uint32_t last_seq = 0;
        const size_t elems_per_req = static_cast<size_t>(k_parents_ * 5) * d_dag_;
        while (running_.load(std::memory_order_acquire)) {
            const uint32_t cur_seq = mapped_host_->step_seq;
            if (cur_seq == last_seq) {
#if defined(__x86_64__)
                __builtin_ia32_pause();
#endif
                continue;
            }
            last_seq = cur_seq;
            const int32_t bsz = static_cast<int32_t>(mapped_host_->batch_size);
            const int32_t multi = static_cast<int32_t>(mapped_host_->use_multi_index);

            // Out-of-GIL AVX2 LSH scan + 1-Phase 15P+60C gather into pinned host staging
            hl2c_avx2_query_and_gather_1phase(
                index_,
                bsz,
                const_cast<const uint64_t*>(mapped_host_->query_bits),
                k_parents_,
                multi,
                pinned_stage_u16_,
                pinned_pgids_,
                pinned_cgids_,
                pinned_dists_
            );

            // Single 2D async H2D DMA directly into M_DAG slots 1..75 (0 GPU projection FLOPs)
            cudaMemcpy2DAsync(
                d_mdag_static_slots_,
                mdag_slot_stride_elems_ * sizeof(uint16_t),
                pinned_stage_u16_,
                elems_per_req * sizeof(uint16_t),
                elems_per_req * sizeof(uint16_t),
                static_cast<size_t>(bsz),
                cudaMemcpyHostToDevice,
                stream_h2d_
            );
            cudaEventRecord(h2d_ready_event_, stream_h2d_);
        }
    }

    HL2CAVX2Index* index_ = nullptr;
    int32_t max_batch_ = 64;
    int32_t k_parents_ = 15;
    int32_t d_dag_ = 768;

    MappedSyncBlock* mapped_host_ = nullptr;
    MappedSyncBlock* mapped_dev_ = nullptr;
    uint16_t* pinned_stage_u16_ = nullptr;
    int64_t* pinned_pgids_ = nullptr;
    int64_t* pinned_cgids_ = nullptr;
    int32_t* pinned_dists_ = nullptr;

    uint16_t* d_mdag_static_slots_ = nullptr;
    size_t mdag_slot_stride_elems_ = 0;

    cudaStream_t stream_h2d_ = nullptr;
    cudaEvent_t h2d_ready_event_ = nullptr;
    std::atomic<bool> running_{false};
    std::thread worker_;
};

}  // namespace hl2c

// C ABI exports for Python ctypes / PyTorch C++ extension callers on Tesla T4 (sm_75)
extern "C" {

void* hl2c_t4_bridge_create(HL2CAVX2Index* index, int32_t max_batch, int32_t k_parents, int32_t d_dag) {
    return new hl2c::T4SpinPollBridge(index, max_batch, k_parents, d_dag);
}

void hl2c_t4_bridge_start(void* handle, uint16_t* d_mdag_static_slots, size_t mdag_slot_stride_elems) {
    if (!handle) return;
    static_cast<hl2c::T4SpinPollBridge*>(handle)->start(d_mdag_static_slots, mdag_slot_stride_elems);
}

void hl2c_t4_bridge_publish_zhash(
    void* handle,
    const uint64_t* d_query_bits,
    uint32_t batch_size,
    uint32_t step_seq,
    void* cuda_stream_compute
) {
    if (!handle) return;
    auto* bridge = static_cast<hl2c::T4SpinPollBridge*>(handle);
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream_compute);
    // Single CTA of 256 threads guarantees __syncthreads() covers all <=64*4 words without cross-block race
    hl2c::publish_zhash_to_host_kernel<<<1, 256, 0, stream>>>(
        d_query_bits, bridge->mapped_device_ptr(), batch_size, step_seq, 1u
    );
}

void hl2c_t4_bridge_wait_h2d(void* handle, void* cuda_stream_compute) {
    if (!handle) return;
    auto* bridge = static_cast<hl2c::T4SpinPollBridge*>(handle);
    cudaStreamWaitEvent(static_cast<cudaStream_t>(cuda_stream_compute), bridge->ready_event(), 0);
}

void hl2c_t4_bridge_stop(void* handle) {
    if (!handle) return;
    static_cast<hl2c::T4SpinPollBridge*>(handle)->stop();
}

void hl2c_t4_bridge_destroy(void* handle) {
    delete static_cast<hl2c::T4SpinPollBridge*>(handle);
}

}  // extern "C"
