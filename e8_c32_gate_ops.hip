// E8/C32 gfx936 gate with a shared rendezvous for LDS publication and reuse.
#include <hip/hip_runtime.h>
#include <tl_templates/hcu/atomic.h>
#include <tl_templates/hcu/gemm.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/reduce.h>
#include <tl_templates/hcu/scan.h>
#include <tl_templates/hcu/threadblock_swizzle.h>
#include <tl_templates/hcu/debug.h>
#include <tl_templates/hcu/barrier.h>

namespace v41_e8_short_gate {

constexpr int experts = 8;
constexpr int capacity = 32;
constexpr int hidden = 5120;
constexpr int intermediate = 2304;
constexpr int tile_k = 512;
constexpr int phases = tile_k / 32;
constexpr int tile_elements = 16 * tile_k;
static_assert(2 * 2 * tile_elements * sizeof(bfloat16_t) == 65536);

template <int Cache>
__device__ __forceinline__ void direct_copy(
    bfloat16_t* dest, int32x4_t resource, uint32_t lane_bytes, uint32_t wave_bytes) {
  auto* lds = reinterpret_cast<__attribute__((address_space(3))) int*>(
      reinterpret_cast<uintptr_t>(dest));
  __builtin_amdgcn_raw_buffer_load_async_lds(resource, lds, 16, lane_bytes, wave_bytes, 0, Cache);
}

template <int WeightK, int Cache>
__device__ __forceinline__ void load_w(
    bfloat16_t* shared, int32x4_t w, int k, int lane) {
  constexpr int lanes_per_row = WeightK / 8;
  constexpr int rows_per_issue = 64 / lanes_per_row;
  #pragma unroll
  for (int stripe = 0; stripe < 16 / rows_per_issue; ++stripe) {
    const int first = stripe * rows_per_issue;
    const int lane_row = lane / lanes_per_row;
    const int lane_chunk = lane & (lanes_per_row - 1);
    const int row = first + lane_row;
    const int xor_chunk = row & 7;
    const int source_row = (first & 7) + (first / 8) * intermediate;
    direct_copy<Cache>(shared + first * WeightK + lane * 8, w,
                       lane_row * hidden * 2 + (lane_chunk ^ xor_chunk) * 16,
                       (source_row * hidden + k) * 2);
  }
  tl::cp_async_commit();
}

__device__ __forceinline__ void issue_a(
    bfloat16_t* tile, int32x4_t resource, int start, int lane) {
#pragma unroll
  for (int row = 0; row < 16; ++row) {
    const int raw_vector = lane ^ row;
    const uint32_t bytes = (row * hidden + start + raw_vector * 8) * sizeof(bfloat16_t);
    direct_copy<0>(tile + row * tile_k + lane * 8, resource, bytes, 0);
  }
  tl::cp_async_commit();
}

template <int Pending>
__device__ __forceinline__ void publish() {
  __builtin_amdgcn_sched_barrier(0);
  tl::cp_async_wait<Pending>();
  __builtin_amdgcn_sched_barrier(0);
  __syncthreads();
}

__device__ __forceinline__ void retire() {
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __syncthreads();
  __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void snapshot_a(
    uint4 (&reused)[phases], const bfloat16_t* tile, int lane) {
  const int row = lane & 15;
#pragma unroll
  for (int phase = 0; phase < phases; ++phase) {
    const int vector = (phase * 4 + (lane >> 4)) ^ row;
    reused[phase] = *reinterpret_cast<const uint4*>(tile + row * tile_k + vector * 8);
  }
}

__device__ __forceinline__ void project(
    float32x4& result, const uint4 (&reused)[phases], const bfloat16_t* tile, int lane) {
  const int row = lane & 15;
  const auto* weights = tile + row * tile_k;
  for (int phase = 0; phase < phases; ++phase) {
    const int vector = (phase * 4 + (lane >> 4)) ^ (row & 7);
    const uint4 fragment = *reinterpret_cast<const uint4*>(weights + vector * 8);
    const auto* w = reinterpret_cast<const bfloat16x4_vec*>(&fragment);
    const auto* a = reinterpret_cast<const bfloat16x4_vec*>(&reused[phase]);
    result = __builtin_hcu_mmac_f32_16x16x16_bf16(w[0], a[0], result);
    result = __builtin_hcu_mmac_f32_16x16x16_bf16(w[1], a[1], result);
  }
}

__device__ __forceinline__ void store(
    bfloat16_t* output, const float* route, float32x4 result,
    int expert, int column, int valid, int lane) {
#pragma unroll
  for (int element = 0; element < 4; ++element) {
    const float peer = tl::shfl_xor<8>(result[element]);
    const int row = element * 4 + (lane >> 4);
    if (!(lane & 8) && row < valid) {
      const int token = expert * capacity + row;
      const int col = column + (lane & 7);
      const float gate = min(float(bfloat16_t(result[element])), 10.0f);
      const float up = max(-10.0f, min(float(bfloat16_t(peer)), 10.0f));
      const auto value = bfloat16_t(((gate / (1.0f + expf(-gate))) * up) * route[token]);
      tl::hcu_buffer_store<unsigned short, 1, false>(
          tl::bit_cast<tl::thread_buffer<unsigned short, 1>>(value),
          reinterpret_cast<unsigned short*>(output),
          token * intermediate + col, true, experts * capacity * intermediate);
    }
  }
}

__device__ __forceinline__ void run(
    const bfloat16_t* x, const bfloat16_t* w, const float* route, bfloat16_t* output,
    void* shared, int valid) {
  const int expert = (static_cast<int>(blockIdx.y) * 3) & 7;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int lane = tid & 63;
  const int column = static_cast<int>(blockIdx.x) * 16 + wave * 8;
  const auto input = tl::make_wave_buffer_resource(x + expert * capacity * hidden, valid * hidden * 2);
  const auto weights = tl::make_wave_buffer_resource(
      w + (expert * 2 * intermediate + column) * hidden, (intermediate + 8) * hidden * 2);
  // Each wave owns a private activation slot and weight slot.
  auto* a = reinterpret_cast<bfloat16_t*>(shared) + wave * 2 * tile_elements;
  auto* b = a + tile_elements;
  float32x4 result{};
  uint4 reused[phases];

  issue_a(a, input, 0, lane);
  load_w<tile_k, 2>(b, weights, 0, lane);
  for (int start = tile_k; start < hidden; start += tile_k) {
    // Keep the current activation read ahead of its slot reuse.
    publish<1>();
    snapshot_a(reused, a, lane);
    retire();
    issue_a(a, input, start, lane);
    publish<1>();
    project(result, reused, b, lane);
    retire();
    load_w<tile_k, 2>(b, weights, start, lane);
  }
  publish<1>();
  snapshot_a(reused, a, lane);
  publish<0>();
  project(result, reused, b, lane);
  store(output, route, result, expert, column, valid, lane);
}

}  // namespace v41_e8_short_gate

__device__ __forceinline__ void v41_e8_c32_gate(int* __restrict__ Counts, float* __restrict__ Route, bfloat16_t* __restrict__ W, bfloat16_t* __restrict__ X, bfloat16_t* __restrict__ Y, void* buf_dyn_shmem) {
  const int32x4_t X_cp_async_resource = tl::make_wave_buffer_resource(reinterpret_cast<const void *>(X), 0xfffffffcu);
  const int32x4_t W_cp_async_resource = tl::make_wave_buffer_resource(reinterpret_cast<const void *>(W), 0xfffffffcu);
  void* a = ((void*)((char*)buf_dyn_shmem + 0));
  void* a_1 = ((void*)((char*)buf_dyn_shmem + 0));
  void* w = ((void*)((char*)buf_dyn_shmem + 16384));
  void* w_1 = ((void*)((char*)buf_dyn_shmem + 32768));
  void* w_up = ((void*)((char*)buf_dyn_shmem + 32768));
  void* w_up_1 = ((void*)((char*)buf_dyn_shmem + 49152));
  float projection[4];
  float up[4];
  bfloat16_t a_reused[128];
  float projection_1[4];
  float up_1[4];
  bfloat16_t a_reused_1[128];
  int valid = Counts[((((int)blockIdx.y) * 3) & 7)];
  if (16 < valid) {
    float broadcast_var = 0x0p+0f/*0.000000e+00*/;
    *(float4*)(projection + 0) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
    float broadcast_var_1 = 0x0p+0f/*0.000000e+00*/;
    *(float4*)(up + 0) = make_float4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      tl::cp_async_gs<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)a_1)[((i * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(X[((((((((int)blockIdx.y) * 3) & 7) * 163840) + (i * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((int)threadIdx.x) & 63) * 8))])), X_cp_async_resource, (((((((((int)blockIdx.y) * 3) & 7) * 163840) + (i * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((int)threadIdx.x) & 63) * 8))) * sizeof(unsigned short));
    }
    tl::cp_async_commit();
    #pragma unroll
    for (int i_1 = 0; i_1 < 8; ++i_1) {
      tl::cp_async_gs<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)w_1)[((i_1 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_1 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(W[(((((((((int)blockIdx.y) * 3) & 7) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_1 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((int)threadIdx.x) & 63) * 8))])), W_cp_async_resource, ((((((((((int)blockIdx.y) * 3) & 7) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_1 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((int)threadIdx.x) & 63) * 8))) * sizeof(unsigned short));
    }
    tl::cp_async_commit();
    #pragma unroll
    for (int i_2 = 0; i_2 < 8; ++i_2) {
      tl::cp_async_gs<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)w_up_1)[((i_2 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_2 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(W[((((((((((int)blockIdx.y) * 3) & 7) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_2 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((int)threadIdx.x) & 63) * 8)) + 11796480)])), W_cp_async_resource, (((((((((((int)blockIdx.y) * 3) & 7) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_2 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((int)threadIdx.x) & 63) * 8)) + 11796480)) * sizeof(unsigned short));
    }
    tl::cp_async_commit();
    for (int block_k = 0; block_k < 9; ++block_k) {
      tl::cp_async_wait<2>();
      __syncthreads();
      #pragma unroll
      for (int i_3 = 0; i_3 < 16; ++i_3) {
        *(uint4*)(a_reused + (i_3 * 8)) = *(uint4*)(((bfloat16_t*)a_1) + ((((((int)threadIdx.x) >> 6) * 8192) + ((((int)threadIdx.x) & 15) * 512)) + (((((i_3 * 4) + ((((int)threadIdx.x) & 3) * 2)) + ((((int)threadIdx.x) & 63) >> 4)) & 63) * 8)));
      }
      tl::cp_async_wait<1>();
      __syncthreads();
      #pragma unroll
      for (int i_4 = 0; i_4 < 16; ++i_4) {
        tl::cp_async_gs<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)a_1)[((i_4 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_4 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(X[((((((((((int)blockIdx.y) * 3) & 7) * 163840) + (i_4 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + (block_k * 512)) + ((((int)threadIdx.x) & 63) * 8)) + 512)])), X_cp_async_resource, (((((((((((int)blockIdx.y) * 3) & 7) * 163840) + (i_4 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + (block_k * 512)) + ((((int)threadIdx.x) & 63) * 8)) + 512)) * sizeof(unsigned short));
      }
      tl::cp_async_commit();
      {
        bfloat16_t B_local[8];
        for (int ki = 0; ki < 16; ++ki) {
          *(uint4*)(B_local + 0) = *(uint4*)(((bfloat16_t*)w_1) + (((((int)threadIdx.x) & 15) * 512) + (((((ki * 4) + ((((int)threadIdx.x) & 3) * 2)) + ((((int)threadIdx.x) & 63) >> 4)) & 63) * 8)));
          for (int kp = 0; kp < 2; ++kp) {
            *(((float32x4*)projection) + 0) = __builtin_hcu_mmac_f32_16x16x16_bf16(*(((bfloat16x4_vec*)B_local) + kp), *(((bfloat16x4_vec*)a_reused) + ((ki * 2) + kp)), *((float32x4*)projection + 0));
          }
        }
      }
      tl::cp_async_wait<1>();
      __syncthreads();
      #pragma unroll
      for (int i_5 = 0; i_5 < 8; ++i_5) {
        tl::cp_async_gs<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)w_1)[((i_5 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_5 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(W[(((((((((((int)blockIdx.y) * 3) & 7) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_5 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + (block_k * 512)) + ((((int)threadIdx.x) & 63) * 8)) + 512)])), W_cp_async_resource, ((((((((((((int)blockIdx.y) * 3) & 7) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_5 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + (block_k * 512)) + ((((int)threadIdx.x) & 63) * 8)) + 512)) * sizeof(unsigned short));
      }
      tl::cp_async_commit();
      {
        bfloat16_t B_local_1[8];
        for (int ki_1 = 0; ki_1 < 16; ++ki_1) {
          *(uint4*)(B_local_1 + 0) = *(uint4*)(((bfloat16_t*)w_up_1) + (((((int)threadIdx.x) & 15) * 512) + (((((ki_1 * 4) + ((((int)threadIdx.x) & 3) * 2)) + ((((int)threadIdx.x) & 63) >> 4)) & 63) * 8)));
          for (int kp_1 = 0; kp_1 < 2; ++kp_1) {
            *(((float32x4*)up) + 0) = __builtin_hcu_mmac_f32_16x16x16_bf16(*(((bfloat16x4_vec*)B_local_1) + kp_1), *(((bfloat16x4_vec*)a_reused) + ((ki_1 * 2) + kp_1)), *((float32x4*)up + 0));
          }
        }
      }
      __syncthreads();
      #pragma unroll
      for (int i_6 = 0; i_6 < 8; ++i_6) {
        tl::cp_async_gs<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)w_up_1)[((i_6 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_6 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(W[(((((((((((int)blockIdx.y) * 3) & 7) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_6 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + (block_k * 512)) + ((((int)threadIdx.x) & 63) * 8)) + 11796992)])), W_cp_async_resource, ((((((((((((int)blockIdx.y) * 3) & 7) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_6 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + (block_k * 512)) + ((((int)threadIdx.x) & 63) * 8)) + 11796992)) * sizeof(unsigned short));
      }
      tl::cp_async_commit();
    }
    tl::cp_async_wait<2>();
    __syncthreads();
    #pragma unroll
    for (int i_7 = 0; i_7 < 16; ++i_7) {
      *(uint4*)(a_reused + (i_7 * 8)) = *(uint4*)(((bfloat16_t*)a_1) + ((((((int)threadIdx.x) >> 6) * 8192) + ((((int)threadIdx.x) & 15) * 512)) + (((((i_7 * 4) + ((((int)threadIdx.x) & 3) * 2)) + ((((int)threadIdx.x) & 63) >> 4)) & 63) * 8)));
    }
    tl::cp_async_wait<1>();
    __syncthreads();
    {
      bfloat16_t B_local_2[8];
      for (int ki_2 = 0; ki_2 < 16; ++ki_2) {
        *(uint4*)(B_local_2 + 0) = *(uint4*)(((bfloat16_t*)w_1) + (((((int)threadIdx.x) & 15) * 512) + (((((ki_2 * 4) + ((((int)threadIdx.x) & 3) * 2)) + ((((int)threadIdx.x) & 63) >> 4)) & 63) * 8)));
        for (int kp_2 = 0; kp_2 < 2; ++kp_2) {
          *(((float32x4*)projection) + 0) = __builtin_hcu_mmac_f32_16x16x16_bf16(*(((bfloat16x4_vec*)B_local_2) + kp_2), *(((bfloat16x4_vec*)a_reused) + ((ki_2 * 2) + kp_2)), *((float32x4*)projection + 0));
        }
      }
    }
    tl::cp_async_wait<0>();
    __syncthreads();
    {
      bfloat16_t B_local_3[8];
      for (int ki_3 = 0; ki_3 < 16; ++ki_3) {
        *(uint4*)(B_local_3 + 0) = *(uint4*)(((bfloat16_t*)w_up_1) + (((((int)threadIdx.x) & 15) * 512) + (((((ki_3 * 4) + ((((int)threadIdx.x) & 3) * 2)) + ((((int)threadIdx.x) & 63) >> 4)) & 63) * 8)));
        for (int kp_3 = 0; kp_3 < 2; ++kp_3) {
          *(((float32x4*)up) + 0) = __builtin_hcu_mmac_f32_16x16x16_bf16(*(((bfloat16x4_vec*)B_local_3) + kp_3), *(((bfloat16x4_vec*)a_reused) + ((ki_3 * 2) + kp_3)), *((float32x4*)up + 0));
        }
      }
    }
    #pragma unroll
    for (int i_8 = 0; i_8 < 4; ++i_8) {
      if (((((((int)threadIdx.x) >> 6) * 16) + (i_8 * 4)) + ((((int)threadIdx.x) & 63) >> 4)) < valid) {
        tl::hcu_buffer_store<unsigned short, 1, false>(tl::bit_cast<tl::thread_buffer<unsigned short, 1>>(((bfloat16_t)(((min(((float)((bfloat16_t)projection[i_8])), 0x1.4p+3f/*1.000000e+01*/) / (0x1p+0f/*1.000000e+00*/ + expf((min(((float)((bfloat16_t)projection[i_8])), 0x1.4p+3f/*1.000000e+01*/) * -0x1p+0f/*-1.000000e+00*/)))) * max(-0x1.4p+3f/*-1.000000e+01*/, min(((float)((bfloat16_t)up[i_8])), 0x1.4p+3f/*1.000000e+01*/))) * Route[((((((((int)blockIdx.y) * 3) & 7) * 32) + ((((int)threadIdx.x) >> 6) * 16)) + (i_8 * 4)) + ((((int)threadIdx.x) & 63) >> 4))]))), reinterpret_cast<unsigned short*>(Y), ((((((((((int)blockIdx.y) * 3) & 7) * 73728) + ((((int)threadIdx.x) >> 6) * 36864)) + (i_8 * 9216)) + (((((int)threadIdx.x) & 63) >> 4) * 2304)) + (((int)blockIdx.x) * 16)) + (((int)threadIdx.x) & 15)), true, 589824);
      }
    }
  } else {
    if (0 < valid) {
      v41_e8_short_gate::run(X, W, Route, Y, buf_dyn_shmem, valid);
    }
  }
}
