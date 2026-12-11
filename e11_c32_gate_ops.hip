// Generated from the measured TileLang-Hygon gfx936 E11/C32 specialization.
// The TileLang launcher owns the aligned dynamic LDS arena.
// Original generated device-source SHA-256: ad7ce3dd7a2748997a2847396ce934dfa5e8bfa9e84da0f8d00d76ac84f5f1ab
// Only the steady gate projection groups its LDS waits explicitly.
#include <hip/hip_runtime.h>
#include <tl_templates/hcu/atomic.h>
#include <tl_templates/hcu/gemm.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/reduce.h>
#include <tl_templates/hcu/scan.h>
#include <tl_templates/hcu/threadblock_swizzle.h>
#include <tl_templates/hcu/debug.h>
#include <tl_templates/hcu/barrier.h>


namespace v41_e11_gate_manual_lgkm {

constexpr int phases = 16;
using LdsVector = uint32_t __attribute__((ext_vector_type(4)));

template <int Remaining>
__device__ __forceinline__ void wait_lds() {
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_waitcnt lgkmcnt(%0)" :: "n"(Remaining) : "memory");
  __builtin_amdgcn_sched_barrier(0);
}

template <int Remaining>
__device__ __forceinline__ void wait_group(LdsVector (&tile)[4]) {
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_waitcnt lgkmcnt(%[remaining])"
               : "+v"(tile[0]), "+v"(tile[1]), "+v"(tile[2]), "+v"(tile[3])
               : [remaining]"n"(Remaining) : "memory");
  __builtin_amdgcn_sched_barrier(0);
}

template <int Phase>
__device__ __forceinline__ void load(LdsVector& result, uint32_t row, uint32_t skew) {
  // The first 14 vectors cannot wrap in the K512 swizzle. Encode their
  // phase increments in ds_read_b128 and handle the two wrap cases below.
  if constexpr (Phase < 14) {
    const uint32_t address = row + skew * 16u;
    asm volatile("ds_read_b128 %0, %1 offset:%2" : "=&v"(result) : "v"(address), "n"(Phase * 64) : "memory");
  } else {
    const uint32_t address = row + ((Phase * 4u + skew) & 63u) * 16u;
    asm volatile("ds_read_b128 %0, %1" : "=&v"(result) : "v"(address) : "memory");
  }
}

template <int Begin, int Width, int Item = 0>
__device__ __forceinline__ void load_group(LdsVector (&tile)[Width], uint32_t row, uint32_t skew) {
  load<Begin + Item>(tile[Item], row, skew);
  if constexpr (Item + 1 < Width) load_group<Begin, Width, Item + 1>(tile, row, skew);
}

template <int Begin, int Width>
__device__ __forceinline__ void compute(
    float32x4& current, const bfloat16x4_vec* activation, const LdsVector (&tile)[Width]) {
#pragma unroll
  for (int item = 0; item < Width; ++item) {
    const auto* w = reinterpret_cast<const bfloat16x4_vec*>(&tile[item]);
    const auto* a = activation + 2 * (Begin + item);
    current = __builtin_hcu_mmac_f32_16x16x16_bf16(w[0], a[0], current);
    current = __builtin_hcu_mmac_f32_16x16x16_bf16(w[1], a[1], current);
  }
}

template <int Group, int Width>
__device__ __forceinline__ void issue_all(LdsVector (&panels)[phases / Width][Width], uint32_t row, uint32_t skew) {
  load_group<Group * Width>(panels[Group], row, skew);
  if constexpr (Group + 1 < phases / Width) issue_all<Group + 1>(panels, row, skew);
}

template <int Group, int Width>
__device__ __forceinline__ void consume_all(
    float32x4& result, const bfloat16x4_vec* activation, LdsVector (&panels)[phases / Width][Width]) {
  wait_group<phases - (Group + 1) * Width>(panels[Group]);
  compute<Group * Width>(result, activation, panels[Group]);
  __builtin_amdgcn_sched_barrier(0);
  if constexpr (Group + 1 < phases / Width) consume_all<Group + 1>(result, activation, panels);
}

__device__ __forceinline__ void run(float* projection, const bfloat16_t* activation, void* weights) {
  constexpr int width = 4;
  const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 63u;
  const uint32_t row = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(weights)) + (lane & 15u) * 1024u;
  const uint32_t skew = (lane & 3u) * 2u + (lane >> 4u);
  auto& result = *reinterpret_cast<float32x4*>(projection);
  const auto* x = reinterpret_cast<const bfloat16x4_vec*>(activation);
  // A is already in the generated snapshot. Drain its LDS reads before
  // issuing W so the following partial waits count only these W requests.
  wait_lds<0>();
  LdsVector panels[phases / width][width];
  issue_all<0>(panels, row, skew);
  consume_all<0>(result, x, panels);
}

}  // namespace v41_e11_gate_manual_lgkm

__device__ __forceinline__ void v41_e11_c32_gate(int* __restrict__ Counts, float* __restrict__ Route, bfloat16_t* __restrict__ W, bfloat16_t* __restrict__ X, bfloat16_t* __restrict__ Y, void* buf_dyn_shmem) {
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
  int valid = Counts[((((int)blockIdx.y) * 3) % 11)];
  if (16 < valid) {
    float broadcast_var = 0x0p+0f/*0.000000e+00*/;
    *(float4*)(projection + 0) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
    float broadcast_var_1 = 0x0p+0f/*0.000000e+00*/;
    *(float4*)(up + 0) = make_float4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      tl::cp_async_gs_conditional<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)a_1)[((i * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(X[(((((((((int)blockIdx.y) * 3) % 11) * 163840) + (i * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10) * 512)) + ((((int)threadIdx.x) & 63) * 8))])), X_cp_async_resource, ((((((((((int)blockIdx.y) * 3) % 11) * 163840) + (i * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10) * 512)) + ((((int)threadIdx.x) & 63) * 8))) * sizeof(unsigned short), (i * 2 + (((int)threadIdx.x) >> 6) < valid));
    }
    tl::cp_async_commit();
    #pragma unroll
    for (int i_1 = 0; i_1 < 8; ++i_1) {
      tl::cp_async_gs<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)w_1)[((i_1 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_1 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(W[((((((((((int)blockIdx.y) * 3) % 11) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_1 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10) * 512)) + ((((int)threadIdx.x) & 63) * 8))])), W_cp_async_resource, (((((((((((int)blockIdx.y) * 3) % 11) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_1 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10) * 512)) + ((((int)threadIdx.x) & 63) * 8))) * sizeof(unsigned short));
    }
    tl::cp_async_commit();
    #pragma unroll
    for (int i_2 = 0; i_2 < 8; ++i_2) {
      tl::cp_async_gs<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)w_up_1)[((i_2 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_2 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(W[(((((((((((int)blockIdx.y) * 3) % 11) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_2 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10) * 512)) + ((((int)threadIdx.x) & 63) * 8)) + 11796480)])), W_cp_async_resource, ((((((((((((int)blockIdx.y) * 3) % 11) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_2 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10) * 512)) + ((((int)threadIdx.x) & 63) * 8)) + 11796480)) * sizeof(unsigned short));
    }
    tl::cp_async_commit();
    for (int step = 0; step < 9; ++step) {
      tl::cp_async_wait<2>();
      __syncthreads();
      #pragma unroll
      for (int i_3 = 0; i_3 < 16; ++i_3) {
        *(uint4*)(a_reused + (i_3 * 8)) = *(uint4*)(((bfloat16_t*)a_1) + ((((((int)threadIdx.x) >> 6) * 8192) + ((((int)threadIdx.x) & 15) * 512)) + (((((i_3 * 4) + ((((int)threadIdx.x) & 3) * 2)) + ((((int)threadIdx.x) & 63) >> 4)) & 63) * 8)));
      }
      __syncthreads();
      #pragma unroll
      for (int i_4 = 0; i_4 < 16; ++i_4) {
        int64_t condval;
        if (((int64_t)9 <= (((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)))) {
          condval = ((((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) - (int64_t)9);
        } else {
          condval = ((((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) + (int64_t)1);
        }
        int64_t condval_1;
        if (((int64_t)9 <= (((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)))) {
          condval_1 = ((((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) - (int64_t)9);
        } else {
          condval_1 = ((((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) + (int64_t)1);
        }
                int condval_2;
        if ((9 <= (step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
          condval_2 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
        } else {
          condval_2 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
        }
        int condval_3;
        if ((9 <= (step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
          condval_3 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
        } else {
          condval_3 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
        }
        int condval_4;
        if ((9 <= (step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
          condval_4 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
        } else {
          condval_4 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
        }
        int condval_5;
        if ((9 <= (step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
          condval_5 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
        } else {
          condval_5 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
        }
tl::cp_async_gs_conditional<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)a_1)[((i_4 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_4 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(X[(((((((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11) * (int64_t)163840) + (((int64_t)i_4) * (int64_t)10240)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)5120)) + (condval * (int64_t)512)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)63) * (int64_t)8))])), X_cp_async_resource, ((((((((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11) * (int64_t)163840) + (((int64_t)i_4) * (int64_t)10240)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)5120)) + (condval_1 * (int64_t)512)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)63) * (int64_t)8))) * sizeof(unsigned short), (((((condval_2 < 10) && (0 <= condval_3)) && (condval_4 < 10)) && (0 <= condval_5))) && (i_4 * 2 + (((int)threadIdx.x) >> 6) < valid));
      }
      tl::cp_async_commit();
      tl::cp_async_wait<2>();
      __syncthreads();
      v41_e11_gate_manual_lgkm::run(projection, a_reused, w_1);
      __syncthreads();
      #pragma unroll
      for (int i_5 = 0; i_5 < 8; ++i_5) {
        int64_t condval_6;
        if (((int64_t)9 <= (((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)))) {
          condval_6 = ((((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) - (int64_t)9);
        } else {
          condval_6 = ((((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) + (int64_t)1);
        }
        int64_t condval_7;
        if (((int64_t)9 <= (((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)))) {
          condval_7 = ((((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) - (int64_t)9);
        } else {
          condval_7 = ((((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) + (int64_t)1);
        }
                int condval_8;
        if ((9 <= (step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
          condval_8 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
        } else {
          condval_8 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
        }
        int condval_9;
        if ((9 <= (step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
          condval_9 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
        } else {
          condval_9 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
        }
        int condval_10;
        if ((9 <= (step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
          condval_10 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
        } else {
          condval_10 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
        }
        int condval_11;
        if ((9 <= (step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
          condval_11 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
        } else {
          condval_11 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
        }
tl::cp_async_gs_conditional<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)w_1)[((i_5 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_5 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(W[((((((((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11) * (int64_t)23592960) + (((int64_t)((int)blockIdx.x)) * (int64_t)81920)) + (((int64_t)i_5) * (int64_t)10240)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)5120)) + (condval_6 * (int64_t)512)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)63) * (int64_t)8))])), W_cp_async_resource, (((((((((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11) * (int64_t)23592960) + (((int64_t)((int)blockIdx.x)) * (int64_t)81920)) + (((int64_t)i_5) * (int64_t)10240)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)5120)) + (condval_7 * (int64_t)512)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)63) * (int64_t)8))) * sizeof(unsigned short), ((((condval_8 < 10) && (0 <= condval_9)) && (condval_10 < 10)) && (0 <= condval_11)));
      }
      tl::cp_async_commit();
      tl::cp_async_wait<2>();
      __syncthreads();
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
        int64_t condval_12;
        if (((int64_t)9 <= (((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)))) {
          condval_12 = ((((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) - (int64_t)9);
        } else {
          condval_12 = ((((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) + (int64_t)1);
        }
        int64_t condval_13;
        if (((int64_t)9 <= (((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)))) {
          condval_13 = ((((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) - (int64_t)9);
        } else {
          condval_13 = ((((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) + (int64_t)1);
        }
                int condval_14;
        if ((9 <= (step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
          condval_14 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
        } else {
          condval_14 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
        }
        int condval_15;
        if ((9 <= (step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
          condval_15 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
        } else {
          condval_15 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
        }
        int condval_16;
        if ((9 <= (step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
          condval_16 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
        } else {
          condval_16 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
        }
        int condval_17;
        if ((9 <= (step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
          condval_17 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
        } else {
          condval_17 = ((step + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
        }
tl::cp_async_gs_conditional<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)w_up_1)[((i_6 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_6 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(W[(((((((((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11) * (int64_t)23592960) + (((int64_t)((int)blockIdx.x)) * (int64_t)81920)) + (((int64_t)i_6) * (int64_t)10240)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)5120)) + (condval_12 * (int64_t)512)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)63) * (int64_t)8)) + (int64_t)11796480)])), W_cp_async_resource, ((((((((((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11) * (int64_t)23592960) + (((int64_t)((int)blockIdx.x)) * (int64_t)81920)) + (((int64_t)i_6) * (int64_t)10240)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)5120)) + (condval_13 * (int64_t)512)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)63) * (int64_t)8)) + (int64_t)11796480)) * sizeof(unsigned short), ((((condval_14 < 10) && (0 <= condval_15)) && (condval_16 < 10)) && (0 <= condval_17)));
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
        tl::hcu_buffer_store<unsigned short, 1, false>(tl::bit_cast<tl::thread_buffer<unsigned short, 1>>(((bfloat16_t)(((min(((float)((bfloat16_t)projection[i_8])), 0x1.4p+3f/*1.000000e+01*/) / (0x1p+0f/*1.000000e+00*/ + expf((min(((float)((bfloat16_t)projection[i_8])), 0x1.4p+3f/*1.000000e+01*/) * -0x1p+0f/*-1.000000e+00*/)))) * max(-0x1.4p+3f/*-1.000000e+01*/, min(((float)((bfloat16_t)up[i_8])), 0x1.4p+3f/*1.000000e+01*/))) * Route[((((((((int)blockIdx.y) * 3) % 11) * 32) + ((((int)threadIdx.x) >> 6) * 16)) + (i_8 * 4)) + ((((int)threadIdx.x) & 63) >> 4))]))), reinterpret_cast<unsigned short*>(Y), ((((((((((int)blockIdx.y) * 3) % 11) * 73728) + ((((int)threadIdx.x) >> 6) * 36864)) + (i_8 * 9216)) + (((((int)threadIdx.x) & 63) >> 4) * 2304)) + (((int)blockIdx.x) * 16)) + (((int)threadIdx.x) & 15)), true, 811008);
      }
    }
  } else {
    if (0 < valid) {
      float broadcast_var_2 = 0x0p+0f/*0.000000e+00*/;
      *(float4*)(projection_1 + 0) = make_float4(broadcast_var_2, broadcast_var_2, broadcast_var_2, broadcast_var_2);
      float broadcast_var_3 = 0x0p+0f/*0.000000e+00*/;
      *(float4*)(up_1 + 0) = make_float4(broadcast_var_3, broadcast_var_3, broadcast_var_3, broadcast_var_3);
      #pragma unroll
      for (int i_9 = 0; i_9 < 8; ++i_9) {
        tl::cp_async_gs_conditional<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)a)[((i_9 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_9 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(X[(((((((((int)blockIdx.y) * 3) % 11) * 163840) + (i_9 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10) * 512)) + ((((int)threadIdx.x) & 63) * 8))])), X_cp_async_resource, ((((((((((int)blockIdx.y) * 3) % 11) * 163840) + (i_9 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10) * 512)) + ((((int)threadIdx.x) & 63) * 8))) * sizeof(unsigned short), (i_9 * 2 + (((int)threadIdx.x) >> 6) < valid));
      }
      tl::cp_async_commit();
      #pragma unroll
      for (int i_10 = 0; i_10 < 8; ++i_10) {
        tl::cp_async_gs<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)w)[((i_10 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_10 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(W[((((((((((int)blockIdx.y) * 3) % 11) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_10 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10) * 512)) + ((((int)threadIdx.x) & 63) * 8))])), W_cp_async_resource, (((((((((((int)blockIdx.y) * 3) % 11) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_10 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10) * 512)) + ((((int)threadIdx.x) & 63) * 8))) * sizeof(unsigned short));
      }
      tl::cp_async_commit();
      #pragma unroll
      for (int i_11 = 0; i_11 < 8; ++i_11) {
        tl::cp_async_gs<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)w_up)[((i_11 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_11 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(W[(((((((((((int)blockIdx.y) * 3) % 11) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_11 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10) * 512)) + ((((int)threadIdx.x) & 63) * 8)) + 11796480)])), W_cp_async_resource, ((((((((((((int)blockIdx.y) * 3) % 11) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_11 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10) * 512)) + ((((int)threadIdx.x) & 63) * 8)) + 11796480)) * sizeof(unsigned short));
      }
      tl::cp_async_commit();
      for (int step_1 = 0; step_1 < 9; ++step_1) {
        tl::cp_async_wait<2>();
        __syncthreads();
        #pragma unroll
        for (int i_12 = 0; i_12 < 16; ++i_12) {
          *(uint4*)(a_reused_1 + (i_12 * 8)) = *(uint4*)(((bfloat16_t*)a) + (((((int)threadIdx.x) & 15) * 512) + (((((i_12 * 4) + ((((int)threadIdx.x) & 3) * 2)) + ((((int)threadIdx.x) & 63) >> 4)) & 63) * 8)));
        }
        __syncthreads();
        #pragma unroll
        for (int i_13 = 0; i_13 < 8; ++i_13) {
          int64_t condval_18;
          if (((int64_t)9 <= (((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)))) {
            condval_18 = ((((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) - (int64_t)9);
          } else {
            condval_18 = ((((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) + (int64_t)1);
          }
          int64_t condval_19;
          if (((int64_t)9 <= (((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)))) {
            condval_19 = ((((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) - (int64_t)9);
          } else {
            condval_19 = ((((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) + (int64_t)1);
          }
                    int condval_20;
          if ((9 <= (step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
            condval_20 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
          } else {
            condval_20 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
          }
          int condval_21;
          if ((9 <= (step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
            condval_21 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
          } else {
            condval_21 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
          }
          int condval_22;
          if ((9 <= (step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
            condval_22 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
          } else {
            condval_22 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
          }
          int condval_23;
          if ((9 <= (step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
            condval_23 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
          } else {
            condval_23 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
          }
tl::cp_async_gs_conditional<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)a)[((i_13 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_13 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(X[(((((((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11) * (int64_t)163840) + (((int64_t)i_13) * (int64_t)10240)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)5120)) + (condval_18 * (int64_t)512)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)63) * (int64_t)8))])), X_cp_async_resource, ((((((((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11) * (int64_t)163840) + (((int64_t)i_13) * (int64_t)10240)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)5120)) + (condval_19 * (int64_t)512)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)63) * (int64_t)8))) * sizeof(unsigned short), (((((condval_20 < 10) && (0 <= condval_21)) && (condval_22 < 10)) && (0 <= condval_23))) && (i_13 * 2 + (((int)threadIdx.x) >> 6) < valid));
        }
        tl::cp_async_commit();
        tl::cp_async_wait<2>();
        __syncthreads();
        v41_e11_gate_manual_lgkm::run(projection_1, a_reused_1, w);
        __syncthreads();
        #pragma unroll
        for (int i_14 = 0; i_14 < 8; ++i_14) {
          int64_t condval_24;
          if (((int64_t)9 <= (((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)))) {
            condval_24 = ((((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) - (int64_t)9);
          } else {
            condval_24 = ((((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) + (int64_t)1);
          }
          int64_t condval_25;
          if (((int64_t)9 <= (((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)))) {
            condval_25 = ((((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) - (int64_t)9);
          } else {
            condval_25 = ((((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) + (int64_t)1);
          }
                    int condval_26;
          if ((9 <= (step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
            condval_26 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
          } else {
            condval_26 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
          }
          int condval_27;
          if ((9 <= (step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
            condval_27 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
          } else {
            condval_27 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
          }
          int condval_28;
          if ((9 <= (step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
            condval_28 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
          } else {
            condval_28 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
          }
          int condval_29;
          if ((9 <= (step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
            condval_29 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
          } else {
            condval_29 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
          }
tl::cp_async_gs_conditional<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)w)[((i_14 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_14 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(W[((((((((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11) * (int64_t)23592960) + (((int64_t)((int)blockIdx.x)) * (int64_t)81920)) + (((int64_t)i_14) * (int64_t)10240)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)5120)) + (condval_24 * (int64_t)512)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)63) * (int64_t)8))])), W_cp_async_resource, (((((((((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11) * (int64_t)23592960) + (((int64_t)((int)blockIdx.x)) * (int64_t)81920)) + (((int64_t)i_14) * (int64_t)10240)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)5120)) + (condval_25 * (int64_t)512)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)63) * (int64_t)8))) * sizeof(unsigned short), ((((condval_26 < 10) && (0 <= condval_27)) && (condval_28 < 10)) && (0 <= condval_29)));
        }
        tl::cp_async_commit();
        tl::cp_async_wait<2>();
        __syncthreads();
        {
          bfloat16_t B_local_5[8];
          for (int ki_5 = 0; ki_5 < 16; ++ki_5) {
            *(uint4*)(B_local_5 + 0) = *(uint4*)(((bfloat16_t*)w_up) + (((((int)threadIdx.x) & 15) * 512) + (((((ki_5 * 4) + ((((int)threadIdx.x) & 3) * 2)) + ((((int)threadIdx.x) & 63) >> 4)) & 63) * 8)));
            for (int kp_5 = 0; kp_5 < 2; ++kp_5) {
              *(((float32x4*)up_1) + 0) = __builtin_hcu_mmac_f32_16x16x16_bf16(*(((bfloat16x4_vec*)B_local_5) + kp_5), *(((bfloat16x4_vec*)a_reused_1) + ((ki_5 * 2) + kp_5)), *((float32x4*)up_1 + 0));
            }
          }
        }
        __syncthreads();
        #pragma unroll
        for (int i_15 = 0; i_15 < 8; ++i_15) {
          int64_t condval_30;
          if (((int64_t)9 <= (((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)))) {
            condval_30 = ((((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) - (int64_t)9);
          } else {
            condval_30 = ((((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) + (int64_t)1);
          }
          int64_t condval_31;
          if (((int64_t)9 <= (((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)))) {
            condval_31 = ((((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) - (int64_t)9);
          } else {
            condval_31 = ((((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11)) % (int64_t)10)) + (int64_t)1);
          }
                    int condval_32;
          if ((9 <= (step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
            condval_32 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
          } else {
            condval_32 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
          }
          int condval_33;
          if ((9 <= (step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
            condval_33 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
          } else {
            condval_33 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
          }
          int condval_34;
          if ((9 <= (step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
            condval_34 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
          } else {
            condval_34 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
          }
          int condval_35;
          if ((9 <= (step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)))) {
            condval_35 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) - 9);
          } else {
            condval_35 = ((step_1 + (((((int)blockIdx.x) * 3) + ((((int)blockIdx.y) * 3) % 11)) % 10)) + 1);
          }
tl::cp_async_gs_conditional<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)w_up)[((i_15 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_15 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(W[(((((((((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11) * (int64_t)23592960) + (((int64_t)((int)blockIdx.x)) * (int64_t)81920)) + (((int64_t)i_15) * (int64_t)10240)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)5120)) + (condval_30 * (int64_t)512)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)63) * (int64_t)8)) + (int64_t)11796480)])), W_cp_async_resource, ((((((((((((int64_t)((int)blockIdx.y)) * (int64_t)3) % (int64_t)11) * (int64_t)23592960) + (((int64_t)((int)blockIdx.x)) * (int64_t)81920)) + (((int64_t)i_15) * (int64_t)10240)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)5120)) + (condval_31 * (int64_t)512)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)63) * (int64_t)8)) + (int64_t)11796480)) * sizeof(unsigned short), ((((condval_32 < 10) && (0 <= condval_33)) && (condval_34 < 10)) && (0 <= condval_35)));
        }
        tl::cp_async_commit();
      }
      tl::cp_async_wait<2>();
      __syncthreads();
      #pragma unroll
      for (int i_16 = 0; i_16 < 16; ++i_16) {
        *(uint4*)(a_reused_1 + (i_16 * 8)) = *(uint4*)(((bfloat16_t*)a) + (((((int)threadIdx.x) & 15) * 512) + (((((i_16 * 4) + ((((int)threadIdx.x) & 3) * 2)) + ((((int)threadIdx.x) & 63) >> 4)) & 63) * 8)));
      }
      tl::cp_async_wait<1>();
      __syncthreads();
      {
        bfloat16_t B_local_6[8];
        for (int ki_6 = 0; ki_6 < 16; ++ki_6) {
          *(uint4*)(B_local_6 + 0) = *(uint4*)(((bfloat16_t*)w) + (((((int)threadIdx.x) & 15) * 512) + (((((ki_6 * 4) + ((((int)threadIdx.x) & 3) * 2)) + ((((int)threadIdx.x) & 63) >> 4)) & 63) * 8)));
          for (int kp_6 = 0; kp_6 < 2; ++kp_6) {
            *(((float32x4*)projection_1) + 0) = __builtin_hcu_mmac_f32_16x16x16_bf16(*(((bfloat16x4_vec*)B_local_6) + kp_6), *(((bfloat16x4_vec*)a_reused_1) + ((ki_6 * 2) + kp_6)), *((float32x4*)projection_1 + 0));
          }
        }
      }
      tl::cp_async_wait<0>();
      __syncthreads();
      {
        bfloat16_t B_local_7[8];
        for (int ki_7 = 0; ki_7 < 16; ++ki_7) {
          *(uint4*)(B_local_7 + 0) = *(uint4*)(((bfloat16_t*)w_up) + (((((int)threadIdx.x) & 15) * 512) + (((((ki_7 * 4) + ((((int)threadIdx.x) & 3) * 2)) + ((((int)threadIdx.x) & 63) >> 4)) & 63) * 8)));
          for (int kp_7 = 0; kp_7 < 2; ++kp_7) {
            *(((float32x4*)up_1) + 0) = __builtin_hcu_mmac_f32_16x16x16_bf16(*(((bfloat16x4_vec*)B_local_7) + kp_7), *(((bfloat16x4_vec*)a_reused_1) + ((ki_7 * 2) + kp_7)), *((float32x4*)up_1 + 0));
          }
        }
      }
      if ((((int)threadIdx.x) >> 6) == 0) {
        #pragma unroll
        for (int i_17 = 0; i_17 < 4; ++i_17) {
          if (((i_17 * 4) + ((((int)threadIdx.x) & 63) >> 4)) < valid) {
            tl::hcu_buffer_store<unsigned short, 1, false>(tl::bit_cast<tl::thread_buffer<unsigned short, 1>>(((bfloat16_t)(((min(((float)((bfloat16_t)projection_1[i_17])), 0x1.4p+3f/*1.000000e+01*/) / (0x1p+0f/*1.000000e+00*/ + expf((min(((float)((bfloat16_t)projection_1[i_17])), 0x1.4p+3f/*1.000000e+01*/) * -0x1p+0f/*-1.000000e+00*/)))) * max(-0x1.4p+3f/*-1.000000e+01*/, min(((float)((bfloat16_t)up_1[i_17])), 0x1.4p+3f/*1.000000e+01*/))) * Route[(((((((int)blockIdx.y) * 3) % 11) * 32) + (i_17 * 4)) + ((((int)threadIdx.x) & 63) >> 4))]))), reinterpret_cast<unsigned short*>(Y), (((((((((int)blockIdx.y) * 3) % 11) * 73728) + (i_17 * 9216)) + (((((int)threadIdx.x) & 63) >> 4) * 2304)) + (((int)blockIdx.x) * 16)) + (((int)threadIdx.x) & 15)), true, 811008);
          }
        }
      }
    }
  }
}
