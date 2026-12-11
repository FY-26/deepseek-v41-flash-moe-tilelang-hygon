// Generated from the measured TileLang-Hygon gfx936 E11/C32 specialization.
// The TileLang launcher owns the aligned dynamic LDS arena.
// Measured device-source SHA-256: a7f44bf56ce880704f950ee4a43ea2830b756a7a58a8e12ed149c7b58ba81a07
#include <hip/hip_runtime.h>
#include <tl_templates/hcu/atomic.h>
#include <tl_templates/hcu/gemm.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/reduce.h>
#include <tl_templates/hcu/scan.h>
#include <tl_templates/hcu/threadblock_swizzle.h>
#include <tl_templates/hcu/debug.h>
#include <tl_templates/hcu/barrier.h>


namespace v41_e11_adjacent_w {
template <int XorMask, bool Guarded>
__device__ __forceinline__ void issue(
    bfloat16_t *slot, const bfloat16_t *weights, int32x4_t resource,
    int iteration, int k_block, bool valid = true) {
  const int tid = static_cast<int>(threadIdx.x);
  const int row = 4 * iteration + (tid >> 5);
  const int vector = (tid & 31) ^ (row & XorMask);
  const int output_col = 64 * static_cast<int>(blockIdx.x) + row;
  const int offset = static_cast<int>(blockIdx.y) * 11796480 + output_col * 2304
                     + k_block * 256 + vector * 8;
  void *destination = slot + row * 256 + (tid & 31) * 8;
  if constexpr (Guarded) {
    tl::cp_async_gs_conditional<16>(destination, weights + offset, resource,
                                   offset * sizeof(bfloat16_t), valid);
  } else {
    tl::cp_async_gs<16>(destination, weights + offset, resource, offset * sizeof(bfloat16_t));
  }
}

template <int XorMask, bool WideM>
__device__ __forceinline__ uint4 consume(const bfloat16_t *slot, int column_fragment, int k_phase) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int row = 16 * column_fragment + (lane & 15) + (WideM ? 0 : 32 * (tid >> 6));
  const int vector = (4 * k_phase + (lane >> 4)) ^ (row & XorMask);
  return *reinterpret_cast<const uint4 *>(slot + row * 256 + vector * 8);
}
}

__device__ __forceinline__ void v41_e11_c32_down(int* __restrict__ Counts, bfloat16_t* __restrict__ W, bfloat16_t* __restrict__ X, bfloat16_t* __restrict__ Y, void* buf_dyn_shmem) {
  const int32x4_t W_cp_async_resource = tl::make_wave_buffer_resource(reinterpret_cast<const void *>(W), 0xfffffffcu);
  void* w = ((void*)((char*)buf_dyn_shmem + 0));
  void* w_1 = ((void*)((char*)buf_dyn_shmem + 0));
  float projection[16];
  bfloat16_t a[64];
  float projection_1[8];
  bfloat16_t a_1[64];
  int valid = Counts[((int)blockIdx.y)];
  if (16 < valid) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float broadcast_var = 0x0p+0f/*0.000000e+00*/;
      *(float4*)(projection + (i * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
    }
    #pragma unroll
    for (int i_1 = 0; i_1 < 16; ++i_1) {
      v41_e11_adjacent_w::issue<3, false>(reinterpret_cast<bfloat16_t *>(w_1), W, W_cp_async_resource, i_1, (static_cast<int>(blockIdx.x) * 3 + static_cast<int>(blockIdx.y)) & 3);
    }
    tl::cp_async_commit();
    for (int step = 0; step < 8; ++step) {
      #pragma unroll
      for (int i_2 = 0; i_2 < 8; ++i_2) {
        bfloat16_t broadcast_var_1 = bfloat16_t(0.000000e+00f);
        int condval;
        if ((9 <= (step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)))) {
          condval = ((step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) - 9);
        } else {
          condval = (step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3));
        }
        int condval_1;
        if ((9 <= (step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)))) {
          condval_1 = ((step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) - 9);
        } else {
          condval_1 = (step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3));
        }
        bool pred = ((condval < 9) && (0 <= condval_1));
        int64_t condval_2;
        if (((int64_t)9 <= (((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3)))) {
          condval_2 = ((((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3)) - (int64_t)9);
        } else {
          condval_2 = (((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3));
        }
        *(uint4*)(a + (i_2 * 8)) = *(uint4*)&(tl::hcu_buffer_load<unsigned short, 8, true>(reinterpret_cast<const unsigned short*>(((X) + static_cast<uint64_t>(((((int64_t)((int)blockIdx.y)) * (int64_t)73728) + (condval_2 * (int64_t)256))))), (((((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)36864) + ((((int64_t)((int)threadIdx.x)) & (int64_t)15) * (int64_t)2304)) + (((int64_t)i_2) * (int64_t)32)) + (((((int64_t)((int)threadIdx.x)) & (int64_t)63) >> (int64_t)4) * (int64_t)8)), pred, 811008).get());
      }
      tl::cp_async_wait<0>();
      __syncthreads();
      {
        bfloat16_t B_local[2][32];
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
          #pragma unroll
          for (int p = 0; p < 2; ++p) {
            const int ki = pair * 2 + p;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              *(uint4*)(B_local[p] + (j * 8)) = v41_e11_adjacent_w::consume<3, true>(reinterpret_cast<const bfloat16_t *>(w_1), j, ki);
            }
          }
          __builtin_amdgcn_sched_barrier(0);
          #pragma unroll
          for (int p = 0; p < 2; ++p) {
            const int ki = pair * 2 + p;
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
              #pragma unroll
              for (int j_1 = 0; j_1 < 4; ++j_1) {
                *(((float32x4*)projection) + j_1) = __builtin_hcu_mmac_f32_16x16x16_bf16(*(((bfloat16x4_vec*)B_local[p]) + ((j_1 * 2) + kp)), *(((bfloat16x4_vec*)a) + ((ki * 2) + kp)), *((float32x4*)projection + j_1));
              }
            }
          }
        }
      }
      __syncthreads();
      #pragma unroll
      for (int i_3 = 0; i_3 < 16; ++i_3) {
        int64_t condval_3;
        if (((int64_t)8 <= (((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3)))) {
          condval_3 = ((((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3)) - (int64_t)8);
        } else {
          condval_3 = ((((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3)) + (int64_t)1);
        }
        int64_t condval_4;
        if (((int64_t)8 <= (((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3)))) {
          condval_4 = ((((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3)) - (int64_t)8);
        } else {
          condval_4 = ((((int64_t)step) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3)) + (int64_t)1);
        }
                int condval_5;
        if ((8 <= (step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)))) {
          condval_5 = ((step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) - 8);
        } else {
          condval_5 = ((step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) + 1);
        }
        int condval_6;
        if ((8 <= (step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)))) {
          condval_6 = ((step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) - 8);
        } else {
          condval_6 = ((step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) + 1);
        }
        int condval_7;
        if ((8 <= (step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)))) {
          condval_7 = ((step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) - 8);
        } else {
          condval_7 = ((step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) + 1);
        }
        int condval_8;
        if ((8 <= (step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)))) {
          condval_8 = ((step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) - 8);
        } else {
          condval_8 = ((step + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) + 1);
        }
v41_e11_adjacent_w::issue<3, true>(reinterpret_cast<bfloat16_t *>(w_1), W, W_cp_async_resource, i_3, condval_4, ((((condval_5 < 9) && (0 <= condval_6)) && (condval_7 < 9)) && (0 <= condval_8)));
      }
      tl::cp_async_commit();
    }
    #pragma unroll
    for (int i_4 = 0; i_4 < 8; ++i_4) {
      bfloat16_t broadcast_var_2 = bfloat16_t(0.000000e+00f);
      int condval_9;
      if ((1 <= (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3))) {
        condval_9 = ((((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3) - 1);
      } else {
        condval_9 = ((((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3) + 8);
      }
      int condval_10;
      if ((1 <= (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3))) {
        condval_10 = ((((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3) - 1);
      } else {
        condval_10 = ((((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3) + 8);
      }
      bool pred_1 = ((condval_9 < 9) && (0 <= condval_10));
      int64_t condval_11;
      if (((int64_t)1 <= (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3))) {
        condval_11 = ((((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3) - (int64_t)1);
      } else {
        condval_11 = ((((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3) + (int64_t)8);
      }
      *(uint4*)(a + (i_4 * 8)) = *(uint4*)&(tl::hcu_buffer_load<unsigned short, 8, true>(reinterpret_cast<const unsigned short*>(((X) + static_cast<uint64_t>(((((int64_t)((int)blockIdx.y)) * (int64_t)73728) + (condval_11 * (int64_t)256))))), (((((((int64_t)((int)threadIdx.x)) >> (int64_t)6) * (int64_t)36864) + ((((int64_t)((int)threadIdx.x)) & (int64_t)15) * (int64_t)2304)) + (((int64_t)i_4) * (int64_t)32)) + (((((int64_t)((int)threadIdx.x)) & (int64_t)63) >> (int64_t)4) * (int64_t)8)), pred_1, 811008).get());
    }
    tl::cp_async_wait<0>();
    __syncthreads();
    {
      bfloat16_t B_local_1[2][32];
      #pragma unroll
      for (int pair = 0; pair < 4; ++pair) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int ki_1 = pair * 2 + p;
          #pragma unroll
          for (int j_2 = 0; j_2 < 4; ++j_2) {
            *(uint4*)(B_local_1[p] + (j_2 * 8)) = v41_e11_adjacent_w::consume<3, true>(reinterpret_cast<const bfloat16_t *>(w_1), j_2, ki_1);
          }
        }
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int ki_1 = pair * 2 + p;
          #pragma unroll
          for (int kp_1 = 0; kp_1 < 2; ++kp_1) {
            #pragma unroll
            for (int j_3 = 0; j_3 < 4; ++j_3) {
              *(((float32x4*)projection) + j_3) = __builtin_hcu_mmac_f32_16x16x16_bf16(*(((bfloat16x4_vec*)B_local_1[p]) + ((j_3 * 2) + kp_1)), *(((bfloat16x4_vec*)a) + ((ki_1 * 2) + kp_1)), *((float32x4*)projection + j_3));
            }
          }
        }
      }
    }
    #pragma unroll
    for (int i_5 = 0; i_5 < 16; ++i_5) {
      bool pred_2 = (((((((int)threadIdx.x) >> 6) * 16) + ((i_5 & 3) * 4)) + ((((int)threadIdx.x) & 63) >> 4)) < valid);
      tl::hcu_buffer_store<unsigned short, 1, true>(tl::bit_cast<tl::thread_buffer<unsigned short, 1>>(((bfloat16_t)projection[i_5])), reinterpret_cast<unsigned short*>(Y), (((((((((int)blockIdx.y) * 163840) + ((((int)threadIdx.x) >> 6) * 81920)) + ((i_5 & 3) * 20480)) + (((((int)threadIdx.x) & 63) >> 4) * 5120)) + (((int)blockIdx.x) * 64)) + ((i_5 >> 2) * 16)) + (((int)threadIdx.x) & 15)), pred_2, 1802240);
    }
  } else {
    if (0 < valid) {
      #pragma unroll
      for (int i_6 = 0; i_6 < 2; ++i_6) {
        float broadcast_var_3 = 0x0p+0f/*0.000000e+00*/;
        *(float4*)(projection_1 + (i_6 * 4)) = make_float4(broadcast_var_3, broadcast_var_3, broadcast_var_3, broadcast_var_3);
      }
      #pragma unroll
      for (int i_7 = 0; i_7 < 16; ++i_7) {
        v41_e11_adjacent_w::issue<3, false>(reinterpret_cast<bfloat16_t *>(w), W, W_cp_async_resource, i_7, (static_cast<int>(blockIdx.x) * 3 + static_cast<int>(blockIdx.y)) & 3);
      }
      tl::cp_async_commit();
      for (int step_1 = 0; step_1 < 8; ++step_1) {
        #pragma unroll
        for (int i_8 = 0; i_8 < 8; ++i_8) {
          bfloat16_t broadcast_var_4 = bfloat16_t(0.000000e+00f);
          int condval_12;
          if ((9 <= (step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)))) {
            condval_12 = ((step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) - 9);
          } else {
            condval_12 = (step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3));
          }
          int condval_13;
          if ((9 <= (step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)))) {
            condval_13 = ((step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) - 9);
          } else {
            condval_13 = (step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3));
          }
          bool pred_3 = ((condval_12 < 9) && (0 <= condval_13));
          int64_t condval_14;
          if (((int64_t)9 <= (((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3)))) {
            condval_14 = ((((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3)) - (int64_t)9);
          } else {
            condval_14 = (((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3));
          }
          *(uint4*)(a_1 + (i_8 * 8)) = *(uint4*)&(tl::hcu_buffer_load<unsigned short, 8, true>(reinterpret_cast<const unsigned short*>(((X) + static_cast<uint64_t>(((((int64_t)((int)blockIdx.y)) * (int64_t)73728) + (condval_14 * (int64_t)256))))), ((((((int64_t)((int)threadIdx.x)) & (int64_t)15) * (int64_t)2304) + (((int64_t)i_8) * (int64_t)32)) + (((((int64_t)((int)threadIdx.x)) & (int64_t)63) >> (int64_t)4) * (int64_t)8)), pred_3, 811008).get());
        }
        tl::cp_async_wait<0>();
        __syncthreads();
        {
          bfloat16_t B_local_2[2][16];
          #pragma unroll
          for (int pair = 0; pair < 4; ++pair) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
              const int ki_2 = pair * 2 + p;
              #pragma unroll
              for (int j_4 = 0; j_4 < 2; ++j_4) {
                *(uint4*)(B_local_2[p] + (j_4 * 8)) = v41_e11_adjacent_w::consume<3, false>(reinterpret_cast<const bfloat16_t *>(w), j_4, ki_2);
              }
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
              const int ki_2 = pair * 2 + p;
              #pragma unroll
              for (int kp_2 = 0; kp_2 < 2; ++kp_2) {
                #pragma unroll
                for (int j_5 = 0; j_5 < 2; ++j_5) {
                  *(((float32x4*)projection_1) + j_5) = __builtin_hcu_mmac_f32_16x16x16_bf16(*(((bfloat16x4_vec*)B_local_2[p]) + ((j_5 * 2) + kp_2)), *(((bfloat16x4_vec*)a_1) + ((ki_2 * 2) + kp_2)), *((float32x4*)projection_1 + j_5));
                }
              }
            }
          }
        }
        __syncthreads();
        #pragma unroll
        for (int i_9 = 0; i_9 < 16; ++i_9) {
          int64_t condval_15;
          if (((int64_t)8 <= (((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3)))) {
            condval_15 = ((((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3)) - (int64_t)8);
          } else {
            condval_15 = ((((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3)) + (int64_t)1);
          }
          int64_t condval_16;
          if (((int64_t)8 <= (((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3)))) {
            condval_16 = ((((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3)) - (int64_t)8);
          } else {
            condval_16 = ((((int64_t)step_1) + (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3)) + (int64_t)1);
          }
                    int condval_17;
          if ((8 <= (step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)))) {
            condval_17 = ((step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) - 8);
          } else {
            condval_17 = ((step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) + 1);
          }
          int condval_18;
          if ((8 <= (step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)))) {
            condval_18 = ((step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) - 8);
          } else {
            condval_18 = ((step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) + 1);
          }
          int condval_19;
          if ((8 <= (step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)))) {
            condval_19 = ((step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) - 8);
          } else {
            condval_19 = ((step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) + 1);
          }
          int condval_20;
          if ((8 <= (step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)))) {
            condval_20 = ((step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) - 8);
          } else {
            condval_20 = ((step_1 + (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3)) + 1);
          }
v41_e11_adjacent_w::issue<3, true>(reinterpret_cast<bfloat16_t *>(w), W, W_cp_async_resource, i_9, condval_16, ((((condval_17 < 9) && (0 <= condval_18)) && (condval_19 < 9)) && (0 <= condval_20)));
        }
        tl::cp_async_commit();
      }
      #pragma unroll
      for (int i_10 = 0; i_10 < 8; ++i_10) {
        bfloat16_t broadcast_var_5 = bfloat16_t(0.000000e+00f);
        int condval_21;
        if ((1 <= (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3))) {
          condval_21 = ((((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3) - 1);
        } else {
          condval_21 = ((((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3) + 8);
        }
        int condval_22;
        if ((1 <= (((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3))) {
          condval_22 = ((((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3) - 1);
        } else {
          condval_22 = ((((((int)blockIdx.x) * 3) + ((int)blockIdx.y)) & 3) + 8);
        }
        bool pred_4 = ((condval_21 < 9) && (0 <= condval_22));
        int64_t condval_23;
        if (((int64_t)1 <= (((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3))) {
          condval_23 = ((((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3) - (int64_t)1);
        } else {
          condval_23 = ((((((int64_t)((int)blockIdx.x)) * (int64_t)3) + ((int64_t)((int)blockIdx.y))) & (int64_t)3) + (int64_t)8);
        }
        *(uint4*)(a_1 + (i_10 * 8)) = *(uint4*)&(tl::hcu_buffer_load<unsigned short, 8, true>(reinterpret_cast<const unsigned short*>(((X) + static_cast<uint64_t>(((((int64_t)((int)blockIdx.y)) * (int64_t)73728) + (condval_23 * (int64_t)256))))), ((((((int64_t)((int)threadIdx.x)) & (int64_t)15) * (int64_t)2304) + (((int64_t)i_10) * (int64_t)32)) + (((((int64_t)((int)threadIdx.x)) & (int64_t)63) >> (int64_t)4) * (int64_t)8)), pred_4, 811008).get());
      }
      tl::cp_async_wait<0>();
      __syncthreads();
      {
        bfloat16_t B_local_3[2][16];
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
          #pragma unroll
          for (int p = 0; p < 2; ++p) {
            const int ki_3 = pair * 2 + p;
            #pragma unroll
            for (int j_6 = 0; j_6 < 2; ++j_6) {
              *(uint4*)(B_local_3[p] + (j_6 * 8)) = v41_e11_adjacent_w::consume<3, false>(reinterpret_cast<const bfloat16_t *>(w), j_6, ki_3);
            }
          }
          __builtin_amdgcn_sched_barrier(0);
          #pragma unroll
          for (int p = 0; p < 2; ++p) {
            const int ki_3 = pair * 2 + p;
            #pragma unroll
            for (int kp_3 = 0; kp_3 < 2; ++kp_3) {
              #pragma unroll
              for (int j_7 = 0; j_7 < 2; ++j_7) {
                *(((float32x4*)projection_1) + j_7) = __builtin_hcu_mmac_f32_16x16x16_bf16(*(((bfloat16x4_vec*)B_local_3[p]) + ((j_7 * 2) + kp_3)), *(((bfloat16x4_vec*)a_1) + ((ki_3 * 2) + kp_3)), *((float32x4*)projection_1 + j_7));
              }
            }
          }
        }
      }
      #pragma unroll
      for (int i_11 = 0; i_11 < 8; ++i_11) {
        bool pred_5 = ((((i_11 & 3) * 4) + ((((int)threadIdx.x) & 63) >> 4)) < valid);
        tl::hcu_buffer_store<unsigned short, 1, true>(tl::bit_cast<tl::thread_buffer<unsigned short, 1>>(((bfloat16_t)projection_1[i_11])), reinterpret_cast<unsigned short*>(Y), (((((((((int)blockIdx.y) * 163840) + ((i_11 & 3) * 20480)) + (((((int)threadIdx.x) & 63) >> 4) * 5120)) + (((int)blockIdx.x) * 64)) + ((((int)threadIdx.x) >> 6) * 32)) + ((i_11 >> 2) * 16)) + (((int)threadIdx.x) & 15)), pred_5, 1802240);
      }
    }
  }
}
