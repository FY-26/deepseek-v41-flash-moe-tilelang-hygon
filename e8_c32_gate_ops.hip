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
      float broadcast_var_2 = 0x0p+0f/*0.000000e+00*/;
      *(float4*)(projection_1 + 0) = make_float4(broadcast_var_2, broadcast_var_2, broadcast_var_2, broadcast_var_2);
      float broadcast_var_3 = 0x0p+0f/*0.000000e+00*/;
      *(float4*)(up_1 + 0) = make_float4(broadcast_var_3, broadcast_var_3, broadcast_var_3, broadcast_var_3);
      #pragma unroll
      for (int i_9 = 0; i_9 < 8; ++i_9) {
        tl::cp_async_gs<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)a)[((i_9 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_9 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(X[((((((((int)blockIdx.y) * 3) & 7) * 163840) + (i_9 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((int)threadIdx.x) & 63) * 8))])), X_cp_async_resource, (((((((((int)blockIdx.y) * 3) & 7) * 163840) + (i_9 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((int)threadIdx.x) & 63) * 8))) * sizeof(unsigned short));
      }
      tl::cp_async_commit();
      #pragma unroll
      for (int i_10 = 0; i_10 < 8; ++i_10) {
        tl::cp_async_gs<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)w)[((i_10 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_10 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(W[(((((((((int)blockIdx.y) * 3) & 7) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_10 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((int)threadIdx.x) & 63) * 8))])), W_cp_async_resource, ((((((((((int)blockIdx.y) * 3) & 7) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_10 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((int)threadIdx.x) & 63) * 8))) * sizeof(unsigned short));
      }
      tl::cp_async_commit();
      #pragma unroll
      for (int i_11 = 0; i_11 < 8; ++i_11) {
        tl::cp_async_gs<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)w_up)[((i_11 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_11 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(W[((((((((((int)blockIdx.y) * 3) & 7) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_11 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((int)threadIdx.x) & 63) * 8)) + 11796480)])), W_cp_async_resource, (((((((((((int)blockIdx.y) * 3) & 7) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_11 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + ((((int)threadIdx.x) & 63) * 8)) + 11796480)) * sizeof(unsigned short));
      }
      tl::cp_async_commit();
      for (int block_k_1 = 0; block_k_1 < 9; ++block_k_1) {
        tl::cp_async_wait<2>();
        __syncthreads();
        #pragma unroll
        for (int i_12 = 0; i_12 < 16; ++i_12) {
          *(uint4*)(a_reused_1 + (i_12 * 8)) = *(uint4*)(((bfloat16_t*)a) + (((((int)threadIdx.x) & 15) * 512) + (((((i_12 * 4) + ((((int)threadIdx.x) & 3) * 2)) + ((((int)threadIdx.x) & 63) >> 4)) & 63) * 8)));
        }
        tl::cp_async_wait<1>();
        __syncthreads();
        #pragma unroll
        for (int i_13 = 0; i_13 < 8; ++i_13) {
          tl::cp_async_gs<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)a)[((i_13 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_13 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(X[((((((((((int)blockIdx.y) * 3) & 7) * 163840) + (i_13 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + (block_k_1 * 512)) + ((((int)threadIdx.x) & 63) * 8)) + 512)])), X_cp_async_resource, (((((((((((int)blockIdx.y) * 3) & 7) * 163840) + (i_13 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + (block_k_1 * 512)) + ((((int)threadIdx.x) & 63) * 8)) + 512)) * sizeof(unsigned short));
        }
        tl::cp_async_commit();
        {
          bfloat16_t B_local_4[8];
          for (int ki_4 = 0; ki_4 < 16; ++ki_4) {
            *(uint4*)(B_local_4 + 0) = *(uint4*)(((bfloat16_t*)w) + (((((int)threadIdx.x) & 15) * 512) + (((((ki_4 * 4) + ((((int)threadIdx.x) & 3) * 2)) + ((((int)threadIdx.x) & 63) >> 4)) & 63) * 8)));
            for (int kp_4 = 0; kp_4 < 2; ++kp_4) {
              *(((float32x4*)projection_1) + 0) = __builtin_hcu_mmac_f32_16x16x16_bf16(*(((bfloat16x4_vec*)B_local_4) + kp_4), *(((bfloat16x4_vec*)a_reused_1) + ((ki_4 * 2) + kp_4)), *((float32x4*)projection_1 + 0));
            }
          }
        }
        tl::cp_async_wait<1>();
        __syncthreads();
        #pragma unroll
        for (int i_14 = 0; i_14 < 8; ++i_14) {
          tl::cp_async_gs<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)w)[((i_14 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_14 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(W[(((((((((((int)blockIdx.y) * 3) & 7) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_14 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + (block_k_1 * 512)) + ((((int)threadIdx.x) & 63) * 8)) + 512)])), W_cp_async_resource, ((((((((((((int)blockIdx.y) * 3) & 7) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_14 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + (block_k_1 * 512)) + ((((int)threadIdx.x) & 63) * 8)) + 512)) * sizeof(unsigned short));
        }
        tl::cp_async_commit();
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
          tl::cp_async_gs<16>(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>((&(((bfloat16_t*)w_up)[((i_15 * 1024) + (((int)threadIdx.x) * 8))]))) | static_cast<uint64_t>(((((((i_15 * 2) + (((int)threadIdx.x) >> 6))) & 3) * 2)) << 16)), (&(W[(((((((((((int)blockIdx.y) * 3) & 7) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_15 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + (block_k_1 * 512)) + ((((int)threadIdx.x) & 63) * 8)) + 11796992)])), W_cp_async_resource, ((((((((((((int)blockIdx.y) * 3) & 7) * 23592960) + (((int)blockIdx.x) * 81920)) + (i_15 * 10240)) + ((((int)threadIdx.x) >> 6) * 5120)) + (block_k_1 * 512)) + ((((int)threadIdx.x) & 63) * 8)) + 11796992)) * sizeof(unsigned short));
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
            tl::hcu_buffer_store<unsigned short, 1, false>(tl::bit_cast<tl::thread_buffer<unsigned short, 1>>(((bfloat16_t)(((min(((float)((bfloat16_t)projection_1[i_17])), 0x1.4p+3f/*1.000000e+01*/) / (0x1p+0f/*1.000000e+00*/ + expf((min(((float)((bfloat16_t)projection_1[i_17])), 0x1.4p+3f/*1.000000e+01*/) * -0x1p+0f/*-1.000000e+00*/)))) * max(-0x1.4p+3f/*-1.000000e+01*/, min(((float)((bfloat16_t)up_1[i_17])), 0x1.4p+3f/*1.000000e+01*/))) * Route[(((((((int)blockIdx.y) * 3) & 7) * 32) + (i_17 * 4)) + ((((int)threadIdx.x) & 63) >> 4))]))), reinterpret_cast<unsigned short*>(Y), (((((((((int)blockIdx.y) * 3) & 7) * 73728) + (i_17 * 9216)) + (((((int)threadIdx.x) & 63) >> 4) * 2304)) + (((int)blockIdx.x) * 16)) + (((int)threadIdx.x) & 15)), true, 589824);
          }
        }
      }
    }
  }
}
