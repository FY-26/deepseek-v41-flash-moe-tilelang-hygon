// Specialized gfx936 E6/C16 masked Gate+Act and Down kernels.
// Gate: Wave 0 = Gate (16x16), Wave 1 = Up (16x16), 48 KB LDS, 100% Direct-to-LDS
//       with Cache=3 streaming weights, loop-invariant voff + SGPR soffset, and
//       hardware bounds check on valid rows (zero BUF_VGPR/DS_WRITE on weights).
// Down: N=64, K=256, 40 KB LDS (8 KB A + 32 KB W), Cache=2 streaming weights,
//       early A/W snapshot overlapping 100% of MMACs with next-step HBM loads.
#include <hip/hip_runtime.h>
#include <tl_templates/hcu/atomic.h>
#include <tl_templates/hcu/gemm.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/reduce.h>
#include <tl_templates/hcu/scan.h>
#include <tl_templates/hcu/threadblock_swizzle.h>
#include <tl_templates/hcu/debug.h>
#include <tl_templates/hcu/barrier.h>

namespace v41_e6_c16 {

constexpr int experts = 6;
constexpr int capacity = 16;
constexpr int hidden = 5120;
constexpr int intermediate = 2304;
constexpr int gate_tile_k = 512;
constexpr int down_tile_k = 256;

using LdsVec = uint32_t __attribute__((ext_vector_type(4)));

template <int Cache>
__device__ __forceinline__ void direct_copy_swiz(
    bfloat16_t* lds_ptr_raw, uint64_t swiz, int32x4_t res, uint32_t voff, uint32_t soff) {
  auto* lds = reinterpret_cast<__attribute__((address_space(3))) int*>(
      reinterpret_cast<uintptr_t>(lds_ptr_raw) | swiz);
  __builtin_amdgcn_raw_buffer_load_async_lds(res, lds, 16, voff, soff, 0, Cache);
}

template <int Cache>
__device__ __forceinline__ void issue_gate_16x512(
    bfloat16_t* slot, int32x4_t res, uint32_t soff, int tid) {
  const int wave = tid >> 6;
  const int lane = tid & 63;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int row = i * 2 + wave;
    const uint64_t swiz = static_cast<uint64_t>((row & 3) * 2) << 16;
    const uint32_t voff = static_cast<uint32_t>((row * hidden + lane * 8) * 2);
    direct_copy_swiz<Cache>(slot + i * 1024 + tid * 8, swiz, res, voff, soff);
  }
  tl::cp_async_commit();
}

__device__ __forceinline__ void snap_gate_16x512(LdsVec (&dst)[16], const bfloat16_t* slot, int lane) {
  const uint32_t row = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(slot)) + (lane & 15u) * 1024u;
  const uint32_t skew = (lane & 3u) * 2u + (lane >> 4u);
  const uint32_t addr0 = row + skew * 16u;
  const uint32_t addr14 = row + ((56u + skew) & 63u) * 16u;
  const uint32_t addr15 = row + ((60u + skew) & 63u) * 16u;
  asm volatile("ds_read_b128 %0, %1 offset:0"   : "=&v"(dst[0])  : "v"(addr0)  : "memory");
  asm volatile("ds_read_b128 %0, %1 offset:64"  : "=&v"(dst[1])  : "v"(addr0)  : "memory");
  asm volatile("ds_read_b128 %0, %1 offset:128" : "=&v"(dst[2])  : "v"(addr0)  : "memory");
  asm volatile("ds_read_b128 %0, %1 offset:192" : "=&v"(dst[3])  : "v"(addr0)  : "memory");
  asm volatile("ds_read_b128 %0, %1 offset:256" : "=&v"(dst[4])  : "v"(addr0)  : "memory");
  asm volatile("ds_read_b128 %0, %1 offset:320" : "=&v"(dst[5])  : "v"(addr0)  : "memory");
  asm volatile("ds_read_b128 %0, %1 offset:384" : "=&v"(dst[6])  : "v"(addr0)  : "memory");
  asm volatile("ds_read_b128 %0, %1 offset:448" : "=&v"(dst[7])  : "v"(addr0)  : "memory");
  asm volatile("ds_read_b128 %0, %1 offset:512" : "=&v"(dst[8])  : "v"(addr0)  : "memory");
  asm volatile("ds_read_b128 %0, %1 offset:576" : "=&v"(dst[9])  : "v"(addr0)  : "memory");
  asm volatile("ds_read_b128 %0, %1 offset:640" : "=&v"(dst[10]) : "v"(addr0)  : "memory");
  asm volatile("ds_read_b128 %0, %1 offset:704" : "=&v"(dst[11]) : "v"(addr0)  : "memory");
  asm volatile("ds_read_b128 %0, %1 offset:768" : "=&v"(dst[12]) : "v"(addr0)  : "memory");
  asm volatile("ds_read_b128 %0, %1 offset:832" : "=&v"(dst[13]) : "v"(addr0)  : "memory");
  asm volatile("ds_read_b128 %0, %1"            : "=&v"(dst[14]) : "v"(addr14) : "memory");
  asm volatile("ds_read_b128 %0, %1"            : "=&v"(dst[15]) : "v"(addr15) : "memory");
}

template <int Rows, int Cache>
__device__ __forceinline__ void issue_down_k256(
    bfloat16_t* slot, int32x4_t res, uint32_t soff, int tid) {
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int half_lane = lane >> 5;
  const int col_lane = lane & 31;
  constexpr int iters = Rows / 4;
#pragma unroll
  for (int i = 0; i < iters; ++i) {
    const uint64_t swiz = static_cast<uint64_t>(((i * 2 + wave) & 3) * 2) << 16;
    const int row = (i >> 1) * 8 + half_lane * 4 + (i & 1) * 2 + wave;
    const uint32_t voff = static_cast<uint32_t>((row * intermediate + col_lane * 8) * 2);
    direct_copy_swiz<Cache>(slot + i * 1024 + tid * 8, swiz, res, voff, soff);
  }
  tl::cp_async_commit();
}

__device__ __forceinline__ void snap_down_a_k256(LdsVec (&dst)[8], const bfloat16_t* a, int lane) {
  const uint32_t base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(a))
                        + (((lane & 15u) >> 3u) * 2048u + (lane & 3u) * 512u) * 2u;
  const uint32_t sub_row = (lane & 7u) >> 2u;
  const uint32_t skew = (lane & 3u) * 2u + (lane >> 4u);
#pragma unroll
  for (int ki = 0; ki < 8; ++ki) {
    const uint32_t p = static_cast<uint32_t>(ki) * 4u + skew;
    const uint32_t addr = base + ((((p >> 5u) + sub_row) & 1u) * 256u + (p & 31u) * 8u) * 2u;
    asm volatile("ds_read_b128 %0, %1" : "=&v"(dst[ki]) : "v"(addr) : "memory");
  }
}

__device__ __forceinline__ void snap_down_w_k256(LdsVec (&dst)[16], const bfloat16_t* w, int wave, int lane) {
  const uint32_t base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(w))
                        + (static_cast<uint32_t>(wave) * 8192u + ((lane & 15u) >> 3u) * 2048u + (lane & 3u) * 512u) * 2u;
  const uint32_t sub_row = (lane & 7u) >> 2u;
  const uint32_t skew = (lane & 3u) * 2u + (lane >> 4u);
#pragma unroll
  for (int ki = 0; ki < 8; ++ki) {
    const uint32_t p = static_cast<uint32_t>(ki) * 4u + skew;
    const uint32_t addr = base + ((((p >> 5u) + sub_row) & 1u) * 256u + (p & 31u) * 8u) * 2u;
    asm volatile("ds_read_b128 %0, %1"             : "=&v"(dst[ki * 2 + 0]) : "v"(addr) : "memory");
    asm volatile("ds_read_b128 %0, %1 offset:8192" : "=&v"(dst[ki * 2 + 1]) : "v"(addr) : "memory");
  }
}

}  // namespace v41_e6_c16

__device__ __forceinline__ void v41_e6_c16_gate(
    int* __restrict__ Counts, float* __restrict__ Route,
    bfloat16_t* __restrict__ W, bfloat16_t* __restrict__ X,
    bfloat16_t* __restrict__ Y, void* buf_dyn_shmem) {
  using namespace v41_e6_c16;
  const int expert = (static_cast<int>(blockIdx.y) * 5) % experts;
  const int valid = Counts[expert];
  if (valid <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int col_base = static_cast<int>(blockIdx.x) * 16;

  const int32x4_t x_res = tl::make_wave_buffer_resource(
      X + static_cast<int64_t>(expert) * capacity * hidden, valid * hidden * 2);
  const int64_t wg_base = (static_cast<int64_t>(expert) * 2 * intermediate + col_base) * hidden;
  const int64_t wu_base = wg_base + static_cast<int64_t>(intermediate) * hidden;
  const int32x4_t wg_res = tl::make_wave_buffer_resource(W + wg_base, 16 * hidden * 2);
  const int32x4_t wu_res = tl::make_wave_buffer_resource(W + wu_base, 16 * hidden * 2);

  bfloat16_t* a_slot  = reinterpret_cast<bfloat16_t*>(buf_dyn_shmem);  // 16 KB
  bfloat16_t* wg_slot = a_slot + 8192;                                  // 16 KB
  bfloat16_t* wu_slot = wg_slot + 8192;                                 // 16 KB
  bfloat16_t* my_w    = (wave == 0) ? wg_slot : wu_slot;

  float32x4 acc{};
  LdsVec a_reg[16];
  LdsVec w_reg[16];

  const uint32_t soff0 = static_cast<uint32_t>(9 * gate_tile_k * 2);
  issue_gate_16x512<0>(a_slot,  x_res,  soff0, tid);
  issue_gate_16x512<3>(wg_slot, wg_res, soff0, tid);
  issue_gate_16x512<3>(wu_slot, wu_res, soff0, tid);

  for (int step = 8; step >= 0; --step) {
    const uint32_t soff = static_cast<uint32_t>(step * gate_tile_k * 2);
    tl::cp_async_wait<2>();
    __syncthreads();
    snap_gate_16x512(a_reg, a_slot, lane);
    tl::cp_async_wait<0>();
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __syncthreads();
    issue_gate_16x512<0>(a_slot, x_res, soff, tid);
    snap_gate_16x512(w_reg, my_w, lane);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __syncthreads();
    issue_gate_16x512<3>(wg_slot, wg_res, soff, tid);
    issue_gate_16x512<3>(wu_slot, wu_res, soff, tid);

    const auto* av = reinterpret_cast<const bfloat16x4_vec*>(a_reg);
    const auto* wv = reinterpret_cast<const bfloat16x4_vec*>(w_reg);
#pragma unroll
    for (int k = 0; k < 32; ++k) {
      acc = __builtin_hcu_mmac_f32_16x16x16_bf16(wv[k], av[k], acc);
    }
  }

  tl::cp_async_wait<2>();
  __syncthreads();
  snap_gate_16x512(a_reg, a_slot, lane);
  tl::cp_async_wait<0>();
  __syncthreads();
  snap_gate_16x512(w_reg, my_w, lane);
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  {
    const auto* av = reinterpret_cast<const bfloat16x4_vec*>(a_reg);
    const auto* wv = reinterpret_cast<const bfloat16x4_vec*>(w_reg);
#pragma unroll
    for (int k = 0; k < 32; ++k) {
      acc = __builtin_hcu_mmac_f32_16x16x16_bf16(wv[k], av[k], acc);
    }
  }

  __syncthreads();
  float* exch = reinterpret_cast<float*>(a_slot);
  if (wave == 1) {
    *reinterpret_cast<float4*>(exch + lane * 4) = *reinterpret_cast<const float4*>(&acc);
  }
  __syncthreads();
  if (wave == 0) {
    float4 up_v = *reinterpret_cast<const float4*>(exch + lane * 4);
    float up_arr[4] = {up_v.x, up_v.y, up_v.z, up_v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = i * 4 + (lane >> 4);
      if (row < valid) {
        const int token = expert * capacity + row;
        const int col = col_base + (lane & 15);
        const float g = min(float(bfloat16_t(acc[i])), 10.0f);
        const float u = max(-10.0f, min(float(bfloat16_t(up_arr[i])), 10.0f));
        const auto val = bfloat16_t(((g / (1.0f + expf(-g))) * u) * Route[token]);
        tl::hcu_buffer_store<unsigned short, 1, false>(
            tl::bit_cast<tl::thread_buffer<unsigned short, 1>>(val),
            reinterpret_cast<unsigned short*>(Y),
            token * intermediate + col, true, experts * capacity * intermediate);
      }
    }
  }
}

__device__ __forceinline__ void v41_e6_c16_down(
    int* __restrict__ Counts, bfloat16_t* __restrict__ W,
    bfloat16_t* __restrict__ X, bfloat16_t* __restrict__ Y,
    void* buf_dyn_shmem) {
  using namespace v41_e6_c16;
  const int expert = static_cast<int>(blockIdx.y);
  const int valid = Counts[expert];
  if (valid <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int col_base = static_cast<int>(blockIdx.x) * 64;

  const int32x4_t x_res = tl::make_wave_buffer_resource(
      X + static_cast<int64_t>(expert) * capacity * intermediate, valid * intermediate * 2);
  const int32x4_t w_res = tl::make_wave_buffer_resource(
      W + (static_cast<int64_t>(expert) * hidden + col_base) * intermediate, 64 * intermediate * 2);

  bfloat16_t* a_slot = reinterpret_cast<bfloat16_t*>(buf_dyn_shmem);  // 8 KB
  bfloat16_t* w_slot = a_slot + 4096;                                  // 32 KB (total 40 KB)

  const bool rev = (((static_cast<int>(blockIdx.x) + expert) & 1) != 0);
  int k_cur = rev ? 8 : 0;
  const int k_inc = rev ? -1 : 1;

  float32x4 acc0{}, acc1{};
  LdsVec a_reg[8];
  LdsVec w_reg[16];

  const uint32_t soff0 = static_cast<uint32_t>(k_cur * down_tile_k * 2);
  issue_down_k256<16, 0>(a_slot, x_res, soff0, tid);
  issue_down_k256<64, 2>(w_slot, w_res, soff0, tid);

  for (int step = 0; step < 8; ++step) {
    k_cur += k_inc;
    const uint32_t soff_nxt = static_cast<uint32_t>(k_cur * down_tile_k * 2);
    tl::cp_async_wait<1>();
    __syncthreads();
    snap_down_a_k256(a_reg, a_slot, lane);
    tl::cp_async_wait<0>();
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __syncthreads();
    issue_down_k256<16, 0>(a_slot, x_res, soff_nxt, tid);
    snap_down_w_k256(w_reg, w_slot, wave, lane);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __syncthreads();
    issue_down_k256<64, 2>(w_slot, w_res, soff_nxt, tid);

    const auto* av = reinterpret_cast<const bfloat16x4_vec*>(a_reg);
    const auto* wv = reinterpret_cast<const bfloat16x4_vec*>(w_reg);
#pragma unroll
    for (int ki = 0; ki < 8; ++ki) {
      acc0 = __builtin_hcu_mmac_f32_16x16x16_bf16(wv[ki * 4 + 0], av[ki * 2 + 0], acc0);
      acc1 = __builtin_hcu_mmac_f32_16x16x16_bf16(wv[ki * 4 + 2], av[ki * 2 + 0], acc1);
      acc0 = __builtin_hcu_mmac_f32_16x16x16_bf16(wv[ki * 4 + 1], av[ki * 2 + 1], acc0);
      acc1 = __builtin_hcu_mmac_f32_16x16x16_bf16(wv[ki * 4 + 3], av[ki * 2 + 1], acc1);
    }
  }

  tl::cp_async_wait<1>();
  __syncthreads();
  snap_down_a_k256(a_reg, a_slot, lane);
  tl::cp_async_wait<0>();
  __syncthreads();
  snap_down_w_k256(w_reg, w_slot, wave, lane);
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  {
    const auto* av = reinterpret_cast<const bfloat16x4_vec*>(a_reg);
    const auto* wv = reinterpret_cast<const bfloat16x4_vec*>(w_reg);
#pragma unroll
    for (int ki = 0; ki < 8; ++ki) {
      acc0 = __builtin_hcu_mmac_f32_16x16x16_bf16(wv[ki * 4 + 0], av[ki * 2 + 0], acc0);
      acc1 = __builtin_hcu_mmac_f32_16x16x16_bf16(wv[ki * 4 + 2], av[ki * 2 + 0], acc1);
      acc0 = __builtin_hcu_mmac_f32_16x16x16_bf16(wv[ki * 4 + 1], av[ki * 2 + 1], acc0);
      acc1 = __builtin_hcu_mmac_f32_16x16x16_bf16(wv[ki * 4 + 3], av[ki * 2 + 1], acc1);
    }
  }

  const int col0 = col_base + wave * 32 + (lane & 15);
  const int col1 = col0 + 16;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = i * 4 + (lane >> 4);
    if (row < valid) {
      const int base_y = (expert * capacity + row) * hidden;
      tl::hcu_buffer_store<unsigned short, 1, false>(
          tl::bit_cast<tl::thread_buffer<unsigned short, 1>>(bfloat16_t(acc0[i])),
          reinterpret_cast<unsigned short*>(Y), base_y + col0, true, experts * capacity * hidden);
      tl::hcu_buffer_store<unsigned short, 1, false>(
          tl::bit_cast<tl::thread_buffer<unsigned short, 1>>(bfloat16_t(acc1[i])),
          reinterpret_cast<unsigned short*>(Y), base_y + col1, true, experts * capacity * hidden);
    }
  }
}
