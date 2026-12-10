#include <hip/hip_runtime.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/gemm.h>

// Device primitives used by the TileLang schedule. The schedule owns the CTA,
// wave roles, 64 KiB LDS arena, and the inter-wave synchronization.
namespace moe_wave {
constexpr int k = 2304;
constexpr int n = 5120;
using Accumulators = float32x4[2][16];
using Activation = uint4[2];

__device__ __forceinline__ bfloat16_t *offset_bf16(bfloat16_t *base, int64_t offset) {
  return base + offset;
}

__device__ __forceinline__ const bfloat16_t *offset_bf16(const bfloat16_t *base, int64_t offset) {
  return base + offset;
}

__device__ __forceinline__ void clear_accumulators(float *accum) {
  #pragma unroll
  for (int i = 0; i < 128; ++i) {
    accum[i] = 0;
  }
}

__device__ __forceinline__ void advance_activation(uint32_t *dst, const uint32_t *src) {
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    dst[i] = src[i];
  }
}

__device__ __forceinline__ void resource(int *dst, const bfloat16_t *src, int size_bytes) {
  *reinterpret_cast<int32x4_t *>(dst) = tl::make_wave_buffer_resource(src, size_bytes);
}

__device__ __forceinline__ void dma_strips(
    bfloat16_t *dst, const int *description, int tid, int step) {
  const int row = tid >> 3;
  const int chunk = (tid & 7) ^ (row & 7);
  const uint32_t base = (row * k + chunk * 8) * sizeof(bfloat16_t);
  constexpr uint32_t stride = 16 * k * sizeof(bfloat16_t);
  const uint32_t lds = __builtin_amdgcn_readfirstlane(
      static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst)) + tid * 16);
  const uint32_t k_offset = step * 64 * sizeof(bfloat16_t);
  const int32x4_t desc = *reinterpret_cast<const int32x4_t *>(description);
  asm volatile(
      "s_mov_b32 m0, %[lds]\n\t"
      "buffer_load_dwordx4 %[x0], %[res], %[k] offen lds\n\t"
      "s_add_u32 m0, m0, 2048\n\t"
      "buffer_load_dwordx4 %[x1], %[res], %[k] offen lds\n\t"
      "s_add_u32 m0, m0, 2048\n\t"
      "buffer_load_dwordx4 %[x2], %[res], %[k] offen lds\n\t"
      "s_add_u32 m0, m0, 2048\n\t"
      "buffer_load_dwordx4 %[x3], %[res], %[k] offen lds\n\t"
      "s_add_u32 m0, m0, 2048\n\t"
      "buffer_load_dwordx4 %[x4], %[res], %[k] offen lds\n\t"
      "s_add_u32 m0, m0, 2048\n\t"
      "buffer_load_dwordx4 %[x5], %[res], %[k] offen lds\n\t"
      "s_add_u32 m0, m0, 2048\n\t"
      "buffer_load_dwordx4 %[x6], %[res], %[k] offen lds\n\t"
      "s_add_u32 m0, m0, 2048\n\t"
      "buffer_load_dwordx4 %[x7], %[res], %[k] offen lds"
      :
      : [lds] "s"(lds), [res] "s"(desc), [k] "s"(k_offset), [x0] "v"(base),
        [x1] "v"(base + stride), [x2] "v"(base + 2 * stride), [x3] "v"(base + 3 * stride),
        [x4] "v"(base + 4 * stride), [x5] "v"(base + 5 * stride),
        [x6] "v"(base + 6 * stride), [x7] "v"(base + 7 * stride)
      : "scc", "memory");
}

__device__ __forceinline__ void load_activation(
    uint32_t *dst, const int *description, int tid, int step) {
  const int lane = tid & 63;
  const int row = (tid >> 6) * 32 + (lane & 15);
  const auto desc = *reinterpret_cast<const int32x4_t *>(description);
  auto &fragment = *reinterpret_cast<Activation *>(dst);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int offset = (row + i * 16) * k + (lane >> 4) * 8 + step * 32;
    fragment[i] = tl::bit_cast<uint4>(
        tl::hcu_buffer_load_impl<float, 4>(desc, offset * sizeof(bfloat16_t), 0));
  }
}

__device__ __forceinline__ void mma32(float *dst, const uint32_t *a, const bfloat16_t *w) {
  auto &acc = *reinterpret_cast<Accumulators *>(dst);
  const auto &activation = *reinterpret_cast<const Activation *>(a);
  uint4 weight[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    weight[j] = *reinterpret_cast<const uint4 *>(w + j * 16 * 64);
  }
  __builtin_amdgcn_sched_barrier(0);
  __builtin_amdgcn_s_waitcnt(0xc07f);
  __builtin_amdgcn_sched_barrier(0);
#pragma unroll
  for (int step = 0; step < 2; ++step) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        acc[i][j] = __builtin_hcu_mmac_f32_16x16x16_bf16(
            reinterpret_cast<const bfloat16x4_vec *>(&weight[j])[step],
            reinterpret_cast<const bfloat16x4_vec *>(&activation[i])[step], acc[i][j]);
      }
    }
  }
}

template <bool CheckRows, bool UsesRowIds = false>
__device__ __forceinline__ void write_rows(
    bfloat16_t *y, int valid, int tid, const Accumulators &acc, int rows,
    const int *row_ids = nullptr, int expert = 0) {
  const int lane = tid & 63;
  const int m_base = (tid >> 6) * 32 + (lane >> 4);
  const int n_base = lane & 15;
  const auto desc = tl::make_wave_buffer_resource(y, rows * n * sizeof(bfloat16_t));
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int row = m_base + i * 16 + 4 * e;
      if (!CheckRows || (UsesRowIds ? row_ids[row] == expert : row < valid)) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int offset = row * n + n_base + j * 16;
          const auto value = static_cast<bfloat16_t>(acc[i][j][e]);
          const auto item = tl::bit_cast<tl::thread_buffer<unsigned short, 1>>(value);
          tl::hcu_buffer_store_impl<unsigned short, 1>(item, desc, offset * sizeof(bfloat16_t), 0);
        }
      }
    }
  }
}

__device__ __forceinline__ void write_masked(
    bfloat16_t *y, int valid, int tid, const float *accum, int rows) {
  const auto &acc = *reinterpret_cast<const Accumulators *>(accum);
  if (valid >= rows) {
    write_rows<false>(y, valid, tid, acc, rows);
  } else {
    write_rows<true>(y, valid, tid, acc, rows);
  }
}

__device__ __forceinline__ void write_contiguous(
    bfloat16_t *y, const int *row_ids, int first, int expert, int tid,
    const float *accum, int rows) {
  const auto &acc = *reinterpret_cast<const Accumulators *>(accum);
  const int *tile_ids = row_ids + first;
  if (tile_ids[rows - 1] == expert) {
    write_rows<false>(y, rows, tid, acc, rows);
  } else {
    write_rows<true, true>(y, rows, tid, acc, rows, tile_ids, expert);
  }
}
}  // namespace moe_wave
