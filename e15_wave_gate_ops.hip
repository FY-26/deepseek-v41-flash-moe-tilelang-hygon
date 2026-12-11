#include <hip/hip_runtime.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/gemm.h>

namespace e15_wave_gate_detail {

constexpr int experts = 15;
constexpr int capacity = 64;
constexpr int hidden = 5120;
constexpr int intermediate = 2304;
constexpr int tile_n = 32;
constexpr int tile_k = 256;
constexpr int k_tiles = hidden / tile_k;
constexpr int output_elements = experts * capacity * intermediate;

struct Lane {
  int thread;
  int lane;
  int wave;

  __device__ __forceinline__ int row_group() const { return wave & 1; }
  __device__ __forceinline__ int col_group() const { return wave >> 1; }

  // A and W use the same per-fragment swizzle with different outer tiles.
  __device__ __forceinline__ int mmac_offset(int k_phase) const {
    const int vector = k_phase * 4 + (lane & 3) * 2 + lane / 16;
    const int row = ((lane & 15) / 8) * 8 + (lane & 3) * 2 +
                    (((vector / 32) + ((lane & 7) / 4)) & 1);
    return row * tile_k + (vector & 31) * 8;
  }
};

template <int RowTiles, bool MaskRows>
__device__ __forceinline__ void copy_rows(
    bfloat16_t *destination, const bfloat16_t *source, const int32x4_t &buffer,
    int base, int start, int valid_rows, Lane thread) {
  // The two half-waves cover different rows. The destination records the
  // per-wave XOR in the format expected by Hygon's async-copy intrinsic.
  const uint64_t swizzle = static_cast<uint64_t>(thread.wave * 2) << 16;
#pragma unroll
  for (int tile = 0; tile < RowTiles; ++tile) {
    const int row = tile * 8 + (thread.lane / 32) * 4 + thread.wave;
    const int offset = base + row * hidden + start + (thread.lane & 31) * 8;
    const auto address = reinterpret_cast<uintptr_t>(
        destination + tile * 8 * tile_k + thread.thread * 8);
    auto *target = reinterpret_cast<void *>(address | swizzle);
    if constexpr (MaskRows) {
      tl::cp_async_gs_conditional<16>(target, source + offset, buffer,
                                      offset * sizeof(bfloat16_t), row < valid_rows);
    } else {
      tl::cp_async_gs<16>(target, source + offset, buffer, offset * sizeof(bfloat16_t));
    }
  }
}

__device__ __forceinline__ void snapshot_activation(
    bfloat16_t *reused, const bfloat16_t *shared, Lane thread) {
  const auto *wave_tile = shared + thread.row_group() * 32 * tile_k;
#pragma unroll
  for (int fragment = 0; fragment < 16; ++fragment) {
    const int row_offset = (fragment & 1) * 16 * tile_k;
    const auto *source = wave_tile + row_offset + thread.mmac_offset(fragment / 2);
    *reinterpret_cast<uint4 *>(reused + fragment * 8) = *reinterpret_cast<const uint4 *>(source);
  }
}

__device__ __forceinline__ void project(
    float *acc, const bfloat16_t *reused, const bfloat16_t *shared, Lane thread) {
  const auto *wave_tile = shared + thread.col_group() * 16 * tile_k;
  const auto *activation = reinterpret_cast<const bfloat16x4_vec *>(reused);
  auto *result = reinterpret_cast<float32x4 *>(acc);
  alignas(16) bfloat16_t local[8];
  for (int phase = 0; phase < tile_k / 32; ++phase) {
    *reinterpret_cast<uint4 *>(local) =
        *reinterpret_cast<const uint4 *>(wave_tile + thread.mmac_offset(phase));
    const auto *weight = reinterpret_cast<const bfloat16x4_vec *>(local);
    for (int pack = 0; pack < 2; ++pack) {
      for (int row = 0; row < 2; ++row) {
        result[row] = __builtin_hcu_mmac_f32_16x16x16_bf16(
            weight[pack], activation[phase * 4 + row * 2 + pack], result[row]);
      }
    }
  }
}

template <bool MaskRows>
__device__ __forceinline__ void store(
    bfloat16_t *output, const float *route, const float *gate_acc, const float *up_acc,
    int expert, int column, int valid_rows, Lane thread) {
  const int col = column + thread.col_group() * 16 + (thread.lane & 15);
#pragma unroll
  for (int element = 0; element < 8; ++element) {
    const int row = thread.row_group() * 32 + element * 4 + thread.lane / 16;
    if (!MaskRows || row < valid_rows) {
      const int route_index = expert * capacity + row;
      const int output_index = route_index * intermediate + col;
      const float gate = min(static_cast<float>(static_cast<bfloat16_t>(gate_acc[element])), 10.0f);
      const float up = static_cast<float>(static_cast<bfloat16_t>(up_acc[element]));
      const float clipped_up = max(-10.0f, min(up, 10.0f));
      const float silu = gate / (1.0f + expf(-gate));
      const auto value = static_cast<bfloat16_t>((silu * clipped_up) * route[route_index]);
      tl::hcu_buffer_store<unsigned short, 1, false>(
          tl::bit_cast<tl::thread_buffer<unsigned short, 1>>(value),
          reinterpret_cast<unsigned short *>(output), output_index, true, output_elements);
    }
  }
}

}  // namespace e15_wave_gate_detail

__device__ __forceinline__ void e15_wave_gate(
    const bfloat16_t *x_tiles, const bfloat16_t *W, const int *Meta, const float *Route,
    bfloat16_t *y_tiles, bfloat16_t *shared) {
  using namespace e15_wave_gate_detail;
  const int expert = static_cast<int>(blockIdx.y);
  const int valid_rows = Meta[expert];
  if (valid_rows <= 0) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const Lane thread{tid, tid & 63, tid >> 6};
  const int column = static_cast<int>(blockIdx.x) * tile_n;
  const int activation_base = expert * capacity * hidden;
  const int gate_base = (expert * 2 * intermediate + column) * hidden;
  const int up_base = gate_base + intermediate * hidden;
  const auto activation_buffer = tl::make_wave_buffer_resource(x_tiles, 0xfffffffcu);
  const auto weight_buffer = tl::make_wave_buffer_resource(W, 0xfffffffcu);
  auto *activation = shared;
  auto *gate = activation + capacity * tile_k;
  auto *up = gate + tile_n * tile_k;
  alignas(16) float gate_acc[8] = {};
  alignas(16) float up_acc[8] = {};
  alignas(16) bfloat16_t reused[128];

  copy_rows<8, true>(activation, x_tiles, activation_buffer, activation_base,
                     hidden - tile_k, valid_rows, thread);
  tl::cp_async_commit();
  copy_rows<4, false>(gate, W, weight_buffer, gate_base, hidden - tile_k, valid_rows, thread);
  tl::cp_async_commit();
  copy_rows<4, false>(up, W, weight_buffer, up_base, hidden - tile_k, valid_rows, thread);
  tl::cp_async_commit();

  // Keep three independent async groups in A, gate, up order.
  for (int step = 0; step < k_tiles - 1; ++step) {
    tl::cp_async_wait<2>();
    __syncthreads();
    snapshot_activation(reused, activation, thread);
    __syncthreads();
    const int next = hidden - (step + 2) * tile_k;
    copy_rows<8, true>(activation, x_tiles, activation_buffer, activation_base,
                       next, valid_rows, thread);
    tl::cp_async_commit();

    tl::cp_async_wait<2>();
    __syncthreads();
    project(gate_acc, reused, gate, thread);
    __syncthreads();
    copy_rows<4, false>(gate, W, weight_buffer, gate_base, next, valid_rows, thread);
    tl::cp_async_commit();

    tl::cp_async_wait<2>();
    __syncthreads();
    project(up_acc, reused, up, thread);
    __syncthreads();
    copy_rows<4, false>(up, W, weight_buffer, up_base, next, valid_rows, thread);
    tl::cp_async_commit();
  }

  tl::cp_async_wait<2>();
  __syncthreads();
  snapshot_activation(reused, activation, thread);
  tl::cp_async_wait<1>();
  __syncthreads();
  project(gate_acc, reused, gate, thread);
  tl::cp_async_wait<0>();
  __syncthreads();
  project(up_acc, reused, up, thread);

  if (valid_rows >= capacity) {
    store<false>(y_tiles, Route, gate_acc, up_acc, expert, column, valid_rows, thread);
  } else {
    store<true>(y_tiles, Route, gate_acc, up_acc, expert, column, valid_rows, thread);
  }
}
