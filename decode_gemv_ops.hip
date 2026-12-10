#include <hip/hip_runtime.h>
#include <tl_templates/hcu/gemm.h>
#include <type_traits>

namespace decode_gemv {
constexpr int hidden = 5120;
constexpr int intermediate = 2304;

template <bool Gate>
__device__ __forceinline__ void project(
    const bfloat16_t *x, const bfloat16_t *weights, const float *route,
    bfloat16_t *out, int lane, int col, int valid) {
  constexpr int k = Gate ? hidden : intermediate;
  constexpr int n = Gate ? intermediate : hidden;
  constexpr int width = Gate ? 8 : 4;
  using Packed = typename std::conditional<Gate, uint4, uint2>::type;
  const auto *first = reinterpret_cast<const Packed *>(weights + col * k);
  for (int row = 0; row < valid; ++row) {
    const auto *input = reinterpret_cast<const Packed *>(x + row * k);
    float a = 0.0f;
    float b = 0.0f;
#pragma unroll 2
    for (int q = 0; q < k / (64 * width); ++q) {
      const int offset = 64 * q + lane;
      const Packed x_part = input[offset];
      const Packed w_part = first[offset];
      Packed u_part;
      if constexpr (Gate) {
        u_part = first[(n * k) / width + offset];
      }
      const auto *xs = reinterpret_cast<const bfloat16_t *>(&x_part);
      const auto *ws = reinterpret_cast<const bfloat16_t *>(&w_part);
#pragma unroll
      for (int i = 0; i < width; ++i) {
        const float sample = static_cast<float>(xs[i]);
        a = fmaf(sample, static_cast<float>(ws[i]), a);
        if constexpr (Gate) {
          const auto *us = reinterpret_cast<const bfloat16_t *>(&u_part);
          b = fmaf(sample, static_cast<float>(us[i]), b);
        }
      }
    }
#pragma unroll
    for (int offset = 32; offset > 0; offset /= 2) {
      a += __shfl_down(a, offset, 64);
      if constexpr (Gate) {
        b += __shfl_down(b, offset, 64);
      }
    }
    if (lane == 0) {
      if constexpr (Gate) {
        const float g = fminf(static_cast<float>(static_cast<bfloat16_t>(a)), 10.0f);
        const float u = fmaxf(-10.0f, fminf(static_cast<float>(static_cast<bfloat16_t>(b)), 10.0f));
        a = ((g / (1.0f + expf(-g))) * u) * route[row];
      }
      out[row * n + col] = static_cast<bfloat16_t>(a);
    }
  }
}

__device__ __forceinline__ void launch_gate(
    const bfloat16_t *x, const bfloat16_t *weights, const float *route,
    bfloat16_t *out, int64_t row, int64_t expert, int lane, int col, int valid) {
  project<true>(x + row * hidden, weights + expert * 2 * intermediate * hidden,
                route + row, out + row * intermediate, lane, col, valid);
}

__device__ __forceinline__ void launch_down(
    const bfloat16_t *x, const bfloat16_t *weights, bfloat16_t *out,
    int64_t row, int64_t expert, int lane, int col, int valid) {
  project<false>(x + row * intermediate, weights + expert * hidden * intermediate,
                 nullptr, out + row * hidden, lane, col, valid);
}
}  // namespace decode_gemv


namespace contiguous_decode {

template <bool Gate>
__device__ __forceinline__ void run(
    const bfloat16_t *x, const bfloat16_t *w, const int32_t *meta, const void *route,
    bfloat16_t *y, int rows, int col, int lane) {
  constexpr int k = Gate ? decode_gemv::hidden : decode_gemv::intermediate;
  constexpr int n = Gate ? decode_gemv::intermediate : decode_gemv::hidden;
  for (int chunk = 0; chunk < rows; chunk += 64) {
    const int slot = chunk + lane;
    unsigned long long active = __ballot(slot < rows && meta[slot] == 0);
    while (active) {
      const int row = chunk + __ffsll(active) - 1;
      const float *weights = nullptr;
      if constexpr (Gate) {
        weights = static_cast<const float *>(route) + row;
      }
      decode_gemv::project<Gate>(x + int64_t(row) * k, w, weights,
                                 y + int64_t(row) * n, lane, col, 1);
      active &= active - 1;
    }
  }
}

}  // namespace contiguous_decode
