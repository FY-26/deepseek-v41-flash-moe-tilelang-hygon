// Striped long-K gfx936 Masked BF16 MoE kernels (raw unpacked K-major weights).
// - Gate+Act (10 waves = 640 threads, 64 KB LDS, 0 VGPR spills):
//     SubN=4, K=2560 (2 k-steps across H=5120), strided W across CTAs to avoid
//     HBM channel aliasing, EarlyW0 prefetch, software-pipelined w4 LDS ping-pong,
//     fused in-loop FP32->BF16 clipped SwiGLU + FP32 routing, and LDS Y-buffer
//     (8 B/pass/row) for pure HBM read bursts without read/write turnaround.
// - Down (8 waves = 512 threads, 64 KB LDS, 0 VGPR spills):
//     SubN=16, K=768 (3 k-steps across I=2304), strided W across CTAs,
//     register-buffered 128-bit coalesced end-flush, exact tail guard for any GridX.
// - Fused 80-CTA 1-Kernel (10 waves = 640 threads, 64 KB LDS, 0 VGPR spills):
//     Exact 1.00-wave resident Gate -> per-expert/per-pool atomic barrier ->
//     GLC=1 L2-hot Down with self-resetting Sync[16] for infinite dynamic Graph Replay.
// All kernels preserve untouched NaN padding and safely loop in 32-row chunks for >32 rows.
#include <type_traits>
#include <hip/hip_runtime.h>
#include <tl_templates/hcu/gemm.h>
#include <tl_templates/hcu/copy.h>

namespace v41_masked_wide_k {

constexpr int H = 5120;
constexpr int I = 2304;

using LdsVec = uint32_t __attribute__((ext_vector_type(4)));
using LdsVec2 = uint32_t __attribute__((ext_vector_type(2)));
using bf16x4 = uint16_t __attribute__((ext_vector_type(4)));

template <int Start, int End, typename Fn>
__device__ __forceinline__ void static_for(Fn&& fn) {
  if constexpr (Start < End) {
    fn(std::integral_constant<int, Start>{});
    static_for<Start + 1, End>(static_cast<Fn&&>(fn));
  }
}

template <int CachePolicy = 0>
__device__ __forceinline__ void cp_lds(void* lds_ptr, int32x4_t res, uint32_t voff, uint32_t soff) {
  auto* lds = reinterpret_cast<__attribute__((address_space(3))) int*>(
      reinterpret_cast<uintptr_t>(lds_ptr));
  __builtin_amdgcn_raw_buffer_load_async_lds(res, lds, 16, voff, soff, 0, CachePolicy);
}
__device__ __forceinline__ void wait_vm0() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
__device__ __forceinline__ void wait_lgkm0() { asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wait_lgkm() { asm volatile("s_waitcnt lgkmcnt(%0)" :: "n"(N) : "memory"); }
__device__ __forceinline__ void wait_lgkm0_bar() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }
__device__ __forceinline__ void wait_vm0_lgkm0_bar() { asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wait_vmcnt() { asm volatile("s_waitcnt vmcnt(%0)" :: "n"(N) : "memory"); }
__device__ __forceinline__ void lds_store_f4(uint32_t addr, const float32x4& val) {
  LdsVec v = *reinterpret_cast<const LdsVec*>(&val);
  asm volatile("ds_write_b128 %0, %1" :: "v"(addr), "v"(v));
}

// =========================================================================
// Core Gate+SwiGLU+Route (10 waves = 640 threads, SubN=4, K=2560)
// =========================================================================
template <bool TwoRowTiles>
__device__ __forceinline__ void gate_sep4_10w_run(
    const float* __restrict__ Route, const bfloat16_t* __restrict__ W,
    const bfloat16_t* __restrict__ X, bfloat16_t* __restrict__ Y,
    void* smem, int groups, int capacity, int expert, int row_base, int chunk,
    int tile_offset, int tile_stride, int num_tiles) {
  if (num_tiles <= 0) return;
  constexpr int SubN = 4;
  constexpr int RowStride = 5152;
  constexpr int StageBytes = 4 * RowStride; // 20608 B -> DB = 41216 B
  constexpr int RowBlks = TwoRowTiles ? 2 : 1;
  constexpr uint32_t RedBase = 41216u;      // 10240 B -> 51456 B
  constexpr uint32_t YBufBase = 51456u;     // 14080 B free
  constexpr int MaxBatch = TwoRowTiles ? 54 : 110;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int lane = tid & 63, lane_n = lane & 15, lane_k = lane >> 4;

  const int64_t wg_e = static_cast<int64_t>(expert) * 2 * I * H;
  const int64_t wu_e = wg_e + static_cast<int64_t>(I) * H;
  const int32x4_t rg = tl::make_wave_buffer_resource(W + wg_e, I * H * 2);
  const int32x4_t ru = tl::make_wave_buffer_resource(W + wu_e, I * H * 2);
  const int32x4_t x_res = tl::make_wave_buffer_resource(
      X + (static_cast<int64_t>(expert) * capacity + row_base) * H, chunk * H * 2);
  const int y_limit = groups * capacity * I;

  const uint32_t smem_u32 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem));
  char* smem_c = reinterpret_cast<char*>(smem);

  const int lid0 = wave * 2, lid1 = lid0 + 1;
  const uint32_t w_voff0 = static_cast<uint32_t>(((lid0 / 5) * H + (lid0 % 5) * 512 + lane * 8) * 2);
  const uint32_t w_voff1 = static_cast<uint32_t>(((lid1 / 5) * H + (lid1 % 5) * 512 + lane * 8) * 2);
  const uint32_t w_lds0  = static_cast<uint32_t>((lid0 / 5) * RowStride + (lid0 % 5) * 1024);
  const uint32_t w_lds1  = static_cast<uint32_t>((lid1 / 5) * RowStride + (lid1 % 5) * 1024);
  const uint32_t w_rd_off = static_cast<uint32_t>((lane_n & 3) * RowStride + wave * 512 + lane_k * 16);

  float my_rw = 0.0f;
  if (wave < 4 * RowBlks && lane_n < 4) {
    const int r_loc = (wave >> 2) * 16 + (wave & 3) * 4 + lane_k;
    if (r_loc < chunk) my_rw = Route[expert * capacity + row_base + r_loc];
  }

  const uint32_t t_base_b   = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tile_offset * SubN * H * 2));
  const uint32_t t_stride_b = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tile_stride * SubN * H * 2));
  auto issue_soff = [&](uint32_t p_soff, int is_u, int ks, int stg) {
    const int32x4_t res = is_u ? ru : rg;
    char* dst = smem_c + stg * StageBytes;
    const uint32_t soff = __builtin_amdgcn_readfirstlane(p_soff + static_cast<uint32_t>(ks * 2560 * 2));
    cp_lds<0>(dst + w_lds0, res, w_voff0, soff);
    cp_lds<0>(dst + w_lds1, res, w_voff1, soff);
  };

  const int r_in_pair = lane >> 5, c_in_pair = lane & 31;
  const uint32_t a_voff_pair = static_cast<uint32_t>((r_in_pair * H + c_in_pair * 8) * 2);
  LdsVec a_lo[2][8], a_hi[TwoRowTiles ? 2 : 1][8];

  auto load_a16 = [&](LdsVec (&dst)[8], int r_tile_base, int ks, uint32_t base_off) {
    char* a_dst = smem_c + base_off + wave * 4096;
    const uint32_t a_rd = smem_u32 + base_off + static_cast<uint32_t>(wave * 4096 + (lane_n & 7) * 512 + lane_k * 16);
    const uint32_t k_soff = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>((ks * 2560 + wave * 256) * 2));
    #pragma unroll
    for (int ki = 0; ki < 8; ++ki) dst[ki] = LdsVec{0, 0, 0, 0};
    #pragma unroll
    for (int pr = 0; pr < 4; ++pr) {
      if (r_tile_base + pr * 2 < chunk) {
        const uint32_t s = __builtin_amdgcn_readfirstlane(k_soff + static_cast<uint32_t>((r_tile_base + pr * 2) * H * 2));
        cp_lds<0>(a_dst + pr * 1024, x_res, a_voff_pair, s);
      }
    }
    wait_vm0();
    if (lane_n < 8 && (r_tile_base + lane_n) < chunk) {
      #pragma unroll
      for (int ki = 0; ki < 8; ++ki)
        asm volatile("ds_read_b128 %0, %1 offset:%2" : "=&v"(dst[ki]) : "v"(a_rd), "n"(ki * 64));
      wait_lgkm0();
    }
    if (r_tile_base + 8 < chunk) {
      #pragma unroll
      for (int pr = 0; pr < 4; ++pr) {
        if (r_tile_base + 8 + pr * 2 < chunk) {
          const uint32_t s = __builtin_amdgcn_readfirstlane(k_soff + static_cast<uint32_t>((r_tile_base + 8 + pr * 2) * H * 2));
          cp_lds<0>(a_dst + pr * 1024, x_res, a_voff_pair, s);
        }
      }
      wait_vm0();
      if (lane_n >= 8 && (r_tile_base + lane_n) < chunk) {
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki)
          asm volatile("ds_read_b128 %0, %1 offset:%2" : "=&v"(dst[ki]) : "v"(a_rd), "n"(ki * 64));
        wait_lgkm0();
      }
    }
  };

  // Overlap initial W(0,0,0) into smem[0..20608] with A staging in smem[20608..61568].
  issue_soff(t_base_b, 0, 0, 0);
  load_a16(a_lo[0], 0, 0, 20608u);
  if constexpr (TwoRowTiles) load_a16(a_hi[0], 16, 0, 20608u);
  load_a16(a_lo[1], 0, 1, 20608u);
  if constexpr (TwoRowTiles) load_a16(a_hi[1], 16, 1, 20608u);
  wait_vm0_lgkm0_bar();

  constexpr uint32_t WaveStride = static_cast<uint32_t>(2 * RowBlks * 16 * 16);
  constexpr uint32_t UpOff = static_cast<uint32_t>(RowBlks * 16 * 16);
  const uint32_t my_red_off = static_cast<uint32_t>(wave * WaveStride + (lane_k * 4 + lane_n) * 16);

  auto reduce_to_ybuf = [&](int p_in_batch) {
    if (wave < 4 * RowBlks) {
      const int rb = wave >> 2, i_f = wave & 3, r_loc = rb * 16 + i_f * 4 + lane_k;
      uint32_t v16 = 0u;
      if (lane_n < 4 && r_loc < chunk) {
        const int idx_l = lane_k * 4 + lane_n;
        const uint32_t slot = smem_u32 + RedBase + static_cast<uint32_t>((rb * 16 + idx_l) * 16 + i_f * 4);
        float gs[10], us[10];
        #pragma unroll
        for (int w = 0; w < 10; ++w) {
          asm volatile("ds_read_b32 %0, %1 offset:%2" : "=&v"(gs[w]) : "v"(slot), "n"(w * WaveStride));
          asm volatile("ds_read_b32 %0, %1 offset:%2" : "=&v"(us[w]) : "v"(slot), "n"(w * WaveStride + UpOff));
        }
        wait_lgkm0();
        const float gsum = ((gs[0] + gs[1]) + (gs[2] + gs[3])) + ((gs[4] + gs[5]) + (gs[6] + gs[7])) + (gs[8] + gs[9]);
        const float usum = ((us[0] + us[1]) + (us[2] + us[3])) + ((us[4] + us[5]) + (us[6] + us[7])) + (us[8] + us[9]);
        const float g = min(float(bfloat16_t(gsum)), 10.0f);
        const float u = max(-10.0f, min(float(bfloat16_t(usum)), 10.0f));
        const float yv = ((g / (1.0f + expf(-g))) * u) * my_rw;
        v16 = static_cast<uint32_t>(tl::bit_cast<uint16_t>(bfloat16_t(yv)));
      }
      const uint32_t v1 = __shfl_down(v16, 1, 16);
      const uint32_t p0 = v16 | (v1 << 16);
      const uint32_t p1 = __shfl_down(p0, 2, 16);
      if (lane_n == 0 && r_loc < chunk) {
        const uint32_t y_dst = smem_u32 + YBufBase + static_cast<uint32_t>((r_loc * MaxBatch + p_in_batch) * 8);
        LdsVec2 packed{p0, p1};
        asm volatile("ds_write_b64 %0, %1" :: "v"(y_dst), "v"(packed));
      }
    }
  };

  auto flush_ybuf = [&](int batch_p_start, int batch_p) {
    wait_lgkm0_bar();
    constexpr int PShift = TwoRowTiles ? 6 : 7;
    constexpr int PMask  = (1 << PShift) - 1;
    const int total_slots = chunk << PShift;
    for (int idx = tid; idx < total_slots; idx += 640) {
      const int r_loc = idx >> PShift;
      const int pb    = idx & PMask;
      if (pb < batch_p) {
        const uint32_t y_src = smem_u32 + YBufBase + static_cast<uint32_t>((r_loc * MaxBatch + pb) * 8);
        LdsVec2 v4;
        asm volatile("ds_read_b64 %0, %1" : "=&v"(v4) : "v"(y_src));
        wait_lgkm0();
        const int row_off = (expert * capacity + row_base + r_loc) * I;
        const int col_off = (tile_offset + (batch_p_start + pb) * tile_stride) * SubN;
        tl::hcu_buffer_store<unsigned short, 4, false>(
            tl::bit_cast<tl::thread_buffer<unsigned short, 4>>(v4),
            reinterpret_cast<unsigned short*>(Y), row_off + col_off, true, y_limit);
      }
    }
  };

  int stg = 0, p_in_batch = 0, batch_p_start = 0;
  uint32_t p_soff = t_base_b;
  #pragma unroll 1
  for (int p = 0; p < num_tiles; ++p) {
    const uint32_t next_p_soff = __builtin_amdgcn_readfirstlane(p_soff + t_stride_b);
    float32x4 acc_lo{0.f, 0.f, 0.f, 0.f}, acc_hi{0.f, 0.f, 0.f, 0.f};
    static_for<0, 4>([&](auto sub_ic) {
      constexpr int sub = sub_ic.value;
      constexpr int ks = sub & 1;
      if constexpr (sub == 0) issue_soff(p_soff, 0, 1, stg ^ 1);
      else if constexpr (sub == 1) issue_soff(p_soff, 1, 0, stg ^ 1);
      else if constexpr (sub == 2) issue_soff(p_soff, 1, 1, stg ^ 1);
      else if (p + 1 < num_tiles) issue_soff(next_p_soff, 0, 0, stg ^ 1);

      const uint32_t base = smem_u32 + static_cast<uint32_t>(stg * StageBytes) + w_rd_off;
      const auto* av0 = reinterpret_cast<const bf16x4*>(a_lo[ks]);
      const auto* av1 = reinterpret_cast<const bf16x4*>(a_hi[TwoRowTiles ? ks : 0]);
      if constexpr (!TwoRowTiles) {
        LdsVec w8[8];
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki)
          asm volatile("ds_read_b128 %0, %1 offset:%2" : "=&v"(w8[ki]) : "v"(base), "n"(ki * 64));
        wait_lgkm0();
        const auto* wv = reinterpret_cast<const bf16x4*>(w8);
        #pragma unroll
        for (int k = 0; k < 16; ++k)
          acc_lo = __builtin_hcu_mmac_f32_16x16x16_bf16(wv[k], av0[k], acc_lo);
      } else {
        LdsVec w0[4], w1[4];
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki)
          asm volatile("ds_read_b128 %0, %1 offset:%2" : "=&v"(w0[ki]) : "v"(base), "n"(ki * 64));
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki)
          asm volatile("ds_read_b128 %0, %1 offset:%2" : "=&v"(w1[ki]) : "v"(base), "n"((4 + ki) * 64));
        wait_lgkm<4>();
        const auto* wv0 = reinterpret_cast<const bf16x4*>(w0);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          acc_lo = __builtin_hcu_mmac_f32_16x16x16_bf16(wv0[k], av0[k], acc_lo);
          acc_hi = __builtin_hcu_mmac_f32_16x16x16_bf16(wv0[k], av1[k], acc_hi);
        }
        wait_lgkm0();
        const auto* wv1 = reinterpret_cast<const bf16x4*>(w1);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          acc_lo = __builtin_hcu_mmac_f32_16x16x16_bf16(wv1[k], av0[8 + k], acc_lo);
          acc_hi = __builtin_hcu_mmac_f32_16x16x16_bf16(wv1[k], av1[8 + k], acc_hi);
        }
      }
      if constexpr (sub == 0) {
        if (p > 0) {
          reduce_to_ybuf(p_in_batch);
          ++p_in_batch;
          if (p_in_batch == MaxBatch) {
            flush_ybuf(batch_p_start, MaxBatch);
            batch_p_start += MaxBatch;
            p_in_batch = 0;
          }
        }
      }
      if constexpr (sub == 1) {
        if (lane_n < 4) {
          lds_store_f4(smem_u32 + RedBase + my_red_off, acc_lo);
          if constexpr (TwoRowTiles) lds_store_f4(smem_u32 + RedBase + my_red_off + 256u, acc_hi);
        }
        acc_lo = float32x4{0.f, 0.f, 0.f, 0.f};
        acc_hi = float32x4{0.f, 0.f, 0.f, 0.f};
      }
      if constexpr (sub == 3) {
        if (lane_n < 4) {
          lds_store_f4(smem_u32 + RedBase + my_red_off + UpOff, acc_lo);
          if constexpr (TwoRowTiles) lds_store_f4(smem_u32 + RedBase + my_red_off + UpOff + 256u, acc_hi);
        }
      }
      wait_vm0_lgkm0_bar();
      stg ^= 1;
    });
    p_soff = next_p_soff;
  }
  reduce_to_ybuf(p_in_batch);
  ++p_in_batch;
  flush_ybuf(batch_p_start, p_in_batch);
}

// =========================================================================
// Core 2D Down (8 waves = 512 threads, SubN=16, K=768, exact tail guard)
// =========================================================================
template <int GridX, bool TwoRowTiles>
__device__ __forceinline__ void down_n16_8w_2d_body(
    const bfloat16_t* __restrict__ W, const bfloat16_t* __restrict__ X,
    bfloat16_t* __restrict__ Y, void* smem, int groups, int capacity,
    int expert, int row_base, int chunk) {
  constexpr int SubN = 16;
  constexpr int TotalTiles = H / SubN; // 320
  constexpr int MaxPasses = (TotalTiles + GridX - 1) / GridX;
  constexpr int FullPasses = TotalTiles / GridX;
  constexpr bool HasTail = (TotalTiles % GridX) != 0;
  const int bx = static_cast<int>(blockIdx.x);
  const bool do_tail = HasTail ? ((FullPasses * GridX + bx) < TotalTiles) : false;
  if (FullPasses + (do_tail ? 1 : 0) <= 0) return;

  constexpr int StageBytes = 24576;
  constexpr int RowBlks = TwoRowTiles ? 2 : 1;
  constexpr uint32_t RedBase = 49152u;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int lane = tid & 63, lane_n = lane & 15, lane_k = lane >> 4;

  const int32x4_t rw = tl::make_wave_buffer_resource(W + static_cast<int64_t>(expert) * H * I, H * I * 2);
  const int32x4_t x_res = tl::make_wave_buffer_resource(
      X + (static_cast<int64_t>(expert) * capacity + row_base) * I, chunk * I * 2);
  const int y_limit = groups * capacity * H;
  const uint32_t smem_u32 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem));
  char* smem_c = reinterpret_cast<char*>(smem);

  uint32_t w_voff[3], w_lds[3];
  #pragma unroll
  for (int l = 0; l < 3; ++l) {
    const int lid = wave * 3 + l, fv = lid * 64 + lane;
    w_voff[l] = static_cast<uint32_t>(((fv / 96) * I + (fv % 96) * 8) * 2);
    w_lds[l]  = static_cast<uint32_t>(lid * 1024);
  }
  const uint32_t w_rd_off = static_cast<uint32_t>(lane_n * 1536 + wave * 192 + lane_k * 16);

  auto issue_stage = [&](int idx, int stg) {
    const int p = idx / 3, ks = idx % 3;
    char* dst = smem_c + stg * StageBytes;
    const uint32_t soff = __builtin_amdgcn_readfirstlane(
        static_cast<uint32_t>(((p * GridX + bx) * SubN * I + ks * 768) * 2));
    cp_lds<0>(dst + w_lds[0], rw, w_voff[0], soff);
    cp_lds<0>(dst + w_lds[1], rw, w_voff[1], soff);
    cp_lds<0>(dst + w_lds[2], rw, w_voff[2], soff);
  };

  uint32_t a_voff[3];
  #pragma unroll
  for (int l = 0; l < 3; ++l) {
    const int fv = l * 64 + lane;
    a_voff[l] = static_cast<uint32_t>(((fv / 12) * I + (fv % 12) * 8) * 2);
  }
  LdsVec a_lo[3][3], a_hi[TwoRowTiles ? 3 : 1][3];

  auto issue_a16 = [&](char* a_dst, int r_tile_base, int ks) {
    const uint32_t soff = __builtin_amdgcn_readfirstlane(
        static_cast<uint32_t>((r_tile_base * I + ks * 768 + wave * 96) * 2));
    cp_lds<0>(a_dst + 0, x_res, a_voff[0], soff);
    if (r_tile_base + 5 < chunk)  cp_lds<0>(a_dst + 1024, x_res, a_voff[1], soff);
    if (r_tile_base + 10 < chunk) cp_lds<0>(a_dst + 2048, x_res, a_voff[2], soff);
  };
  auto read_a16 = [&](LdsVec (&dst)[3], uint32_t a_rd, int r_tile_base) {
    if (r_tile_base + lane_n < chunk) {
      asm volatile("ds_read_b128 %0, %1 offset:0"   : "=&v"(dst[0]) : "v"(a_rd));
      asm volatile("ds_read_b128 %0, %1 offset:64"  : "=&v"(dst[1]) : "v"(a_rd));
      asm volatile("ds_read_b128 %0, %1 offset:128" : "=&v"(dst[2]) : "v"(a_rd));
      wait_lgkm0();
    } else {
      dst[0] = dst[1] = dst[2] = LdsVec{0, 0, 0, 0};
    }
  };

  if constexpr (!TwoRowTiles) {
    issue_a16(smem_c + wave * 3072, 0, 0);
    issue_a16(smem_c + 24576u + wave * 3072, 0, 1);
    wait_vm0();
    read_a16(a_lo[0], smem_u32 + static_cast<uint32_t>(wave * 3072 + lane_n * 192 + lane_k * 16), 0);
    read_a16(a_lo[1], smem_u32 + 24576u + static_cast<uint32_t>(wave * 3072 + lane_n * 192 + lane_k * 16), 0);
    wait_lgkm0_bar();
    issue_a16(smem_c + 24576u + wave * 3072, 0, 2);
    issue_stage(0, 0);
    wait_vmcnt<3>();
    read_a16(a_lo[2], smem_u32 + 24576u + static_cast<uint32_t>(wave * 3072 + lane_n * 192 + lane_k * 16), 0);
    wait_vm0_lgkm0_bar();
  } else {
    issue_a16(smem_c + wave * 3072, 0, 0);
    issue_a16(smem_c + 24576u + wave * 3072, 16, 0);
    wait_vm0();
    read_a16(a_lo[0], smem_u32 + static_cast<uint32_t>(wave * 3072 + lane_n * 192 + lane_k * 16), 0);
    read_a16(a_hi[0], smem_u32 + 24576u + static_cast<uint32_t>(wave * 3072 + lane_n * 192 + lane_k * 16), 16);
    issue_a16(smem_c + wave * 3072, 0, 1);
    issue_a16(smem_c + 24576u + wave * 3072, 16, 1);
    wait_vm0();
    read_a16(a_lo[1], smem_u32 + static_cast<uint32_t>(wave * 3072 + lane_n * 192 + lane_k * 16), 0);
    read_a16(a_hi[1], smem_u32 + 24576u + static_cast<uint32_t>(wave * 3072 + lane_n * 192 + lane_k * 16), 16);
    wait_lgkm0_bar();
    issue_a16(smem_c + 24576u + wave * 3072, 0, 2);
    issue_stage(0, 0);
    wait_vmcnt<3>();
    read_a16(a_lo[2], smem_u32 + 24576u + static_cast<uint32_t>(wave * 3072 + lane_n * 192 + lane_k * 16), 0);
    issue_a16(smem_c + 24576u + wave * 3072, 16, 2);
    wait_vm0();
    read_a16(a_hi[2], smem_u32 + 24576u + static_cast<uint32_t>(wave * 3072 + lane_n * 192 + lane_k * 16), 16);
    wait_lgkm0_bar();
  }

  constexpr uint32_t WaveStride = static_cast<uint32_t>(RowBlks * 64 * 16);
  const uint32_t my_red = smem_u32 + RedBase + static_cast<uint32_t>(wave * WaveStride + lane * 16);
  LdsVec saved_y[MaxPasses];

  auto reduce_to_reg = [&](LdsVec& dst_reg) {
    if (wave < 4 * RowBlks) {
      const int rb = wave >> 2, i_f = wave & 3, r_loc = rb * 16 + i_f * 4 + lane_k;
      uint32_t v16 = 0u;
      if (r_loc < chunk) {
        const uint32_t slot = smem_u32 + RedBase + static_cast<uint32_t>((rb * 64 + lane) * 16 + i_f * 4);
        float s[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w)
          asm volatile("ds_read_b32 %0, %1 offset:%2" : "=&v"(s[w]) : "v"(slot), "n"(w * WaveStride));
        wait_lgkm0();
        v16 = static_cast<uint32_t>(tl::bit_cast<uint16_t>(bfloat16_t(((s[0]+s[1])+(s[2]+s[3]))+((s[4]+s[5])+(s[6]+s[7])))));
      }
      const uint32_t v1 = __shfl_down(v16, 1, 16), p0 = v16 | (v1 << 16);
      const uint32_t p1 = __shfl_down(p0, 2, 16), p2 = __shfl_down(p0, 4, 16), p3 = __shfl_down(p1, 4, 16);
      dst_reg = LdsVec{p0, p1, p2, p3};
    }
  };

  static_for<0, FullPasses>([&](auto p_ic) {
    constexpr int p = p_ic.value;
    float32x4 acc_lo{0.f, 0.f, 0.f, 0.f}, acc_hi{0.f, 0.f, 0.f, 0.f};
    static_for<0, 3>([&](auto ks_ic) {
      constexpr int ks = ks_ic.value, idx = p * 3 + ks, stg = idx & 1;
      if constexpr (ks < 2) issue_stage(idx + 1, stg ^ 1);
      else if constexpr (p + 1 < FullPasses) issue_stage(idx + 1, stg ^ 1);
      else if (do_tail) issue_stage(idx + 1, stg ^ 1);

      const uint32_t base = smem_u32 + static_cast<uint32_t>(stg * StageBytes) + w_rd_off;
      LdsVec w_reg[3];
      asm volatile("ds_read_b128 %0, %1 offset:0"   : "=&v"(w_reg[0]) : "v"(base));
      asm volatile("ds_read_b128 %0, %1 offset:64"  : "=&v"(w_reg[1]) : "v"(base));
      asm volatile("ds_read_b128 %0, %1 offset:128" : "=&v"(w_reg[2]) : "v"(base));
      wait_lgkm0();
      const auto* wv = reinterpret_cast<const bf16x4*>(w_reg);
      const auto* av0 = reinterpret_cast<const bf16x4*>(a_lo[ks]);
      const auto* av1 = reinterpret_cast<const bf16x4*>(a_hi[TwoRowTiles ? ks : 0]);
      #pragma unroll
      for (int k = 0; k < 6; ++k) {
        acc_lo = __builtin_hcu_mmac_f32_16x16x16_bf16(wv[k], av0[k], acc_lo);
        if constexpr (TwoRowTiles) acc_hi = __builtin_hcu_mmac_f32_16x16x16_bf16(wv[k], av1[k], acc_hi);
      }
      if constexpr (p > 0 && ks == 0) reduce_to_reg(saved_y[p > 0 ? p - 1 : 0]);
      if constexpr (ks == 2) {
        lds_store_f4(my_red, acc_lo);
        if constexpr (TwoRowTiles) lds_store_f4(my_red + 1024u, acc_hi);
      }
      wait_vm0_lgkm0_bar();
    });
  });

  if constexpr (HasTail) {
    if (do_tail) {
      constexpr int p = FullPasses;
      float32x4 acc_lo{0.f, 0.f, 0.f, 0.f}, acc_hi{0.f, 0.f, 0.f, 0.f};
      static_for<0, 3>([&](auto ks_ic) {
        constexpr int ks = ks_ic.value, idx = p * 3 + ks, stg = idx & 1;
        if constexpr (ks < 2) issue_stage(idx + 1, stg ^ 1);
        const uint32_t base = smem_u32 + static_cast<uint32_t>(stg * StageBytes) + w_rd_off;
        LdsVec w_reg[3];
        asm volatile("ds_read_b128 %0, %1 offset:0"   : "=&v"(w_reg[0]) : "v"(base));
        asm volatile("ds_read_b128 %0, %1 offset:64"  : "=&v"(w_reg[1]) : "v"(base));
        asm volatile("ds_read_b128 %0, %1 offset:128" : "=&v"(w_reg[2]) : "v"(base));
        wait_lgkm0();
        const auto* wv = reinterpret_cast<const bf16x4*>(w_reg);
        const auto* av0 = reinterpret_cast<const bf16x4*>(a_lo[ks]);
        const auto* av1 = reinterpret_cast<const bf16x4*>(a_hi[TwoRowTiles ? ks : 0]);
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
          acc_lo = __builtin_hcu_mmac_f32_16x16x16_bf16(wv[k], av0[k], acc_lo);
          if constexpr (TwoRowTiles) acc_hi = __builtin_hcu_mmac_f32_16x16x16_bf16(wv[k], av1[k], acc_hi);
        }
        if constexpr (p > 0 && ks == 0) reduce_to_reg(saved_y[p - 1]);
        if constexpr (ks == 2) {
          lds_store_f4(my_red, acc_lo);
          if constexpr (TwoRowTiles) lds_store_f4(my_red + 1024u, acc_hi);
        }
        wait_vm0_lgkm0_bar();
      });
      reduce_to_reg(saved_y[FullPasses]);
    } else {
      reduce_to_reg(saved_y[FullPasses - 1]);
    }
  } else {
    reduce_to_reg(saved_y[FullPasses - 1]);
  }

  if (wave < 4 * RowBlks && (lane_n & 7) == 0) {
    const int rb = wave >> 2, i_f = wave & 3, r_loc = rb * 16 + i_f * 4 + lane_k;
    if (r_loc < chunk) {
      const int row_off = (expert * capacity + row_base + r_loc) * H;
      static_for<0, FullPasses>([&](auto p_ic) {
        constexpr int p = p_ic.value;
        tl::hcu_buffer_store<unsigned short, 8, false>(
            tl::bit_cast<tl::thread_buffer<unsigned short, 8>>(saved_y[p]),
            reinterpret_cast<unsigned short*>(Y), row_off + (p * GridX + bx) * SubN + lane_n, true, y_limit);
      });
      if constexpr (HasTail) {
        if (do_tail) {
          tl::hcu_buffer_store<unsigned short, 8, false>(
              tl::bit_cast<tl::thread_buffer<unsigned short, 8>>(saved_y[FullPasses]),
              reinterpret_cast<unsigned short*>(Y), row_off + (FullPasses * GridX + bx) * SubN + lane_n, true, y_limit);
        }
      }
    }
  }
}

// =========================================================================
// Down inside a 10-wave CTA (GLC=1 coherent L2-hot Inter for fused 1-kernel)
// =========================================================================
template <int BatchP, bool TwoRowTiles>
__device__ __forceinline__ void down_n16_in_10w_run(
    const bfloat16_t* __restrict__ W, const bfloat16_t* __restrict__ X,
    bfloat16_t* __restrict__ Y, void* smem, int groups, int capacity,
    int expert, int row_base, int chunk,
    int tile_offset, int tile_stride, int num_tiles) {
  if (num_tiles <= 0) return;
  constexpr int SubN = 16;
  constexpr int StageBytes = 24576;
  constexpr int RowBlks = TwoRowTiles ? 2 : 1;
  constexpr uint32_t RedBase = 49152u;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const bool active = (wave < 8);
  const int lane = tid & 63, lane_n = lane & 15, lane_k = lane >> 4;

  const int32x4_t rw = tl::make_wave_buffer_resource(W + static_cast<int64_t>(expert) * H * I, H * I * 2);
  const int32x4_t x_res = tl::make_wave_buffer_resource(
      X + (static_cast<int64_t>(expert) * capacity + row_base) * I, chunk * I * 2);
  const int y_limit = groups * capacity * H;
  const uint32_t smem_u32 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem));
  char* smem_c = reinterpret_cast<char*>(smem);

  uint32_t w_voff[3], w_lds[3];
  #pragma unroll
  for (int l = 0; l < 3; ++l) {
    const int lid = (wave & 7) * 3 + l, fv = lid * 64 + lane;
    w_voff[l] = static_cast<uint32_t>(((fv / 96) * I + (fv % 96) * 8) * 2);
    w_lds[l]  = static_cast<uint32_t>(lid * 1024);
  }
  const uint32_t w_rd_off = static_cast<uint32_t>(lane_n * 1536 + (wave & 7) * 192 + lane_k * 16);

  const uint32_t t_base_b   = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tile_offset * SubN * I * 2));
  const uint32_t t_stride_b = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tile_stride * SubN * I * 2));
  auto issue_p_ks = [&](int p, int ks, int stg) {
    if (active) {
      char* dst = smem_c + stg * StageBytes;
      const uint32_t soff = __builtin_amdgcn_readfirstlane(
          t_base_b + static_cast<uint32_t>(p) * t_stride_b + static_cast<uint32_t>(ks * 768 * 2));
      cp_lds<0>(dst + w_lds[0], rw, w_voff[0], soff);
      cp_lds<0>(dst + w_lds[1], rw, w_voff[1], soff);
      cp_lds<0>(dst + w_lds[2], rw, w_voff[2], soff);
    }
  };

  uint32_t a_voff[3];
  #pragma unroll
  for (int l = 0; l < 3; ++l) {
    const int fv = l * 64 + lane;
    a_voff[l] = static_cast<uint32_t>(((fv / 12) * I + (fv % 12) * 8) * 2);
  }
  LdsVec a_lo[3][3], a_hi[TwoRowTiles ? 3 : 1][3];

  auto issue_a16 = [&](char* a_dst, int r_tile_base, int ks) {
    if (active) {
      const uint32_t soff = __builtin_amdgcn_readfirstlane(
          static_cast<uint32_t>((r_tile_base * I + ks * 768 + wave * 96) * 2));
      cp_lds<1>(a_dst + 0, x_res, a_voff[0], soff);
      if (r_tile_base + 5 < chunk)  cp_lds<1>(a_dst + 1024, x_res, a_voff[1], soff);
      if (r_tile_base + 10 < chunk) cp_lds<1>(a_dst + 2048, x_res, a_voff[2], soff);
    }
  };
  auto read_a16 = [&](LdsVec (&dst)[3], uint32_t a_rd, int r_tile_base) {
    if (active && r_tile_base + lane_n < chunk) {
      asm volatile("ds_read_b128 %0, %1 offset:0"   : "=&v"(dst[0]) : "v"(a_rd));
      asm volatile("ds_read_b128 %0, %1 offset:64"  : "=&v"(dst[1]) : "v"(a_rd));
      asm volatile("ds_read_b128 %0, %1 offset:128" : "=&v"(dst[2]) : "v"(a_rd));
      wait_lgkm0();
    } else {
      dst[0] = dst[1] = dst[2] = LdsVec{0, 0, 0, 0};
    }
  };

  if constexpr (!TwoRowTiles) {
    issue_a16(smem_c + (wave & 7) * 3072, 0, 0);
    issue_a16(smem_c + 24576u + (wave & 7) * 3072, 0, 1);
    wait_vm0();
    read_a16(a_lo[0], smem_u32 + static_cast<uint32_t>((wave & 7) * 3072 + lane_n * 192 + lane_k * 16), 0);
    read_a16(a_lo[1], smem_u32 + 24576u + static_cast<uint32_t>((wave & 7) * 3072 + lane_n * 192 + lane_k * 16), 0);
    wait_lgkm0_bar();
    issue_a16(smem_c + 24576u + (wave & 7) * 3072, 0, 2);
    issue_p_ks(0, 0, 0);
    if (active) wait_vmcnt<3>();
    read_a16(a_lo[2], smem_u32 + 24576u + static_cast<uint32_t>((wave & 7) * 3072 + lane_n * 192 + lane_k * 16), 0);
    wait_vm0_lgkm0_bar();
  } else {
    issue_a16(smem_c + (wave & 7) * 3072, 0, 0);
    issue_a16(smem_c + 24576u + (wave & 7) * 3072, 16, 0);
    wait_vm0();
    read_a16(a_lo[0], smem_u32 + static_cast<uint32_t>((wave & 7) * 3072 + lane_n * 192 + lane_k * 16), 0);
    read_a16(a_hi[0], smem_u32 + 24576u + static_cast<uint32_t>((wave & 7) * 3072 + lane_n * 192 + lane_k * 16), 16);
    issue_a16(smem_c + (wave & 7) * 3072, 0, 1);
    issue_a16(smem_c + 24576u + (wave & 7) * 3072, 16, 1);
    wait_vm0();
    read_a16(a_lo[1], smem_u32 + static_cast<uint32_t>((wave & 7) * 3072 + lane_n * 192 + lane_k * 16), 0);
    read_a16(a_hi[1], smem_u32 + 24576u + static_cast<uint32_t>((wave & 7) * 3072 + lane_n * 192 + lane_k * 16), 16);
    wait_lgkm0_bar();
    issue_a16(smem_c + 24576u + (wave & 7) * 3072, 0, 2);
    issue_p_ks(0, 0, 0);
    if (active) wait_vmcnt<3>();
    read_a16(a_lo[2], smem_u32 + 24576u + static_cast<uint32_t>((wave & 7) * 3072 + lane_n * 192 + lane_k * 16), 0);
    issue_a16(smem_c + 24576u + (wave & 7) * 3072, 16, 2);
    wait_vm0();
    read_a16(a_hi[2], smem_u32 + 24576u + static_cast<uint32_t>((wave & 7) * 3072 + lane_n * 192 + lane_k * 16), 16);
    wait_lgkm0_bar();
  }

  constexpr uint32_t WaveStride = static_cast<uint32_t>(RowBlks * 64 * 16);
  const uint32_t my_red = smem_u32 + RedBase + static_cast<uint32_t>((wave & 7) * WaveStride + lane * 16);
  auto reduce_to_reg = [&](LdsVec& dst_reg) {
    if (wave < 4 * RowBlks) {
      const int rb = wave >> 2, i_f = wave & 3, r_loc = rb * 16 + i_f * 4 + lane_k;
      uint32_t v16 = 0u;
      if (r_loc < chunk) {
        const uint32_t slot = smem_u32 + RedBase + static_cast<uint32_t>((rb * 64 + lane) * 16 + i_f * 4);
        float s[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w)
          asm volatile("ds_read_b32 %0, %1 offset:%2" : "=&v"(s[w]) : "v"(slot), "n"(w * WaveStride));
        wait_lgkm0();
        v16 = static_cast<uint32_t>(tl::bit_cast<uint16_t>(bfloat16_t(((s[0]+s[1])+(s[2]+s[3]))+((s[4]+s[5])+(s[6]+s[7])))));
      }
      const uint32_t v1 = __shfl_down(v16, 1, 16), p0 = v16 | (v1 << 16);
      const uint32_t p1 = __shfl_down(p0, 2, 16), p2 = __shfl_down(p0, 4, 16), p3 = __shfl_down(p1, 4, 16);
      dst_reg = LdsVec{p0, p1, p2, p3};
    }
  };

  int stg = 0;
  for (int b_off = 0; b_off < num_tiles; b_off += BatchP) {
    const int rem_t = num_tiles - b_off;
    const int cur_n = (rem_t < BatchP) ? rem_t : BatchP;
    LdsVec saved_y[BatchP];
    static_for<0, BatchP>([&](auto p_ic) {
      constexpr int p = p_ic.value;
      if (p < cur_n) {
        float32x4 acc_lo{0.f, 0.f, 0.f, 0.f}, acc_hi{0.f, 0.f, 0.f, 0.f};
        const int p_glob = b_off + p;
        static_for<0, 3>([&](auto ks_ic) {
          constexpr int ks = ks_ic.value;
          if constexpr (ks < 2) issue_p_ks(p_glob, ks + 1, stg ^ 1);
          else if (p_glob + 1 < num_tiles) issue_p_ks(p_glob + 1, 0, stg ^ 1);
          if (active) {
            const uint32_t base = smem_u32 + static_cast<uint32_t>(stg * StageBytes) + w_rd_off;
            LdsVec w_reg[3];
            asm volatile("ds_read_b128 %0, %1 offset:0"   : "=&v"(w_reg[0]) : "v"(base));
            asm volatile("ds_read_b128 %0, %1 offset:64"  : "=&v"(w_reg[1]) : "v"(base));
            asm volatile("ds_read_b128 %0, %1 offset:128" : "=&v"(w_reg[2]) : "v"(base));
            wait_lgkm0();
            const auto* wv = reinterpret_cast<const bf16x4*>(w_reg);
            const auto* av0 = reinterpret_cast<const bf16x4*>(a_lo[ks]);
            const auto* av1 = reinterpret_cast<const bf16x4*>(a_hi[TwoRowTiles ? ks : 0]);
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
              acc_lo = __builtin_hcu_mmac_f32_16x16x16_bf16(wv[k], av0[k], acc_lo);
              if constexpr (TwoRowTiles) acc_hi = __builtin_hcu_mmac_f32_16x16x16_bf16(wv[k], av1[k], acc_hi);
            }
            if constexpr (p > 0 && ks == 0) reduce_to_reg(saved_y[p > 0 ? p - 1 : 0]);
            if constexpr (ks == 2) {
              lds_store_f4(my_red, acc_lo);
              if constexpr (TwoRowTiles) lds_store_f4(my_red + 1024u, acc_hi);
            }
          }
          wait_vm0_lgkm0_bar();
          stg ^= 1;
        });
      }
    });
    LdsVec last_y;
    reduce_to_reg(last_y);
    if (wave < 4 * RowBlks && (lane_n & 7) == 0) {
      const int rb = wave >> 2, i_f = wave & 3, r_loc = rb * 16 + i_f * 4 + lane_k;
      if (r_loc < chunk) {
        const int row_off = (expert * capacity + row_base + r_loc) * H;
        static_for<0, BatchP>([&](auto p_ic) {
          constexpr int p = p_ic.value;
          if (p + 1 < cur_n) {
            const int col = (tile_offset + (b_off + p) * tile_stride) * SubN + lane_n;
            tl::hcu_buffer_store<unsigned short, 8, false>(
                tl::bit_cast<tl::thread_buffer<unsigned short, 8>>(saved_y[p]),
                reinterpret_cast<unsigned short*>(Y), row_off + col, true, y_limit);
          }
        });
        const int last_col = (tile_offset + (b_off + cur_n - 1) * tile_stride) * SubN + lane_n;
        tl::hcu_buffer_store<unsigned short, 8, false>(
            tl::bit_cast<tl::thread_buffer<unsigned short, 8>>(last_y),
            reinterpret_cast<unsigned short*>(Y), row_off + last_col, true, y_limit);
      }
    }
  }
}

}  // namespace v41_masked_wide_k

// =========================================================================
// Public Entry Points
// =========================================================================
template <int GridX>
__device__ __forceinline__ void v41_masked_wide_gate_2d(
    const int* __restrict__ Counts, const float* __restrict__ Route,
    const bfloat16_t* __restrict__ W, const bfloat16_t* __restrict__ X,
    bfloat16_t* __restrict__ Y, void* smem, int groups, int capacity) {
  using namespace v41_masked_wide_k;
  const int e = static_cast<int>(blockIdx.y);
  const int valid = Counts[e];
  if (valid <= 0) return;
  const int bx = static_cast<int>(blockIdx.x);
  const int num_tiles = __builtin_amdgcn_readfirstlane((I / 4 - bx + GridX - 1) / GridX);
  if (valid <= 16) {
    gate_sep4_10w_run<false>(Route, W, X, Y, smem, groups, capacity, e, 0, valid, bx, GridX, num_tiles);
  } else {
    for (int rb = 0; rb < valid; rb += 32) {
      const int rem = valid - rb, chunk = (rem < 32) ? rem : 32;
      gate_sep4_10w_run<true>(Route, W, X, Y, smem, groups, capacity, e, rb, chunk, bx, GridX, num_tiles);
      if (rb + 32 < valid) wait_vm0_lgkm0_bar();
    }
  }
}

__device__ __forceinline__ void v41_masked_wide_gate_pool80(
    const int* __restrict__ Counts, const float* __restrict__ Route,
    const bfloat16_t* __restrict__ W, const bfloat16_t* __restrict__ X,
    bfloat16_t* __restrict__ Y, void* smem, int groups, int capacity) {
  using namespace v41_masked_wide_k;
  constexpr int TotalCTAs = 80;
  constexpr int TotalTiles = I / 4; // 576
  constexpr int HeavyWeight = 108;
  constexpr int HpGate = 14;
  int nH = 0, nL = 0;
  for (int e = 0; e < groups; ++e) {
    const int v = Counts[e];
    if (v > 16) ++nH;
    else if (v > 0) ++nL;
  }
  if (nH + nL == 0) return;
  int cH = 0, cL = 0;
  if (nH == 0) cL = TotalCTAs;
  else if (nL == 0) cH = TotalCTAs;
  else {
    const int wH = nH * HeavyWeight, wL = nL * 100;
    cH = (wH * TotalCTAs + ((wH + wL) >> 1)) / (wH + wL);
    if (cH < nH) cH = nH;
    if (cH > TotalCTAs - nL) cH = TotalCTAs - nL;
    cL = TotalCTAs - cH;
  }
  const int bx = static_cast<int>(blockIdx.x);
  const bool in_H = (bx < cH);
  const int p_bx   = __builtin_amdgcn_readfirstlane(in_H ? bx : (bx - cH));
  const int C_pool = __builtin_amdgcn_readfirstlane(in_H ? cH : cL);
  const int nP     = __builtin_amdgcn_readfirstlane(in_H ? nH : nL);
  if (nP <= 0 || C_pool <= 0) return;

  const int k = __builtin_amdgcn_readfirstlane(C_pool / nP);
  const int h = __builtin_amdgcn_readfirstlane(C_pool % nP);
  const bool is_helper = (h > 0 && p_bx >= k * nP);

  const int N = nP * TotalTiles;
  const int q = N / C_pool;
  int rem_total = 0;
  if (h > 0) {
    int h_target = q - HpGate;
    if (h_target < 0) h_target = 0;
    rem_total = h * h_target;
    const int max_ded_total = k * nP * (q + 1);
    if (N - rem_total > max_ded_total) rem_total = N - max_ded_total;
  }
  const int rem_base  = __builtin_amdgcn_readfirstlane(rem_total / nP);
  const int rem_extra = __builtin_amdgcn_readfirstlane(rem_total % nP);

  int ded_target_j = -1, ded_local_bx = 0, r_start = 0, r_end = 0;
  if (!is_helper) {
    ded_target_j = __builtin_amdgcn_readfirstlane(p_bx / k);
    ded_local_bx = __builtin_amdgcn_readfirstlane(p_bx % k);
  } else {
    if (rem_total <= 0) return;
    const int hb = p_bx - k * nP;
    const int base_r = rem_total / h, extra_r = rem_total % h;
    r_start = __builtin_amdgcn_readfirstlane(hb * base_r + (hb < extra_r ? hb : extra_r));
    r_end   = __builtin_amdgcn_readfirstlane(r_start + base_r + (hb < extra_r ? 1 : 0));
    if (r_start >= r_end) return;
  }

  int j = 0, rem_prefix = 0;
  bool first = true;
  for (int e = 0; e < groups; ++e) {
    const int v = Counts[e];
    if (v <= 0 || ((v > 16) != in_H)) continue;
    const int rem_j = rem_base + (j < rem_extra ? 1 : 0);
    const int M_ded = TotalTiles - rem_j;
    int t_off = 0, t_stride = 1, t_cnt = 0;
    if (!is_helper) {
      if (j == ded_target_j) {
        t_off = ded_local_bx; t_stride = k;
        t_cnt = (M_ded > ded_local_bx) ? ((M_ded - ded_local_bx + k - 1) / k) : 0;
      }
    } else {
      const int e_lo = rem_prefix, e_hi = rem_prefix + rem_j;
      const int seg_lo = (r_start > e_lo) ? r_start : e_lo;
      const int seg_hi = (r_end   < e_hi) ? r_end   : e_hi;
      if (seg_lo < seg_hi) { t_off = M_ded + (seg_lo - e_lo); t_stride = 1; t_cnt = seg_hi - seg_lo; }
    }
    rem_prefix += rem_j;
    ++j;
    if (t_cnt > 0) {
      if (!first) wait_vm0_lgkm0_bar();
      first = false;
      const int ue = __builtin_amdgcn_readfirstlane(e), uv = __builtin_amdgcn_readfirstlane(v);
      const int uo = __builtin_amdgcn_readfirstlane(t_off), us = __builtin_amdgcn_readfirstlane(t_stride), uc = __builtin_amdgcn_readfirstlane(t_cnt);
      if (uv <= 16) {
        gate_sep4_10w_run<false>(Route, W, X, Y, smem, groups, capacity, ue, 0, uv, uo, us, uc);
      } else {
        for (int rb = 0; rb < uv; rb += 32) {
          const int rem = uv - rb, chunk = (rem < 32) ? rem : 32;
          gate_sep4_10w_run<true>(Route, W, X, Y, smem, groups, capacity, ue, rb, chunk, uo, us, uc);
          if (rb + 32 < uv) wait_vm0_lgkm0_bar();
        }
      }
      if (!is_helper) return;
    }
  }
}

template <int GridX>
__device__ __forceinline__ void v41_masked_wide_down_2d(
    const int* __restrict__ Counts, const bfloat16_t* __restrict__ W,
    const bfloat16_t* __restrict__ X, bfloat16_t* __restrict__ Y,
    void* smem, int groups, int capacity) {
  using namespace v41_masked_wide_k;
  const int e = static_cast<int>(blockIdx.y);
  const int valid = Counts[e];
  if (valid <= 0) return;
  if (valid <= 16) {
    down_n16_8w_2d_body<GridX, false>(W, X, Y, smem, groups, capacity, e, 0, valid);
  } else {
    for (int rb = 0; rb < valid; rb += 32) {
      const int rem = valid - rb, chunk = (rem < 32) ? rem : 32;
      down_n16_8w_2d_body<GridX, true>(W, X, Y, smem, groups, capacity, e, rb, chunk);
      if (rb + 32 < valid) wait_vm0_lgkm0_bar();
    }
  }
}

__device__ __forceinline__ void v41_masked_fused_80(
    const int* __restrict__ Counts, const float* __restrict__ Route,
    const bfloat16_t* __restrict__ Wgu, const bfloat16_t* __restrict__ Wd,
    const bfloat16_t* __restrict__ X, bfloat16_t* __restrict__ Inter,
    bfloat16_t* __restrict__ Out, int* __restrict__ Sync,
    void* smem, int groups, int capacity) {
  using namespace v41_masked_wide_k;
  constexpr int TotalCTAs = 80;
  constexpr int HeavyWeight = 108;
  constexpr int DownBatchP = 16;

  int nH = 0, nL = 0;
  for (int e = 0; e < groups; ++e) {
    const int v = Counts[e];
    if (v > 16) ++nH;
    else if (v > 0) ++nL;
  }
  if (nH + nL == 0) return;

  int cH = 0, cL = 0;
  if (nH == 0) cL = TotalCTAs;
  else if (nL == 0) cH = TotalCTAs;
  else {
    const int wH = nH * HeavyWeight, wL = nL * 100;
    cH = (wH * TotalCTAs + ((wH + wL) >> 1)) / (wH + wL);
    if (cH < nH) cH = nH;
    if (cH > TotalCTAs - nL) cH = TotalCTAs - nL;
    cL = TotalCTAs - cH;
  }

  const int bx = static_cast<int>(blockIdx.x);
  const bool in_H = (bx < cH);
  const int p_bx   = __builtin_amdgcn_readfirstlane(in_H ? bx : (bx - cH));
  const int C_pool = __builtin_amdgcn_readfirstlane(in_H ? cH : cL);
  const int nP     = __builtin_amdgcn_readfirstlane(in_H ? nH : nL);
  if (nP <= 0 || C_pool <= 0) return;

  const int k = __builtin_amdgcn_readfirstlane(C_pool / nP);
  const int h = __builtin_amdgcn_readfirstlane(C_pool % nP);
  const bool is_helper = (h > 0 && p_bx >= k * nP);

  int sync_slot = 7;
  int sync_need = C_pool;
  if (in_H) {
    if (h == 0 && nH <= 7) { sync_slot = p_bx / k; sync_need = k; }
    else { sync_slot = 0; sync_need = cH; }
  } else {
    if (h == 0 && nH == 0 && nL <= 7) { sync_slot = p_bx / k; sync_need = k; }
    else { sync_slot = 7; sync_need = cL; }
  }
  sync_slot = __builtin_amdgcn_readfirstlane(sync_slot);
  sync_need = __builtin_amdgcn_readfirstlane(sync_need);

  auto run_pool_stage = [&](int TotalTiles, auto&& fn) {
    int T_ded = 0, rem_per_e = 0, r_start = 0, r_end = 0;
    int ded_target_j = -1, ded_local_bx = 0, ded_num_t = 0;
    if (!is_helper) {
      ded_target_j = __builtin_amdgcn_readfirstlane(p_bx / k);
      ded_local_bx = __builtin_amdgcn_readfirstlane(p_bx % k);
      if (h == 0) ded_num_t = __builtin_amdgcn_readfirstlane((TotalTiles - ded_local_bx + k - 1) / k);
      else {
        T_ded = (nP * TotalTiles + C_pool - 1) / C_pool;
        if (k * T_ded > TotalTiles) T_ded = TotalTiles / k;
        ded_num_t = __builtin_amdgcn_readfirstlane(T_ded);
      }
    } else {
      T_ded = (nP * TotalTiles + C_pool - 1) / C_pool;
      if (k * T_ded > TotalTiles) T_ded = TotalTiles / k;
      rem_per_e = __builtin_amdgcn_readfirstlane(TotalTiles - k * T_ded);
      if (rem_per_e <= 0) return;
      const int hb = p_bx - k * nP;
      const int total_rem = nP * rem_per_e;
      const int base_r = total_rem / h, extra_r = total_rem % h;
      r_start = __builtin_amdgcn_readfirstlane(hb * base_r + (hb < extra_r ? hb : extra_r));
      r_end   = __builtin_amdgcn_readfirstlane(r_start + base_r + (hb < extra_r ? 1 : 0));
      if (r_start >= r_end) return;
    }

    int j = 0;
    bool first = true;
    for (int e = 0; e < groups; ++e) {
      const int v = Counts[e];
      if (v <= 0 || ((v > 16) != in_H)) continue;
      int t_off = 0, t_stride = 1, t_cnt = 0;
      if (!is_helper) {
        if (j == ded_target_j) { t_off = ded_local_bx; t_stride = k; t_cnt = ded_num_t; }
      } else {
        const int e_lo = j * rem_per_e, e_hi = e_lo + rem_per_e;
        const int seg_lo = (r_start > e_lo) ? r_start : e_lo;
        const int seg_hi = (r_end   < e_hi) ? r_end   : e_hi;
        if (seg_lo < seg_hi) { t_off = k * T_ded + (seg_lo - e_lo); t_stride = 1; t_cnt = seg_hi - seg_lo; }
      }
      ++j;
      if (t_cnt > 0) {
        fn(__builtin_amdgcn_readfirstlane(e), __builtin_amdgcn_readfirstlane(v),
           __builtin_amdgcn_readfirstlane(t_off), __builtin_amdgcn_readfirstlane(t_stride),
           __builtin_amdgcn_readfirstlane(t_cnt), first);
        first = false;
        if (!is_helper) return;
      }
    }
  };

  run_pool_stage(I / 4, [&](int e, int valid, int t_off, int t_stride, int t_cnt, bool first) {
    if (!first) wait_vm0_lgkm0_bar();
    if (valid <= 16) {
      gate_sep4_10w_run<false>(Route, Wgu, X, Inter, smem, groups, capacity, e, 0, valid, t_off, t_stride, t_cnt);
    } else {
      for (int rb = 0; rb < valid; rb += 32) {
        const int rem = valid - rb, chunk = (rem < 32) ? rem : 32;
        gate_sep4_10w_run<true>(Route, Wgu, X, Inter, smem, groups, capacity, e, rb, chunk, t_off, t_stride, t_cnt);
        if (rb + 32 < valid) wait_vm0_lgkm0_bar();
      }
    }
  });

  wait_vm0_lgkm0_bar();
  if (threadIdx.x == 0) {
    __threadfence();
    __hip_atomic_fetch_add(&Sync[sync_slot], 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    while (__hip_atomic_load(&Sync[sync_slot], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < sync_need) {}
  }
  wait_lgkm0_bar();

  run_pool_stage(H / 16, [&](int e, int valid, int t_off, int t_stride, int t_cnt, bool first) {
    if (!first) wait_vm0_lgkm0_bar();
    if (valid <= 16) {
      down_n16_in_10w_run<DownBatchP, false>(Wd, Inter, Out, smem, groups, capacity, e, 0, valid, t_off, t_stride, t_cnt);
    } else {
      for (int rb = 0; rb < valid; rb += 32) {
        const int rem = valid - rb, chunk = (rem < 32) ? rem : 32;
        down_n16_in_10w_run<DownBatchP, true>(Wd, Inter, Out, smem, groups, capacity, e, rb, chunk, t_off, t_stride, t_cnt);
        if (rb + 32 < valid) wait_vm0_lgkm0_bar();
      }
    }
  });

  wait_vm0_lgkm0_bar();
  if (threadIdx.x == 0) {
    const int prev = __hip_atomic_fetch_add(&Sync[sync_slot + 8], 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    if (prev == sync_need - 1) {
      __hip_atomic_store(&Sync[sync_slot], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(&Sync[sync_slot + 8], 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}
