"""Local routed experts for DeepSeek V4.1 Flash, EP8, BF16 NT on Hygon HCU."""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import gcd
from typing import Sequence

import tilelang
import tilelang.language as T
import torch
from tilelang.hcu import language as TH

HIDDEN = 5120
INTERMEDIATE = 2304
EXPERTS = 384
EP_SIZE = 8
LOCAL_EXPERTS = EXPERTS // EP_SIZE
CONTIGUOUS_ALIGNMENT = 256
SWIGLU_LIMIT = 10.0
GFX936_MAX_ILP_FLAG = "-mllvm=-amdgpu-enable-max-ilp-scheduling-strategy"


@dataclass(frozen=True)
class Tile:
    m: int
    n: int
    k: int
    threads: int
    stages: int = 1
    k_pack: int = 2
    direct_lds: bool = False
    trans_c: bool = False
    rebase_weights: bool = False
    register_stages: int | None = None
    wave_split: bool = False
    m_first: bool = False
    aligned_rows: bool = False
    lds_output: bool = False
    cache_gate_a: bool = False
    direct_a_regs: bool = False
    cta_swizzle: int = 0
    gate_full_store: bool = False
    masked_down_wave: bool = False
    contiguous_down_wave: bool = False
    wave_skip_empty: bool = False
    masked_decode_gemv: bool = False
    masked_gate_adaptive: bool = False
    masked_down_adaptive: bool = False
    # 0: forward, 1: reverse, 2: short rotation, 3: full rotation, 4: mixed direction.
    k_order: int = 0
    adaptive_down_ilp: bool = False
    transpose_adaptive_down: bool = False
    gate_ilp: bool = False
    down_expert_stride: int = 1
    down_k_stride: int = 1
    gate_expert_stride: int = 1
    gate_k_stride: int = 1
    contiguous_decode_gemv: bool = False
    masked_gate_e15_pipeline: bool = False
    masked_e11_pipeline: bool = False
    masked_e8_gate_pipeline: bool = False
    masked_e8_down_pipeline: bool = False
    masked_e6_pipeline: bool = False
    masked_wide_k_pipeline: bool = False


MASKED_DOWN_256_GENERIC = Tile(
    256, 256, 32, 1024, stages=2, direct_lds=True, trans_c=True,
    rebase_weights=True, m_first=True, aligned_rows=True,
)
MASKED_DOWN_GENERIC = {
    64: Tile(64, 256, 64, 256, trans_c=True, rebase_weights=True, m_first=True, aligned_rows=True),
    96: Tile(64, 128, 64, 256),
    128: Tile(128, 128, 64, 512, trans_c=True, rebase_weights=True,
              m_first=True, aligned_rows=True, lds_output=True),
    192: Tile(192, 256, 32, 512, trans_c=True, rebase_weights=True, m_first=True, aligned_rows=True),
    256: MASKED_DOWN_256_GENERIC,
}
MASKED_DOWN_WAVE = {
    rows: Tile(rows, 256, 64, 2 * rows + 128, stages=2,
               m_first=True, aligned_rows=True, masked_down_wave=True)
    for rows in MASKED_DOWN_GENERIC
}
MASKED_DOWN_256_WAVE = MASKED_DOWN_WAVE[256]
MASKED_DOWN_WAVE_TAIL_SKIP = {
    rows: replace(tile, wave_skip_empty=True) for rows, tile in MASKED_DOWN_WAVE.items()
}
CONTIGUOUS_DOWN_WAVE = {
    rows: Tile(rows, 256, 64, 2 * rows + 128, stages=2, contiguous_down_wave=True)
    for rows in (128, 256)
}
CONTIGUOUS_LARGE_GATE = Tile(
    256, 128, 32, 512, stages=2, direct_lds=True, trans_c=True,
    rebase_weights=True, cache_gate_a=True,
)
MASKED_DECODE_GATE = Tile(1, 8, 512, 512, masked_decode_gemv=True)
MASKED_DECODE_DOWN = Tile(1, 2, 256, 128, masked_decode_gemv=True)
CONTIGUOUS_DECODE_GATE = Tile(1, 8, 512, 512, contiguous_decode_gemv=True)
CONTIGUOUS_DECODE_DOWN = Tile(1, 2, 256, 128, contiguous_decode_gemv=True)
MASKED_GATE_ADAPTIVE = {
    32: Tile(32, 32, 256, 128, masked_gate_adaptive=True),
    64: Tile(64, 32, 256, 256, masked_gate_adaptive=True),
    256: Tile(256, 128, 64, 512, masked_gate_adaptive=True),
}
MASKED_GATE_C16_COMBINED = Tile(16, 16, 512, 128, masked_gate_adaptive=True, k_order=1, gate_ilp=True)
MASKED_GATE_C32_WIDE_K = Tile(32, 16, 512, 128, masked_gate_adaptive=True)
MASKED_DOWN_ADAPTIVE = {
    16: Tile(16, 64, 256, 128, masked_down_adaptive=True),
    32: Tile(32, 64, 256, 128, masked_down_adaptive=True),
    64: Tile(64, 128, 128, 256, masked_down_adaptive=True),
}

MASKED_DOWN_C32_N32 = Tile(32, 32, 256, 128, masked_down_adaptive=True)
MASKED_GATE_E15_FALLBACK = Tile(
    64, 32, 256, 256, cache_gate_a=True, gate_full_store=True,
    k_order=1, gate_ilp=True, trans_c=True, rebase_weights=True, m_first=True,
    aligned_rows=True,
)
MASKED_GATE_E15_PIPELINE = replace(MASKED_GATE_E15_FALLBACK, masked_gate_e15_pipeline=True)
MASKED_C64_E15_TILES = (
    MASKED_GATE_E15_PIPELINE,
    replace(MASKED_DOWN_ADAPTIVE[64], adaptive_down_ilp=True,
            down_expert_stride=2, down_k_stride=7),
)
MASKED_C64_E19_TILES = (
    replace(MASKED_GATE_ADAPTIVE[64], k_order=1, gate_expert_stride=13, gate_k_stride=17),
    replace(MASKED_DOWN_ADAPTIVE[64], k_order=1, transpose_adaptive_down=True,
            adaptive_down_ilp=True, down_expert_stride=2),
)


MASKED_WIDE_K_GATE_FALLBACK = Tile(
    16, 32, 256, 128, cache_gate_a=True, gate_full_store=True,
    m_first=True, trans_c=True, rebase_weights=True,
)
MASKED_WIDE_K_DOWN_FALLBACK = Tile(
    16, 64, 256, 128, m_first=True, trans_c=True, rebase_weights=True,
)
MASKED_WIDE_K_TILES = (
    replace(MASKED_WIDE_K_GATE_FALLBACK, masked_wide_k_pipeline=True),
    replace(MASKED_WIDE_K_DOWN_FALLBACK, masked_wide_k_pipeline=True),
)


MASKED_C16_E6_TILES = (
    replace(MASKED_GATE_C16_COMBINED, masked_e6_pipeline=True),
    replace(MASKED_DOWN_ADAPTIVE[16], k_order=4, transpose_adaptive_down=True, masked_e6_pipeline=True),
)
MASKED_C32_E8_TILES = (
    replace(MASKED_GATE_C32_WIDE_K, gate_ilp=True, gate_expert_stride=3, masked_e8_gate_pipeline=True),
    replace(MASKED_DOWN_C32_N32, k_order=1, adaptive_down_ilp=True,
            transpose_adaptive_down=True, masked_e8_down_pipeline=True),
)
MASKED_C32_E11_TILES = (
    replace(MASKED_GATE_C32_WIDE_K, k_order=3, gate_ilp=True, gate_expert_stride=3, masked_e11_pipeline=True),
    replace(MASKED_DOWN_ADAPTIVE[32], k_order=2, masked_e11_pipeline=True),
)


def recommended_tiles(
    layout: str, row_extent: int, *,
    max_rows_per_expert: int | None = None, expert_groups: int | None = None,
) -> tuple[Tile, Tile]:
    """Select gate and down tiles for the measured gfx936 workloads."""
    if layout == "masked":
        if max_rows_per_expert == 1 and expert_groups == 1:
            return MASKED_DECODE_GATE, MASKED_DECODE_DOWN
        if row_extent == 64:
            if expert_groups == 15:
                return MASKED_C64_E15_TILES
            if expert_groups == 19:
                return MASKED_C64_E19_TILES
        if row_extent == 16 and expert_groups == 6:
            return MASKED_C16_E6_TILES
        if row_extent == 32:
            if expert_groups == 8:
                return MASKED_C32_E8_TILES
            if expert_groups == 11:
                return MASKED_C32_E11_TILES
        if max_rows_per_expert is not None and 0 < max_rows_per_expert <= 32:
            return MASKED_WIDE_K_TILES
        if row_extent <= 32:
            return MASKED_WIDE_K_TILES
        scheduled = dict(m_first=True, trans_c=True, rebase_weights=True)
        aligned = dict(scheduled, aligned_rows=True)
        small_down = Tile(16, 128, 128, 128, m_first=True)
        if row_extent <= 8:
            return Tile(32, 128, 64, 128, **scheduled), small_down
        if row_extent == 16:
            return (
                Tile(16, 32, 256, 128, cache_gate_a=True, gate_full_store=True, **aligned),
                Tile(16, 64, 256, 128, **aligned),
            )
        if row_extent <= 16:
            return Tile(16, 128, 64, 128, m_first=True), small_down
        if row_extent == 32:
            return (
                Tile(32, 64, 128, 128, cache_gate_a=True, gate_full_store=True, **aligned),
                Tile(32, 128, 128, 128, **scheduled),
            )
        if row_extent < 32:
            return Tile(32, 128, 64, 128, **scheduled), Tile(32, 128, 128, 128, **scheduled)
        if row_extent == 96:
            return (
                Tile(96, 128, 64, 256, cache_gate_a=True, gate_full_store=True, **aligned),
                MASKED_DOWN_WAVE_TAIL_SKIP[96],
            )
        if row_extent == 128:
            return (
                Tile(128, 64, 128, 512, **aligned),
                MASKED_DOWN_WAVE[row_extent],
            )
        if row_extent == 256 and expert_groups == 42:
            return MASKED_GATE_ADAPTIVE[256], MASKED_DOWN_WAVE_TAIL_SKIP[256]
        if row_extent in (192, 256):
            return (
                Tile(row_extent, 128, 64, 512, cache_gate_a=True,
                     gate_full_store=True, **aligned),
                MASKED_DOWN_WAVE[row_extent],
            )
        if row_extent >= 128 and row_extent % 128 == 0:
            gate = Tile(128, 128, 32, 512, stages=2, direct_lds=True, **aligned)
            if row_extent % 256 == 0:
                return gate, Tile(256, 256, 32, 1024, stages=2, direct_lds=True, **aligned)
            return gate, Tile(128, 128, 64, 512, lds_output=True, **aligned)
        if row_extent == 64:
            return Tile(64, 128, 64, 256, **aligned), Tile(64, 256, 64, 256, **aligned)
        if row_extent % 64 == 0:
            return (
                Tile(64, 128, 32, 256, stages=2, direct_lds=True, **aligned),
                Tile(64, 128, 64, 256, stages=2, direct_lds=True, **aligned),
            )
        return Tile(64, 128, 32, 256, stages=2, direct_lds=True), Tile(64, 128, 64, 256)

    if max_rows_per_expert == 1 and expert_groups == 1:
        return CONTIGUOUS_DECODE_GATE, CONTIGUOUS_DECODE_DOWN
    if max_rows_per_expert is not None and 0 < max_rows_per_expert <= 32:
        rows = 16 if max_rows_per_expert <= 16 else 32
        return (
            Tile(rows, 32, 256, 128, trans_c=True, rebase_weights=True, cache_gate_a=True),
            Tile(rows, 64, 128, 128, direct_lds=True, trans_c=True, rebase_weights=True,
                 direct_a_regs=True),
        )
    if max_rows_per_expert is not None and 192 <= max_rows_per_expert <= 256:
        return CONTIGUOUS_LARGE_GATE, CONTIGUOUS_DOWN_WAVE[256]
    gate = Tile(128, 128, 64, 512)
    if row_extent >= 16384:
        return gate, Tile(256, 256, 32, 1024, stages=2, direct_lds=True)
    return gate, Tile(128, 256, 32, 512)


@lru_cache(maxsize=64)
def _compile(masked: bool, gate_up: bool, tile: Tile, groups: int = LOCAL_EXPERTS,
             capacity: int | None = None):
    if tile.masked_wide_k_pipeline:
        if masked and tile == MASKED_WIDE_K_TILES[int(not gate_up)]:
            from masked_e11_tilelang import compile_masked_wide_k

            return compile_masked_wide_k(gate_up, groups)
        tile = replace(tile, masked_wide_k_pipeline=False)
    if tile.masked_e6_pipeline:
        if masked and groups == 6 and capacity == 16 and tile == MASKED_C16_E6_TILES[int(not gate_up)]:
            from masked_e11_tilelang import compile_masked_e6

            return compile_masked_e6(gate_up)
        tile = replace(tile, masked_e6_pipeline=False)
    if tile.masked_e8_gate_pipeline:
        if masked and gate_up and groups == 8 and capacity in (None, 32) and tile == MASKED_C32_E8_TILES[0]:
            from masked_e11_tilelang import compile_masked_e8_gate

            return compile_masked_e8_gate()
        tile = replace(tile, masked_e8_gate_pipeline=False)
    if tile.masked_e8_down_pipeline:
        if masked and not gate_up and groups == 8 and capacity in (None, 32) and tile == MASKED_C32_E8_TILES[1]:
            from masked_e11_tilelang import compile_masked_e8_down

            return compile_masked_e8_down()
        tile = replace(tile, masked_e8_down_pipeline=False)
    if tile.masked_e11_pipeline:
        if masked and groups == 11 and capacity == 32 and tile == MASKED_C32_E11_TILES[int(not gate_up)]:
            from masked_e11_tilelang import compile_masked_e11

            return compile_masked_e11(gate_up)
        tile = replace(tile, masked_e11_pipeline=False)
    if tile.masked_gate_e15_pipeline:
        if (
            not masked or not gate_up or groups != 15 or capacity != 64
            or tile != MASKED_GATE_E15_PIPELINE
        ):
            raise ValueError("The E15 gate pipeline requires the masked E15/C64 gate tile.")
        from masked_gate_wave_tilelang import compile_wave_gate_e15

        return compile_wave_gate_e15()
    k_order = tile.k_order
    if k_order not in (0, 1, 2, 3, 4) or (k_order and (not masked or tile.register_stages is not None)):
        raise ValueError("Unsupported K traversal.")
    if tile.gate_ilp and (not masked or not gate_up):
        raise ValueError("Gate ILP scheduling requires masked gate/up.")
    if (tile.gate_expert_stride != 1 or tile.gate_k_stride != 1) and (
        not masked or not gate_up or not tile.masked_gate_adaptive
    ):
        raise ValueError("Gate strides require the adaptive masked gate tile.")
    if (tile.adaptive_down_ilp or tile.transpose_adaptive_down or
        tile.down_expert_stride != 1 or tile.down_k_stride != 1) and (
        not masked or gate_up or not tile.masked_down_adaptive
    ):
        raise ValueError("The scheduling options require the adaptive masked down tile.")
    expert_stride = tile.gate_expert_stride if gate_up else tile.down_expert_stride
    if expert_stride < 1 or gcd(expert_stride, groups) != 1:
        raise ValueError("The expert launch stride must be positive and coprime with the expert count.")
    k_stride = tile.gate_k_stride if gate_up else tile.down_k_stride
    k_extent = HIDDEN if gate_up else INTERMEDIATE
    if k_stride != 1 and (
        tile.k < 1 or k_stride < 1 or gcd(k_stride, k_extent // tile.k) != 1
    ):
        raise ValueError("The K stride must be positive and coprime with the K tile count.")
    if tile.masked_gate_adaptive and tile.m == 16:
        if not masked or not gate_up or tile != MASKED_GATE_C16_COMBINED:
            raise ValueError("The combined gate requires its masked C16 tile.")
        from masked_adaptive_tilelang import compile_masked_combined_c16

        return compile_masked_combined_c16(groups)
    if tile.masked_gate_adaptive or tile.masked_down_adaptive:
        expected = (MASKED_GATE_ADAPTIVE if gate_up else MASKED_DOWN_ADAPTIVE).get(tile.m)
        supported = (expected, MASKED_GATE_C32_WIDE_K if gate_up else MASKED_DOWN_C32_N32)
        if not masked or replace(tile, k_order=0, adaptive_down_ilp=False,
                                 transpose_adaptive_down=False, gate_ilp=False,
                                 gate_expert_stride=1, down_expert_stride=1,
                                 gate_k_stride=1, down_k_stride=1) not in supported:
            raise ValueError("The adaptive tile does not match the masked projection.")
        from masked_adaptive_tilelang import compile_masked_adaptive

        return compile_masked_adaptive(groups, tile.m, tile.n, tile.k, tile.threads, gate_up, k_order,
                                       tile.adaptive_down_ilp or tile.gate_ilp, tile.transpose_adaptive_down,
                                       expert_stride, k_stride)
    if tile.masked_decode_gemv or tile.contiguous_decode_gemv:
        tiles = (MASKED_DECODE_GATE, MASKED_DECODE_DOWN) if masked else (
            CONTIGUOUS_DECODE_GATE, CONTIGUOUS_DECODE_DOWN)
        if groups != 1 or tile != tiles[int(not gate_up)]:
            raise ValueError("The decode GEMV tile requires one expert and a matching layout.")
        from decode_gemv import compile_decode_gemv

        return compile_decode_gemv(groups, gate_up, tile.threads // 64, contiguous=not masked)
    if tile.masked_down_wave or tile.contiguous_down_wave:
        if masked:
            wave_tiles = MASKED_DOWN_WAVE_TAIL_SKIP if tile.wave_skip_empty else MASKED_DOWN_WAVE
            expected = wave_tiles.get(tile.m)
        else:
            expected = CONTIGUOUS_DOWN_WAVE.get(tile.m)
        if gate_up or tile != expected:
            raise ValueError("The wave-specialized tile does not match this down layout.")
        from masked_down_tilelang import compile_wave_down

        return compile_wave_down(tile.m, groups, "masked" if masked else "contiguous", tile.wave_skip_empty)
    bm, bn, bk = tile.m, tile.n, tile.k
    k = HIDDEN if gate_up else INTERMEDIATE
    n = INTERMEDIATE if gate_up else HIDDEN
    weight_n = 2 * n if gate_up else n
    batches = groups if masked else 1
    gemm_annotations = {"trans_c": True} if tile.trans_c else None
    if capacity is not None and (not masked or capacity < bm or capacity % bm):
        raise ValueError("Fixed capacity must be a multiple of the masked M tile.")
    if n % bn or k % bk or (not masked and CONTIGUOUS_ALIGNMENT % bm):
        raise ValueError("Tile must divide K and N, and the row alignment for contiguous layout.")
    if gate_up and tile.register_stages is not None:
        raise ValueError("The register pipeline currently supports a single GEMM.")
    if gate_up and tile.lds_output:
        raise ValueError("The LDS output staging option is defined for down.")
    if tile.cache_gate_a and not gate_up:
        raise ValueError("A fragment reuse is defined for the two gate/up GEMMs.")
    if tile.direct_a_regs and tile.register_stages is not None:
        raise ValueError("Direct A loads and LDS-to-register staging are separate pipelines.")
    if tile.m_first and not masked:
        raise ValueError("M-first scheduling is defined for masked experts.")
    if tile.aligned_rows and not masked:
        raise ValueError("Aligned row views are defined for masked experts.")
    k_tiles = k // bk
    short_rotation = min(4, k_tiles)

    @tilelang.jit(
        target="auto",
        compile_flags=[GFX936_MAX_ILP_FLAG] if tile.gate_ilp else None,
        pass_configs={
            "tl.enable_aggressive_shared_memory_merge": True,
            "tl.enable_fast_math": True,
        },
    )
    def build():
        if capacity is not None:
            m = capacity
            tile_count = capacity // bm
        elif tile.aligned_rows:
            tile_count = T.dynamic("tile_count")
            m = tile_count * bm
        else:
            m = T.dynamic("m")
            tile_count = T.ceildiv(m, bm)
        metadata_size = groups if masked else m
        route_shape = (batches, m) if gate_up else (metadata_size,)
        route_dtype = "float32" if gate_up else "int32"

        @T.macro
        def write_gate(G, U, Meta, Route, Y, batch, expert, row, col, check_rows):
            for i, j in T.Parallel(bm, bn):
                r = row + i
                if check_rows:
                    if masked:
                        valid = r < Meta[expert]
                    else:
                        valid = Meta[r] == expert
                else:
                    valid = True
                if valid:
                    # Match BF16 projection outputs before the FP32 activation.
                    g = T.cast(T.cast(G[i, j], "bfloat16"), "float32")
                    u = T.cast(T.cast(U[i, j], "bfloat16"), "float32")
                    g = T.min(g, SWIGLU_LIMIT)
                    u = T.max(-SWIGLU_LIMIT, T.min(u, SWIGLU_LIMIT))
                    silu = g / (1.0 + T.exp(-g))
                    Y[batch, r, col + j] = T.cast(
                        (silu * u) * Route[batch, r], "bfloat16"
                    )

        @T.prim_func
        def main(
            X: T.Tensor((batches, m, k), "bfloat16"),
            W: T.Tensor((groups, weight_n, k), "bfloat16"),
            Meta: T.Tensor((metadata_size,), "int32"),
            Route: T.Tensor(route_shape, route_dtype),
            Y: T.Tensor((batches, m, n), "bfloat16"),
        ):
            m_tiles = tile_count
            if tile.aligned_rows:
                x_tiles = T.view(X, (batches, m_tiles, bm, k), "bfloat16")
                y_tiles = T.view(Y, (batches, m_tiles, bm, n), "bfloat16")
            grid_x = m_tiles * (n // bn) if tile.m_first else n // bn
            grid_y = batches if tile.m_first else m_tiles * batches
            with T.Kernel(grid_x, grid_y, threads=tile.threads) as (nx, mx):
                if masked:
                    # Launches have nonempty storage. Keep the masked guard's
                    # divisor positive so ThreadSync can keep the LDS barriers.
                    T.assume(m_tiles > 0)
                if tile.cta_swizzle:
                    T.use_swizzle(panel_size=tile.cta_swizzle)
                if not tile.direct_a_regs:
                    a = T.alloc_shared((bm, bk), "bfloat16")
                if tile.cache_gate_a or tile.direct_a_regs:
                    a_reused = T.alloc_fragment((bm, bk), "bfloat16")
                w = T.alloc_shared((bn, bk), "bfloat16")
                acc = T.alloc_fragment((bm, bn), "float32")
                if tile.lds_output:
                    out_shared = T.alloc_shared((bm, bn), "bfloat16")
                if tile.rebase_weights and tile.aligned_rows:
                    TH.annotate_buffer_ops_rebase([x_tiles, W])
                elif tile.rebase_weights:
                    TH.annotate_buffer_ops_rebase([W])
                if tile.register_stages is not None:
                    a_local = T.alloc_fragment((bm, bk), "bfloat16")
                    w_local = T.alloc_fragment((bn, bk), "bfloat16")
                if gate_up:
                    w_up = T.alloc_shared((bn, bk), "bfloat16")
                    up_acc = T.alloc_fragment((bm, bn), "float32")
                    if tile.direct_lds:
                        if tile.direct_a_regs:
                            TH.annotate_direct_to_lds([w, w_up])
                        else:
                            TH.annotate_direct_to_lds([a, w, w_up])
                elif tile.direct_lds:
                    if tile.direct_a_regs:
                        TH.annotate_direct_to_lds([w])
                    else:
                        TH.annotate_direct_to_lds([a, w])

                if masked:
                    if tile.m_first:
                        batch = mx
                        row_tile = nx % m_tiles
                        col = (nx // m_tiles) * bn
                    else:
                        batch = mx // m_tiles
                        row_tile = mx % m_tiles
                        col = nx * bn
                    row = row_tile * bm
                    expert = batch
                    active = row < Meta[expert]
                else:
                    batch = 0
                    row = mx * bm
                    col = nx * bn
                    expert = Meta[row]
                    active = expert >= 0
                if active:
                    T.clear(acc)
                    if gate_up:
                        T.clear(up_acc)
                    if tile.register_stages is not None:
                        for step in TH.Pipelined(
                            k // bk, num_stages=tile.stages,
                            register_stages=tile.register_stages, warp_divergence=tile.wave_split,
                        ):
                            if tile.aligned_rows:
                                T.async_copy(x_tiles[batch, row_tile, 0, step * bk], a)
                            else:
                                T.async_copy(X[batch, row, step * bk], a)
                            T.async_copy(W[expert, col, step * bk], w)
                            T.copy(a, a_local)
                            T.copy(w, w_local)
                            TH.gemm(a_local, w_local, acc, transpose_B=True,
                                    k_pack=tile.k_pack, annotations=gemm_annotations)
                    else:
                        for step in TH.Pipelined(k_tiles, num_stages=tile.stages):
                            if k_order == 1:
                                block_k = k_tiles - 1 - step
                            elif k_order == 2 or k_order == 3:
                                phase = (expert + 3 * (col // bn)) % (short_rotation if k_order == 2 else k_tiles)
                                shifted = step + phase
                                block_k = T.if_then_else(shifted >= k_tiles, shifted - k_tiles, shifted)
                            elif k_order == 4:
                                block_k = T.if_then_else((expert + col // bn) % 2 == 0, step, k_tiles - 1 - step)
                            else:
                                block_k = step
                            if tile.direct_a_regs:
                                if tile.aligned_rows:
                                    T.copy(x_tiles[batch, row_tile, 0, block_k * bk], a_reused)
                                else:
                                    T.copy(X[batch, row, block_k * bk], a_reused)
                            elif tile.aligned_rows:
                                T.copy(x_tiles[batch, row_tile, 0, block_k * bk], a)
                            else:
                                T.copy(X[batch, row, block_k * bk], a)
                            T.copy(W[expert, col, block_k * bk], w)
                            if gate_up:
                                T.copy(W[expert, n + col, block_k * bk], w_up)
                            if tile.cache_gate_a or tile.direct_a_regs:
                                if not tile.direct_a_regs:
                                    T.copy(a, a_reused)
                                TH.gemm(a_reused, w, acc, transpose_B=True, k_pack=tile.k_pack,
                                        annotations=gemm_annotations)
                                if gate_up:
                                    TH.gemm(a_reused, w_up, up_acc, transpose_B=True, k_pack=tile.k_pack,
                                            annotations=gemm_annotations)
                            else:
                                TH.gemm(a, w, acc, transpose_B=True, k_pack=tile.k_pack,
                                        annotations=gemm_annotations)
                                if gate_up:
                                    TH.gemm(a, w_up, up_acc, transpose_B=True, k_pack=tile.k_pack,
                                            annotations=gemm_annotations)

                    if gate_up:
                        if masked and tile.gate_full_store:
                            if row + bm <= Meta[expert]:
                                write_gate(acc, up_acc, Meta, Route, Y, batch, expert, row, col, False)
                            else:
                                write_gate(acc, up_acc, Meta, Route, Y, batch, expert, row, col, True)
                        else:
                            write_gate(acc, up_acc, Meta, Route, Y, batch, expert, row, col, True)
                    else:
                        if tile.lds_output:
                            T.copy(acc, out_shared)
                        if masked:
                            full = row + bm <= Meta[expert]
                        else:
                            full = Meta[row + bm - 1] == expert
                        if full:
                            if tile.aligned_rows:
                                if tile.lds_output:
                                    T.copy(out_shared, y_tiles[batch, row_tile, 0, col])
                                else:
                                    T.copy(acc, y_tiles[batch, row_tile, 0, col])
                            else:
                                if tile.lds_output:
                                    T.copy(out_shared, Y[batch, row, col])
                                else:
                                    T.copy(acc, Y[batch, row, col])
                        else:
                            for i, j in T.Parallel(bm, bn):
                                r = row + i
                                if masked:
                                    valid = r < Meta[expert]
                                else:
                                    valid = Meta[r] == expert
                                if valid:
                                    if tile.lds_output:
                                        Y[batch, r, col + j] = out_shared[i, j]
                                    else:
                                        Y[batch, r, col + j] = T.cast(acc[i, j], "bfloat16")

        return main

    return build()


def local_expert_range(ep_rank: int) -> range:
    if not 0 <= ep_rank < EP_SIZE:
        raise ValueError("EP rank must be between 0 and 7.")
    start = ep_rank * LOCAL_EXPERTS
    return range(start, start + LOCAL_EXPERTS)


def contiguous_row_ids(counts: Sequence[int], device) -> torch.Tensor:
    """Build row IDs for expert segments padded independently to 256 rows."""
    if not 1 <= len(counts) <= LOCAL_EXPERTS or any(count < 0 for count in counts):
        raise ValueError("Expected 1 to 48 nonnegative per-expert row counts.")
    align = CONTIGUOUS_ALIGNMENT
    padded = [(count + align - 1) // align * align for count in counts]
    ids = torch.full((sum(padded),), -1, dtype=torch.int32, device="cpu")
    start = 0
    for expert, (count, capacity) in enumerate(zip(counts, padded)):
        ids[start : start + count] = expert
        start += capacity
    return ids.to(device)


def _storage(x, weights, metadata, route, out, *, layout, gate_up):
    if layout not in ("masked", "contiguous"):
        raise ValueError("layout must be 'masked' or 'contiguous'.")
    masked = layout == "masked"
    k = HIDDEN if gate_up else INTERMEDIATE
    n = INTERMEDIATE if gate_up else HIDDEN
    if weights.ndim != 3 or not 1 <= weights.shape[0] <= LOCAL_EXPERTS:
        raise ValueError("Expected 1 to 48 expert weight groups.")
    groups = weights.shape[0]
    if masked:
        if x.ndim != 3 or x.shape[0] != groups:
            raise ValueError("Masked activations must have shape [E, capacity, K] matching the weight groups.")
        metadata_shape = (groups,)
    else:
        if x.ndim != 2 or x.shape[0] % CONTIGUOUS_ALIGNMENT:
            raise ValueError("Contiguous activations must have shape [aligned_M, K].")
        metadata_shape = (x.shape[0],)

    device = x.device
    if device.type != "cuda":
        raise ValueError("An HCU tensor is required.")
    prefix = x.shape[:-1]
    weight_shape = (groups, n * (2 if gate_up else 1), k)
    if out is None:
        out = torch.empty((*prefix, n), dtype=torch.bfloat16, device=device)
    tensors = [
        ("activations", x, (*prefix, k), torch.bfloat16),
        ("weights", weights, weight_shape, torch.bfloat16),
        ("metadata", metadata, metadata_shape, torch.int32),
        ("output", out, (*prefix, n), torch.bfloat16),
    ]
    if gate_up:
        tensors.append(("routing weights", route, prefix, torch.float32))
    for name, tensor, shape, dtype in tensors:
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != device
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name} must be contiguous {dtype} {shape} on {device}.")
    if masked:
        return x, route, out, out
    return x.unsqueeze(0), route.unsqueeze(0) if gate_up else route, out.unsqueeze(0), out


def gate_up(x, weights, metadata, routing_weights, *, layout, out=None, tile=None):
    """Apply gate/up (W1 followed by W3), clipped SwiGLU and FP32 routing weights."""
    x, route, storage, result = _storage(
        x, weights, metadata, routing_weights, out, layout=layout, gate_up=True
    )
    if x.shape[1]:
        tile = tile or recommended_tiles(layout, x.shape[1], expert_groups=weights.shape[0])[0]
        if (tile.masked_e11_pipeline or tile.masked_e8_gate_pipeline or tile.masked_e6_pipeline or tile.masked_wide_k_pipeline) and not _supports_wave_down(x.device):
            tile = replace(tile, masked_e11_pipeline=False, masked_e8_gate_pipeline=False, masked_e6_pipeline=False, masked_wide_k_pipeline=False)
        if tile.masked_gate_e15_pipeline:
            if layout != "masked" or x.shape[1] != 64 or weights.shape[0] != 15:
                raise ValueError("The E15 gate pipeline requires masked inputs with 15 experts and capacity 64.")
            if not _supports_wave_down(x.device):
                tile = MASKED_GATE_E15_FALLBACK
        if tile.masked_gate_adaptive and x.shape[1] != tile.m:
            raise ValueError("The masked capacity must match the adaptive gate tile.")
        if (tile.masked_decode_gemv or tile.contiguous_decode_gemv) and not _supports_wave_down(x.device):
            raise ValueError("The decode GEMV tile requires gfx936.")
        if tile.aligned_rows and x.shape[1] % tile.m:
            raise ValueError("Masked capacity must be a multiple of the aligned M tile.")
        with torch.cuda.device(x.device):
            kernel = _compile(layout == "masked", True, tile, weights.shape[0],
                              x.shape[1] if tile.k_order else None)
            kernel(x, weights, metadata, route, storage)
    return result


def down(x, weights, metadata, *, layout, out=None, tile=None):
    """Apply W2 to the valid rows of the fused intermediate."""
    # The projection has no routing input. Reuse an unused FFI argument slot.
    x, unused, storage, result = _storage(
        x, weights, metadata, metadata, out, layout=layout, gate_up=False
    )
    if x.shape[1]:
        default_tile = tile is None
        tile = tile or recommended_tiles(layout, x.shape[1], expert_groups=weights.shape[0])[1]
        if (tile.masked_e11_pipeline or tile.masked_e8_down_pipeline or tile.masked_e6_pipeline or tile.masked_wide_k_pipeline) and not _supports_wave_down(x.device):
            tile = replace(tile, masked_e11_pipeline=False, masked_e8_down_pipeline=False, masked_e6_pipeline=False, masked_wide_k_pipeline=False)
        if tile.masked_down_adaptive and x.shape[1] != tile.m:
            raise ValueError("The masked capacity must match the adaptive down tile.")
        if (tile.masked_decode_gemv or tile.contiguous_decode_gemv) and not _supports_wave_down(x.device):
            raise ValueError("The decode GEMV tile requires gfx936.")
        if (tile.masked_down_wave or tile.contiguous_down_wave) and not _supports_wave_down(x.device):
            if not default_tile or not tile.masked_down_wave:
                raise ValueError("The wave-specialized down tile requires gfx936.")
            tile = MASKED_DOWN_GENERIC[tile.m]
        if tile.aligned_rows and x.shape[1] % tile.m:
            raise ValueError("Masked capacity must be a multiple of the aligned M tile.")
        with torch.cuda.device(x.device):
            kernel = _compile(layout == "masked", False, tile, weights.shape[0],
                              x.shape[1] if tile.k_order else None)
            kernel(x, weights, metadata, unused, storage)
    return result


@lru_cache(maxsize=16)
def _supports_wave_down(device):
    properties = torch.cuda.get_device_properties(device)
    return getattr(properties, "gcnArchName", "").split(":")[0] == "gfx936"


@lru_cache(maxsize=16)
def _fused_sync_buffer(device):
    return torch.zeros((16,), dtype=torch.int32, device=device)


def forward(x, w_gate_up, w_down, metadata, routing_weights, *, layout,
            intermediate=None, out=None, gate_tile=None, down_tile=None, max_rows_per_expert=None):
    """Run one EP rank. Callers may supply their known largest expert load."""
    if w_gate_up.shape[:1] != w_down.shape[:1]:
        raise ValueError("Gate/up and down must use the same expert groups.")
    if (
        layout == "masked"
        and gate_tile is None
        and down_tile is None
        and x.ndim == 3
        and w_gate_up.ndim == 3
        and w_gate_up.shape[0] == 8
        and x.shape[1] == 32
        and x.device.type == "cuda"
        and _supports_wave_down(x.device)
    ):
        x_s, route_s, inter_s, _ = _storage(
            x, w_gate_up, metadata, routing_weights, intermediate, layout=layout, gate_up=True
        )
        _, _, out_s, result = _storage(
            inter_s, w_down, metadata, metadata, out, layout=layout, gate_up=False
        )
        with torch.cuda.device(x_s.device):
            from masked_e11_tilelang import compile_masked_e8_fused

            kernel = compile_masked_e8_fused()
            kernel(x_s, w_gate_up, w_down, metadata, route_s, inter_s, out_s, _fused_sync_buffer(x_s.device))
        return result
    if (
        layout in ("masked", "contiguous")
        and max_rows_per_expert is not None
        and x.ndim >= 2
        and w_gate_up.ndim == 3
        and x.device.type == "cuda"
        and _supports_wave_down(x.device)
    ):
        row_extent = x.shape[-2]
        routed_gate, routed_down = recommended_tiles(
            layout, row_extent, max_rows_per_expert=max_rows_per_expert,
            expert_groups=w_gate_up.shape[0],
        )
        gate_tile = gate_tile or routed_gate
        down_tile = down_tile or routed_down
    active = gate_up(
        x, w_gate_up, metadata, routing_weights, layout=layout, out=intermediate, tile=gate_tile
    )
    return down(active, w_down, metadata, layout=layout, out=out, tile=down_tile)
