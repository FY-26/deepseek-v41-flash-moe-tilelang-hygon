"""Expert-row tiling for masked BF16 gate/up, SwiGLU and down."""

from functools import lru_cache

import tilelang
import tilelang.language as T
from tilelang.hcu import language as TH

from moe import GFX936_MAX_ILP_FLAG, HIDDEN, INTERMEDIATE, SWIGLU_LIMIT


@lru_cache(maxsize=24)
def compile_masked_adaptive(groups, capacity, tile_n, tile_k, threads, gate_up, k_order=0,
                            maximize_ilp=False, transpose_down=False, expert_stride=1, k_stride=1):
    k = HIDDEN if gate_up else INTERMEDIATE
    n = INTERMEDIATE if gate_up else HIDDEN
    weight_columns = n * 2 if gate_up else n
    k_tiles = k // tile_k
    short_rotation = min(4, k_tiles)
    down_c32 = not gate_up and capacity == 32
    direct_activation = down_c32 and not (transpose_down and tile_n == 32)

    compile_flags = [GFX936_MAX_ILP_FLAG] if maximize_ilp else None

    @tilelang.jit(target="auto", compile_flags=compile_flags, pass_configs={
        "tl.enable_aggressive_shared_memory_merge": True,
        "tl.enable_fast_math": True,
    })
    def build():
        @T.macro
        def project(X, W, Route, Y, expert, col, valid, rows):
            if direct_activation:
                a = T.alloc_fragment((rows, tile_k), "bfloat16")
            else:
                a = T.alloc_shared((rows, tile_k), "bfloat16")
            w = T.alloc_shared((tile_n, tile_k), "bfloat16")
            if down_c32:
                TH.annotate_direct_to_lds([w])
            if transpose_down:
                projection = T.alloc_fragment((tile_n, rows), "float32")
            else:
                projection = T.alloc_fragment((rows, tile_n), "float32")
            T.clear(projection)
            if gate_up:
                w_up = T.alloc_shared((tile_n, tile_k), "bfloat16")
                a_reused = T.alloc_fragment((rows, tile_k), "bfloat16")
                up = T.alloc_fragment((rows, tile_n), "float32")
                T.clear(up)
            for step in TH.Pipelined(k_tiles, num_stages=1):
                if k_stride != 1:
                    block_k = (step * k_stride) % k_tiles
                elif k_order == 1:
                    block_k = k_tiles - 1 - step
                elif k_order == 2 or k_order == 3:
                    phase = (expert + 3 * (col // tile_n)) % (short_rotation if k_order == 2 else k_tiles)
                    shifted = step + phase
                    block_k = T.if_then_else(shifted >= k_tiles, shifted - k_tiles, shifted)
                elif k_order == 4:
                    block_k = T.if_then_else((expert + col // tile_n) % 2 == 0, step, k_tiles - 1 - step)
                else:
                    block_k = step
                start = block_k * tile_k
                T.copy(X[expert, 0, start], a)
                T.copy(W[expert, col, start], w)
                if gate_up:
                    T.copy(W[expert, col + n, start], w_up)
                    T.copy(a, a_reused)
                    TH.gemm(a_reused, w, projection, transpose_B=True, k_pack=2,
                            annotations={"trans_c": True})
                    TH.gemm(a_reused, w_up, up, transpose_B=True, k_pack=2,
                            annotations={"trans_c": True})
                elif transpose_down:
                    TH.gemm(w, a, projection, transpose_B=True, policy=T.GemmWarpPolicy.FullRow,
                            k_pack=2)
                else:
                    TH.gemm(a, w, projection, transpose_B=True, k_pack=2,
                            annotations={"trans_c": True})
            for i, j in T.Parallel(rows, tile_n):
                if i < valid:
                    if gate_up:
                        g = T.min(T.cast(T.cast(projection[i, j], "bfloat16"), "float32"), SWIGLU_LIMIT)
                        u = T.cast(T.cast(up[i, j], "bfloat16"), "float32")
                        u = T.max(-SWIGLU_LIMIT, T.min(u, SWIGLU_LIMIT))
                        silu = g / (1.0 + T.exp(-g))
                        result = (silu * u) * Route[expert, i]
                    elif transpose_down:
                        result = projection[j, i]
                    else:
                        result = projection[i, j]
                    Y[expert, i, col + j] = T.cast(result, "bfloat16")

        @T.prim_func
        def main(
            X: T.Tensor((groups, capacity, k), "bfloat16"),
            W: T.Tensor((groups, weight_columns, k), "bfloat16"),
            Counts: T.Tensor((groups,), "int32"),
            Route: T.Tensor((groups, capacity) if gate_up else (groups,), "float32" if gate_up else "int32"),
            Y: T.Tensor((groups, capacity, n), "bfloat16"),
        ):
            with T.Kernel(n // tile_n, groups, threads=threads) as (bx, by):
                TH.annotate_buffer_ops_rebase([X, W])
                expert = (expert_stride * by) % groups if expert_stride != 1 else by
                col = bx * tile_n
                valid = Counts[expert]
                if capacity == 256:
                    if valid > 192:
                        project(X, W, Route, Y, expert, col, valid, 256)
                    elif valid > 128:
                        project(X, W, Route, Y, expert, col, valid, 192)
                    elif valid > 64:
                        project(X, W, Route, Y, expert, col, valid, 128)
                    elif valid > 0:
                        project(X, W, Route, Y, expert, col, valid, 64)
                elif capacity == 16:
                    if valid > 0:
                        project(X, W, Route, Y, expert, col, valid, 16)
                elif gate_up or capacity == 32:
                    if valid > capacity // 2:
                        project(X, W, Route, Y, expert, col, valid, capacity)
                    elif valid > 0:
                        project(X, W, Route, Y, expert, col, valid, capacity // 2)
                else:
                    if valid > 48:
                        project(X, W, Route, Y, expert, col, valid, 64)
                    elif valid > 32:
                        project(X, W, Route, Y, expert, col, valid, 48)
                    elif valid > 16:
                        project(X, W, Route, Y, expert, col, valid, 32)
                    elif valid > 0:
                        project(X, W, Route, Y, expert, col, valid, 16)

        return main

    return build()


@lru_cache(maxsize=24)
def compile_masked_combined_c16(groups):
    """Compute gate and up with one transposed accumulator tile."""
    capacity, tile_n, tile_k = 16, 16, 512
    k_tiles = HIDDEN // tile_k

    @tilelang.jit(target="auto", compile_flags=[GFX936_MAX_ILP_FLAG], pass_configs={
        "tl.enable_aggressive_shared_memory_merge": True,
        "tl.enable_fast_math": True,
    })
    def build():
        @T.prim_func
        def main(
            X: T.Tensor((groups, capacity, HIDDEN), "bfloat16"),
            W: T.Tensor((groups, 2 * INTERMEDIATE, HIDDEN), "bfloat16"),
            Counts: T.Tensor((groups,), "int32"),
            Route: T.Tensor((groups, capacity), "float32"),
            Y: T.Tensor((groups, capacity, INTERMEDIATE), "bfloat16"),
        ):
            with T.Kernel(INTERMEDIATE // tile_n, groups, threads=128) as (bx, expert):
                TH.annotate_buffer_ops_rebase([X, W])
                column = bx * tile_n
                valid = Counts[expert]
                if valid > 0:
                    activation = T.alloc_shared((capacity, tile_k), "bfloat16")
                    weights = T.alloc_shared((2 * tile_n, tile_k), "bfloat16")
                    projection = T.alloc_fragment((2 * tile_n, capacity), "float32")
                    epilogue = T.alloc_shared((2 * tile_n, capacity), "float32")
                    T.clear(projection)
                    for step in TH.Pipelined(k_tiles, num_stages=1):
                        start = (k_tiles - 1 - step) * tile_k
                        T.copy(X[expert, 0, start], activation)
                        T.copy(W[expert, column, start], weights[:tile_n, :])
                        T.copy(W[expert, column + INTERMEDIATE, start], weights[tile_n:, :])
                        TH.gemm(weights, activation, projection, transpose_B=True,
                                k_pack=2, policy=T.GemmWarpPolicy.FullRow)
                    # The shared tile joins gate and up fragments from different lanes.
                    T.copy(projection, epilogue)
                    for i, j in T.Parallel(capacity, tile_n):
                        if i < valid:
                            g = T.cast(T.cast(epilogue[j, i], "bfloat16"), "float32")
                            u = T.cast(T.cast(epilogue[j + tile_n, i], "bfloat16"), "float32")
                            g = T.min(g, SWIGLU_LIMIT)
                            u = T.max(-SWIGLU_LIMIT, T.min(u, SWIGLU_LIMIT))
                            silu = g / (1.0 + T.exp(-g))
                            Y[expert, i, column + j] = T.cast((silu * u) * Route[expert, i], "bfloat16")

        return main

    return build()
