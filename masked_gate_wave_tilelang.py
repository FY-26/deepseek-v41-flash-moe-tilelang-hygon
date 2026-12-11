"""TileLang launch for the gfx936 E15/C64 gate/up and fused SwiGLU."""

from functools import lru_cache
from pathlib import Path

import tilelang
import tilelang.language as T

from moe import GFX936_MAX_ILP_FLAG, HIDDEN, INTERMEDIATE


@lru_cache(maxsize=1)
def compile_wave_gate_e15():
    groups, capacity, tile_columns = 15, 64, 32
    source = Path(__file__).with_name("e15_wave_gate_ops.hip").read_text(encoding="utf-8")

    @tilelang.jit(
        target="auto",
        compile_flags=[GFX936_MAX_ILP_FLAG],
        pass_configs={
            "tl.disable_thread_storage_sync": True,
            "tl.enable_fast_math": True,
        },
    )
    def build():
        @T.prim_func
        def main(
            X: T.Tensor((groups, capacity, HIDDEN), "bfloat16"),
            W: T.Tensor((groups, 2 * INTERMEDIATE, HIDDEN), "bfloat16"),
            Meta: T.Tensor((groups,), "int32"),
            Route: T.Tensor((groups, capacity), "float32"),
            Y: T.Tensor((groups, capacity, INTERMEDIATE), "bfloat16"),
        ):
            with T.Kernel(INTERMEDIATE // tile_columns, groups, threads=256, prelude=source) as (bx, by):
                shared = T.alloc_shared((32768,), "bfloat16", scope="shared")
                T.call_extern(
                    "void", "e15_wave_gate", X.data, W.data, Meta.data, Route.data, Y.data, shared.data,
                )

        return main

    return build()
