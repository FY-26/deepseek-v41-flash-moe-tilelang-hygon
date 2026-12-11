"""Launch verified gfx936 masked C32 stages."""

from functools import lru_cache
from pathlib import Path

import tilelang
import tilelang.language as T

from moe import GFX936_MAX_ILP_FLAG, HIDDEN, INTERMEDIATE


def compile_masked_e11(gate_up):
    return _compile_masked_c32_native(11, gate_up)


def compile_masked_e8_gate():
    return _compile_masked_c32_native(8, True)


@lru_cache(maxsize=3)
def _compile_masked_c32_native(groups, gate_up):
    capacity = 32
    columns = INTERMEDIATE if gate_up else HIDDEN
    reduction = HIDDEN if gate_up else INTERMEDIATE
    weight_columns = 2 * columns if gate_up else columns
    tile_n = 16 if gate_up else 64
    shared_elements = 32768 if gate_up else 16384
    stage = "gate" if gate_up else "down"
    entry = f"v41_e{groups}_c32_{stage}"
    source = Path(__file__).with_name(f"e{groups}_c32_{stage}_ops.hip").read_text(encoding="utf-8")

    @tilelang.jit(
        target="auto",
        compile_flags=[GFX936_MAX_ILP_FLAG] if gate_up else None,
        pass_configs={"tl.enable_fast_math": True, "tl.disable_thread_storage_sync": True},
    )
    def build():
        @T.prim_func
        def main(
            X: T.Tensor((groups, capacity, reduction), "bfloat16"),
            W: T.Tensor((groups, weight_columns, reduction), "bfloat16"),
            Counts: T.Tensor((groups,), "int32"),
            Route: T.Tensor((groups, capacity) if gate_up else (groups,), "float32" if gate_up else "int32"),
            Y: T.Tensor((groups, capacity, columns), "bfloat16"),
        ):
            with T.Kernel(columns // tile_n, groups, threads=128, prelude=source) as (bx, by):
                shared = T.alloc_shared((shared_elements,), "bfloat16", scope="shared.dyn")
                if gate_up:
                    T.call_extern("void", entry, Counts.data, Route.data, W.data, X.data, Y.data, shared.data)
                else:
                    T.call_extern("void", entry, Counts.data, W.data, X.data, Y.data, shared.data)

        return main

    return build()
