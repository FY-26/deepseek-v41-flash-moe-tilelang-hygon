"""Raw-weight wave-parallel gate and down for single-row masked decode."""

from functools import lru_cache
from pathlib import Path

import tilelang
import tilelang.language as T


@lru_cache(maxsize=16)
def compile_decode_gemv(groups, gate, waves, contiguous=False):
    if contiguous and groups != 1:
        raise ValueError("Contiguous decode GEMV needs one expert group.")
    if waves not in (2, 4, 8):
        raise ValueError("The GEMV workgroup must use 2, 4, or 8 waves.")
    k = 5120 if gate else 2304
    n = 2304 if gate else 5120
    weight_n = 2 * n if gate else n
    source = Path(__file__).with_name("decode_gemv_ops.hip").read_text(encoding="utf-8")

    contiguous_kernel = f"contiguous_decode::run<{int(gate)}>"

    @tilelang.jit(target="auto", pass_configs={
        "tl.disable_thread_storage_sync": True,
        "tl.enable_fast_math": True,
    })
    def build():
        capacity = T.dynamic("capacity")
        meta_shape = (capacity,) if contiguous else (groups,)
        route_shape = (groups, capacity) if gate else meta_shape
        route_dtype = "float32" if gate else "int32"

        @T.prim_func
        def main(
            X: T.Tensor((groups, capacity, k), "bfloat16"),
            W: T.Tensor((groups, weight_n, k), "bfloat16"),
            Counts: T.Tensor(meta_shape, "int32"),
            Route: T.Tensor(route_shape, route_dtype),
            Y: T.Tensor((groups, capacity, n), "bfloat16"),
        ):
            with T.Kernel(n // waves, groups, threads=waves * 64, prelude=source) as (bx, expert):
                tid = T.get_thread_binding()
                col = bx * waves + tid // 64
                if contiguous:
                    T.call_extern("void", contiguous_kernel, X.data, W.data, Counts.data, Route.data,
                                  Y.data, capacity, col, tid % 64)
                elif Counts[expert] > 0:
                    valid = T.min(Counts[expert], capacity)
                    row = T.Cast("int64", expert) * capacity
                    if gate:
                        T.call_extern(
                            "void", "decode_gemv::launch_gate", X.data, W.data, Route.data, Y.data,
                            row, T.Cast("int64", expert), tid % 64, col, valid,
                        )
                    else:
                        T.call_extern(
                            "void", "decode_gemv::launch_down", X.data, W.data, Y.data,
                            row, T.Cast("int64", expert), tid % 64, col, valid,
                        )

        return main

    return build()
