"""Launch verified gfx936 masked wide-K and small-E stages."""

from functools import lru_cache
from pathlib import Path

import tilelang
import tilelang.language as T

from moe import GFX936_MAX_ILP_FLAG, HIDDEN, INTERMEDIATE

GFX936_VGPR768_FLAG = "-mllvm=-support-768-vgprs=true"


def _wide_k_source():
    return Path(__file__).with_name("masked_wide_k_ops.hip").read_text(encoding="utf-8")


def compile_masked_wide_k(gate_up, groups=48):
    if groups <= 10:
        if gate_up:
            return _compile_masked_gate_pool80()
        return _compile_masked_down_2d(23)
    if groups <= 14:
        return _compile_masked_gate_2d(16) if gate_up else _compile_masked_down_2d(16)
    return _compile_masked_gate_2d(20) if gate_up else _compile_masked_down_2d(10)


def compile_masked_e6(gate_up):
    if gate_up:
        return _compile_masked_gate_pool80()
    return _compile_masked_e6_down_native()


def compile_masked_e8_gate():
    return _compile_masked_gate_pool80()


def compile_masked_e8_down():
    return _compile_masked_down_2d(11)


def compile_masked_e8_fused():
    return _compile_masked_fused_80()


def compile_masked_e11(gate_up):
    return _compile_masked_gate_2d(16) if gate_up else _compile_masked_down_2d(16)


@lru_cache(maxsize=4)
def _compile_masked_gate_2d(grid_x):
    source = _wide_k_source()
    entry = f"v41_masked_wide_gate_2d<{grid_x}>"

    @tilelang.jit(
        target="auto",
        compile_flags=[GFX936_MAX_ILP_FLAG, GFX936_VGPR768_FLAG],
        pass_configs={"tl.enable_fast_math": True, "tl.disable_thread_storage_sync": True},
    )
    def build():
        groups = T.dynamic("groups")
        capacity = T.dynamic("capacity")

        @T.prim_func
        def main(
            X: T.Tensor((groups, capacity, HIDDEN), "bfloat16"),
            W: T.Tensor((groups, 2 * INTERMEDIATE, HIDDEN), "bfloat16"),
            Counts: T.Tensor((groups,), "int32"),
            Route: T.Tensor((groups, capacity), "float32"),
            Y: T.Tensor((groups, capacity, INTERMEDIATE), "bfloat16"),
        ):
            with T.Kernel(grid_x, groups, threads=640, prelude=source) as (bx, by):
                shared = T.alloc_shared((32768,), "bfloat16", scope="shared.dyn")
                T.call_extern(
                    "void", entry, Counts.data, Route.data, W.data, X.data, Y.data,
                    shared.data, groups, capacity,
                )

        return main

    return build()


@lru_cache(maxsize=2)
def _compile_masked_gate_pool80():
    source = _wide_k_source()

    @tilelang.jit(
        target="auto",
        compile_flags=[GFX936_MAX_ILP_FLAG, GFX936_VGPR768_FLAG],
        pass_configs={"tl.enable_fast_math": True, "tl.disable_thread_storage_sync": True},
    )
    def build():
        groups = T.dynamic("groups")
        capacity = T.dynamic("capacity")

        @T.prim_func
        def main(
            X: T.Tensor((groups, capacity, HIDDEN), "bfloat16"),
            W: T.Tensor((groups, 2 * INTERMEDIATE, HIDDEN), "bfloat16"),
            Counts: T.Tensor((groups,), "int32"),
            Route: T.Tensor((groups, capacity), "float32"),
            Y: T.Tensor((groups, capacity, INTERMEDIATE), "bfloat16"),
        ):
            with T.Kernel(80, 1, threads=640, prelude=source) as (bx, by):
                shared = T.alloc_shared((32768,), "bfloat16", scope="shared.dyn")
                T.call_extern(
                    "void", "v41_masked_wide_gate_pool80",
                    Counts.data, Route.data, W.data, X.data, Y.data,
                    shared.data, groups, capacity,
                )

        return main

    return build()


@lru_cache(maxsize=6)
def _compile_masked_down_2d(grid_x):
    source = _wide_k_source()
    entry = f"v41_masked_wide_down_2d<{grid_x}>"

    @tilelang.jit(
        target="auto",
        compile_flags=[GFX936_MAX_ILP_FLAG, GFX936_VGPR768_FLAG],
        pass_configs={"tl.enable_fast_math": True, "tl.disable_thread_storage_sync": True},
    )
    def build():
        groups = T.dynamic("groups")
        capacity = T.dynamic("capacity")

        @T.prim_func
        def main(
            X: T.Tensor((groups, capacity, INTERMEDIATE), "bfloat16"),
            W: T.Tensor((groups, HIDDEN, INTERMEDIATE), "bfloat16"),
            Counts: T.Tensor((groups,), "int32"),
            Unused: T.Tensor((groups,), "int32"),
            Y: T.Tensor((groups, capacity, HIDDEN), "bfloat16"),
        ):
            with T.Kernel(grid_x, groups, threads=512, prelude=source) as (bx, by):
                shared = T.alloc_shared((32768,), "bfloat16", scope="shared.dyn")
                T.call_extern(
                    "void", entry, Counts.data, W.data, X.data, Y.data,
                    shared.data, groups, capacity,
                )

        return main

    return build()


@lru_cache(maxsize=2)
def _compile_masked_fused_80():
    source = _wide_k_source()

    @tilelang.jit(
        target="auto",
        compile_flags=[GFX936_VGPR768_FLAG],
        pass_configs={"tl.enable_fast_math": True, "tl.disable_thread_storage_sync": True},
    )
    def build():
        groups = T.dynamic("groups")
        capacity = T.dynamic("capacity")

        @T.prim_func
        def main(
            X: T.Tensor((groups, capacity, HIDDEN), "bfloat16"),
            Wgu: T.Tensor((groups, 2 * INTERMEDIATE, HIDDEN), "bfloat16"),
            Wd: T.Tensor((groups, HIDDEN, INTERMEDIATE), "bfloat16"),
            Counts: T.Tensor((groups,), "int32"),
            Route: T.Tensor((groups, capacity), "float32"),
            Inter: T.Tensor((groups, capacity, INTERMEDIATE), "bfloat16"),
            Out: T.Tensor((groups, capacity, HIDDEN), "bfloat16"),
            Sync: T.Tensor((16,), "int32"),
        ):
            with T.Kernel(80, 1, threads=640, prelude=source) as (bx, by):
                shared = T.alloc_shared((32768,), "bfloat16", scope="shared.dyn")
                T.call_extern(
                    "void", "v41_masked_fused_80",
                    Counts.data, Route.data, Wgu.data, Wd.data, X.data,
                    Inter.data, Out.data, Sync.data, shared.data, groups, capacity,
                )

        return main

    return build()


@lru_cache(maxsize=2)
def _compile_masked_e6_down_native():
    groups = 6
    capacity = 16
    tile_n = 64
    source = Path(__file__).with_name("e6_c16_ops.hip").read_text(encoding="utf-8")

    @tilelang.jit(
        target="auto",
        compile_flags=[GFX936_MAX_ILP_FLAG],
        pass_configs={"tl.enable_fast_math": True, "tl.disable_thread_storage_sync": True},
    )
    def build():
        @T.prim_func
        def main(
            X: T.Tensor((groups, capacity, INTERMEDIATE), "bfloat16"),
            W: T.Tensor((groups, HIDDEN, INTERMEDIATE), "bfloat16"),
            Counts: T.Tensor((groups,), "int32"),
            Unused: T.Tensor((groups,), "int32"),
            Y: T.Tensor((groups, capacity, HIDDEN), "bfloat16"),
        ):
            with T.Kernel(HIDDEN // tile_n, groups, threads=128, prelude=source) as (bx, by):
                shared = T.alloc_shared((20480,), "bfloat16", scope="shared.dyn")
                T.call_extern(
                    "void", "v41_e6_c16_down",
                    Counts.data, W.data, X.data, Y.data, shared.data,
                )

        return main

    return build()
