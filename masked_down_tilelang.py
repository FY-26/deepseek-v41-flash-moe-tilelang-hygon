"""TileLang wave-specialized BF16 down for gfx936."""

from functools import lru_cache
from pathlib import Path

import tilelang
import tilelang.language as T
from tilelang.hcu import language as TH


@lru_cache(maxsize=64)
def compile_wave_down(tile_m=256, groups=48, layout="masked", skip_empty_waves=False):
    """JIT two loader waves and one compute wave per 32 rows on gfx936."""
    if tile_m not in (64, 96, 128, 192, 256):
        raise ValueError("The gfx936 wave schedule supports tiles of 64, 96, 128, 192 or 256 rows.")
    if layout not in ("masked", "contiguous") or (layout == "contiguous" and tile_m not in (128, 256)):
        raise ValueError("The contiguous wave tile must have 128 or 256 rows.")
    if skip_empty_waves and layout != "masked":
        raise ValueError("Skipping empty compute waves requires masked row counts.")
    contiguous = layout == "contiguous"
    batches = 1 if contiguous else groups
    compute_waves = tile_m // 32
    compute_threads = compute_waves * 64
    threads = compute_threads + 128
    wave_ops = Path(__file__).with_name("masked_down_wave_ops.hip").read_text(encoding="utf-8")

    @tilelang.jit(target="auto", pass_configs={"tl.disable_thread_storage_sync": True})
    def build():
        tile_count = T.dynamic("tile_count")
        rows = tile_count * tile_m
        metadata_rows = rows if contiguous else groups

        @T.macro
        def wait_for_activation():
            TH.sched_barrier(0)
            TH.s_waitcnt(0, "vmcnt")
            TH.sched_barrier(0)

        @T.prim_func
        def main(
            X: T.Tensor((batches, rows, 2304), "bfloat16"),
            W: T.Tensor((groups, 5120, 2304), "bfloat16"),
            Meta: T.Tensor((metadata_rows,), "int32"),
            Reserved: T.Tensor((metadata_rows,), "int32"),
            Y: T.Tensor((batches, rows, 5120), "bfloat16"),
        ):
            grid_x = 20 if contiguous else tile_count * 20
            grid_y = tile_count if contiguous else groups
            with T.Kernel(grid_x, grid_y, threads=threads, prelude=wave_ops) as (bx, by):
                lds = T.alloc_shared((32768,), "bfloat16", scope="shared")
                if contiguous:
                    row = by * tile_m
                    col = bx * 256
                    expert = Meta[row]
                    row_offset = T.Cast("int64", row)
                    valid = tile_m
                    active = (expert >= 0) & (expert < groups)
                else:
                    row = bx % tile_count * tile_m
                    col = bx // tile_count * 256
                    expert = by
                    row_offset = T.Cast("int64", expert) * rows + row
                    valid = Meta[expert] - row
                    active = valid > 0
                tid = T.get_thread_binding()
                if active:
                    wave = T.call_extern("int32", "__builtin_amdgcn_readfirstlane", tid // 64)
                    if wave >= compute_waves:
                        w_resource = T.alloc_local((4,), "int32")
                        T.call_extern(
                            "void", "moe_wave::resource", w_resource.data,
                            T.call_extern("handle", "moe_wave::offset_bf16", W.data, (T.Cast("int64", expert) * 5120 + col) * 2304), 256 * 2304 * 2,
                        )
                        for step in T.serial(36, annotations={"tl.hcu_loop_unroll_disable": True}):
                            T.call_extern(
                                "void", "moe_wave::dma_strips",
                                T.call_extern("handle", "moe_wave::offset_bf16", lds.data, step % 2 * 16384), w_resource.data,
                                tid - compute_threads, step,
                            )
                            T.call_extern(
                                "void", "moe_wave::dma_strips",
                                T.call_extern("handle", "moe_wave::offset_bf16", lds.data, step % 2 * 16384), w_resource.data,
                                tid - compute_threads + 1024, step,
                            )
                            T.call_extern("void", "tl::async_gld_fence", 0)
                            T.call_extern("void", "tl::wave_barrier")
                    elif skip_empty_waves and wave * 32 >= valid:
                        # Empty compute waves still participate in all LDS handoffs.
                        for step in T.unroll(36):
                            T.call_extern("void", "tl::wave_barrier")
                    else:
                        resource = T.alloc_local((4,), "int32")
                        even = T.alloc_local((8,), "uint32")
                        odd = T.alloc_local((8,), "uint32")
                        next_odd = T.alloc_local((8,), "uint32")
                        acc = T.alloc_local((128,), "float32")
                        lane = tid % 64
                        lane_row = lane % 16
                        even_lds = lane_row * 64 + ((lane // 16) ^ (lane_row % 8)) * 8
                        odd_lds = lane_row * 64 + ((lane // 16 + 4) ^ (lane_row % 8)) * 8
                        T.call_extern("void", "moe_wave::clear_accumulators", acc.data)
                        activation_rows = T.min(valid, tile_m) if skip_empty_waves else tile_m
                        T.call_extern(
                            "void", "moe_wave::resource", resource.data,
                            T.call_extern("handle", "moe_wave::offset_bf16", X.data, row_offset * 2304),
                            activation_rows * 2304 * 2,
                        )
                        T.call_extern(
                            "void", "moe_wave::load_activation", even.data,
                            resource.data, tid, 0,
                        )
                        T.call_extern(
                            "void", "moe_wave::load_activation", odd.data,
                            resource.data, tid, 1,
                        )
                        T.call_extern("void", "tl::wave_barrier")
                        wait_for_activation()
                        for step in T.serial(36, annotations={"tl.hcu_loop_unroll_disable": True}):
                            slot = step % 2 * 16384
                            T.call_extern(
                                "void", "moe_wave::mma32", acc.data, even.data,
                                T.call_extern("handle", "moe_wave::offset_bf16", lds.data, slot + even_lds),
                            )
                            if step < 35:
                                T.call_extern(
                                    "void", "moe_wave::load_activation", even.data,
                                    resource.data, tid, 2 * step + 2,
                                )
                                T.call_extern(
                                    "void", "moe_wave::load_activation", next_odd.data,
                                    resource.data, tid, 2 * step + 3,
                                )
                            T.call_extern(
                                "void", "moe_wave::mma32", acc.data, odd.data,
                                T.call_extern("handle", "moe_wave::offset_bf16", lds.data, slot + odd_lds),
                            )
                            if step < 35:
                                T.call_extern("void", "tl::wave_barrier")
                                wait_for_activation()
                                T.call_extern(
                                    "void", "moe_wave::advance_activation",
                                    odd.data, next_odd.data,
                                )
                        if contiguous:
                            T.call_extern(
                                "void", "moe_wave::write_contiguous",
                                T.call_extern("handle", "moe_wave::offset_bf16", Y.data, row_offset * 5120 + col),
                                Meta.data, row, expert, tid, acc.data, tile_m,
                            )
                        else:
                            T.call_extern(
                                "void", "moe_wave::write_masked",
                                T.call_extern("handle", "moe_wave::offset_bf16", Y.data, row_offset * 5120 + col),
                                valid, tid, acc.data, tile_m,
                            )

        return main

    return build()
