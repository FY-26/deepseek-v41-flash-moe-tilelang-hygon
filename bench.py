"""Correctness, tile sweep and end-to-end deepgemm-das comparison on one HCU."""

import argparse
from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import deepgemm as dg
import tilelang
import tilelang.language as T
import torch
import torch.nn.functional as F
from deepgemm.group_gemm_weight_pack import marlin_bf16_masked_weight

from moe import (
    CONTIGUOUS_ALIGNMENT, EXPERTS, HIDDEN, INTERMEDIATE, LOCAL_EXPERTS, SWIGLU_LIMIT,
    Tile, _compile, contiguous_row_ids, down, forward, gate_up, recommended_tiles,
)

BF16 = torch.bfloat16
INITIAL_GATE = Tile(32, 64, 64, 128)
INITIAL_DOWN = Tile(32, 128, 64, 128)
CASES = {
    "masked_decode": ("masked", 16, (0, 1, 2, 3, 4, 5, 6, 8)),
    "masked_ragged": ("masked", 96, (0, 1, 15, 31, 32, 56, 65, 95)),
    "contiguous_short": ("contiguous", 0, (0, 9, 27, 39, 62, 88, 127, 176)),
    "contiguous_prefill": ("contiguous", 0, (0, 120, 192, 256, 319, 384, 512, 640)),
}
GATE_TILES = (
    INITIAL_GATE, Tile(16, 128, 64, 128), Tile(16, 64, 128, 64),
    Tile(32, 128, 64, 128), Tile(64, 128, 64, 256),
    Tile(32, 128, 32, 256, 2, 2, True), Tile(64, 128, 32, 256, 2, 2, True),
    Tile(128, 128, 64, 512), Tile(128, 256, 32, 512), Tile(256, 128, 32, 1024),
    Tile(128, 128, 32, 512, 2, 2, True),
)
DOWN_TILES = (
    INITIAL_DOWN, Tile(16, 64, 64, 128), Tile(16, 128, 64, 128),
    Tile(16, 128, 128, 128), Tile(64, 128, 64, 256),
    Tile(64, 128, 64, 256, 2, 2, True),
    Tile(64, 256, 64, 256), Tile(128, 256, 32, 512),
    Tile(128, 256, 32, 512, 2, 2, True), Tile(256, 256, 32, 1024, 2, 2, True),
)


@lru_cache(maxsize=32)
def standalone_activation(masked, groups=LOCAL_EXPERTS):
    """Baseline SwiGLU with identical rounding, clamp and routing math."""
    @tilelang.jit(target="auto", pass_configs={
        "tl.enable_fast_math": True,
        "tirx.disable_vectorize": True,
    })
    def build():
        capacity = T.dynamic("capacity")
        batches = groups if masked else 1
        meta_len = groups if masked else capacity

        @T.prim_func
        def kernel(
            Z: T.Tensor((batches, capacity, 2 * INTERMEDIATE), "bfloat16"),
            Meta: T.Tensor((meta_len,), "int32"),
            Route: T.Tensor((batches, capacity), "float32"),
            Y: T.Tensor((batches, capacity, INTERMEDIATE), "bfloat16"),
        ):
            row_tiles = T.ceildiv(capacity, 4)
            with T.Kernel(INTERMEDIATE // 256, row_tiles * batches, threads=256) as (bx, by):
                group = by // row_tiles
                first = (by % row_tiles) * 4
                for i in T.serial(4):
                    row = first + i
                    if row < capacity:
                        if masked:
                            valid = row < Meta[group]
                        else:
                            valid = Meta[row] >= 0
                        if valid:
                            for j in T.Parallel(256):
                                col = bx * 256 + j
                                g = T.min(T.cast(Z[group, row, col], "float32"), SWIGLU_LIMIT)
                                u = T.cast(Z[group, row, INTERMEDIATE + col], "float32")
                                u = T.max(-SWIGLU_LIMIT, T.min(u, SWIGLU_LIMIT))
                                y = (g / (1.0 + T.exp(-g))) * u * Route[group, row]
                                Y[group, row, col] = T.cast(y, "bfloat16")

        return kernel

    return build()


def latency_us(run, *, repeat=24):
    for _ in range(4):
        run()
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        start = perf_counter()
        for _ in range(repeat):
            run()
        torch.cuda.synchronize()
        samples.append((perf_counter() - start) * 1e6 / repeat)
    return round(median(samples), 3)


def event_latency_us(run, *, repeat=24):
    for _ in range(4):
        run()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(5):
        start.record()
        for _ in range(repeat):
            run()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / repeat)
    return round(median(samples), 3)


def make_case(config, groups=LOCAL_EXPERTS):
    layout, capacity, pattern = config
    counts = [pattern[i % len(pattern)] for i in range(groups)]
    count_tensor = torch.tensor(counts, dtype=torch.int32, device="cuda")
    segments = []
    if layout == "masked":
        prefix = (groups, capacity)
        meta = count_tensor
        segments = [(e, (e, slice(0, size))) for e, size in enumerate(counts) if size]
        valid = torch.arange(capacity, device="cuda")[None, :] < meta[:, None]
    else:
        meta = contiguous_row_ids(counts, "cuda")
        prefix = (meta.numel(),)
        valid = meta >= 0
        start = 0
        align = CONTIGUOUS_ALIGNMENT
        for e, size in enumerate(counts):
            if size:
                segments.append((e, slice(start, start + size)))
            start += math.ceil(size / align) * align
    x = torch.randn((*prefix, HIDDEN), dtype=BF16, device="cuda")
    route = torch.rand(prefix, device="cuda")
    return layout, counts, segments, meta, valid, x, route


def make_batch_case(tokens, alignment):
    """Sample six distinct routed experts per token and keep rank zero's rows."""
    rng = Random(4108)
    counts = [0] * LOCAL_EXPERTS
    for _ in range(tokens):
        for expert in rng.sample(range(EXPERTS), 6):
            if expert < LOCAL_EXPERTS:
                counts[expert] += 1
    capacity = align_capacity(max(max(counts), 1), alignment)
    return "masked", capacity, tuple(counts)


def align_capacity(rows, alignment):
    return (rows + alignment - 1) // alignment * alignment


def compare(out, ref, valid, limit=0.007):
    actual, expected = out[valid].float(), ref[valid].float()
    error = actual - expected
    metrics = {
        "relative_l2": float(error.norm() / expected.norm().clamp_min(1e-8)),
        "max_abs": float(error.abs().max()),
    }
    if not torch.isfinite(actual).all().item() or metrics["relative_l2"] > limit:
        raise AssertionError(metrics)
    return metrics


def fp32_reference(x, wg, wd, route, segments, gate_ref, mid_ref, out_ref):
    for expert, pos in segments:
        z = (x[pos].float() @ wg[expert].float().T).to(BF16)
        gate_ref[pos] = z
        g, u = z.float().chunk(2, dim=-1)
        mid = F.silu(g.clamp(max=SWIGLU_LIMIT)) * u.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        mid_ref[pos] = (mid * route[pos][..., None]).to(BF16)
        out_ref[pos] = (mid_ref[pos].float() @ wd[expert].float().T).to(BF16)


def baseline_candidates(x, w, meta, out, layout, expected_m):
    if layout == "contiguous":
        a_scale = torch.ones((x.shape[0],), device=x.device)
        w_scale = torch.ones(w.shape[:2], device=x.device)
        yield "asm1000", lambda: dg.op.m_grouped_w16a16_gemm_nt_contiguous(
            x, w, out, a_scale, w_scale, meta, 1000
        )
        return

    def run_asm(mode, object_name):
        code_object = Path(dg.DEEPGEMM_ASM_DIR) / object_name
        if not code_object.is_file():
            # Some DAS builds exit the process with status zero on a missing .co.
            raise RuntimeError(f"Code object absent on this architecture: {object_name}")
        dg.m_grouped_bf16_gemm_nt_masked(x, w, out, meta, expected_m, {"MODE": mode})

    for mode, shape in ((1000, "256x256x64"), (1001, "256x128x128")):
        object_name = f"deepgemm_groupgemm_masked_bf16_{shape}_TN_BF16_WGM8.co"
        yield f"asm{mode}", lambda mode=mode, object_name=object_name: run_asm(mode, object_name)
    if hasattr(dg, "pack_bf16_masked_weight"):
        try:
            prepared = dg.pack_bf16_masked_weight(w)
            if isinstance(prepared, torch.Tensor):
                packed, config = prepared, {}
            else:
                packed, config = prepared
        except (RuntimeError, ValueError) as exc:
            print(f"Packed BF16 baseline unavailable: {exc}", flush=True)
        else:
            if isinstance(prepared, torch.Tensor):
                yield "packed_default", lambda: dg.m_grouped_bf16_gemm_nt_masked(
                    x, packed, out, meta, expected_m
                )
            for mode in (2000, 2001, 2002):
                cfg = dict(config, MODE=mode)
                yield f"packed{mode}", lambda cfg=cfg: dg.m_grouped_bf16_gemm_nt_masked(
                    x, packed, out, meta, expected_m, cfg
                )
    if hasattr(dg, "m_grouped_bf16_gemm_nt_masked_hipc"):
        packed_hipc = marlin_bf16_masked_weight(w)
        yield "hipc1000", lambda: dg.m_grouped_bf16_gemm_nt_masked_hipc(
            x, packed_hipc, out, meta, expected_m
        )


def select_baseline(candidates, out, ref, valid, name, measure=latency_us):
    measurements = {}
    passing = {}
    winner = None
    for label, run in candidates:
        try:
            out.fill_(float("nan"))
            run()
            compare(out, ref, valid)
            us = measure(run, repeat=12)
            measurements[label] = us
            passing[label] = run
            if winner is None or us < winner[0]:
                winner = (us, label, run)
        except (RuntimeError, AssertionError, ValueError) as exc:
            measurements[label] = str(exc).splitlines()[0][:200]
    if winner is None:
        raise RuntimeError(f"No correct deepgemm-das {name} kernel: {measurements}")
    return winner[1], winner[2], measurements, passing


@lru_cache(maxsize=128)
def compile_error(masked, fused_gate, tile, groups=LOCAL_EXPERTS):
    try:
        _compile(masked, fused_gate, tile, groups)
    except Exception as exc:
        return str(exc).splitlines()[0][:280]
    return None


def select_tile(tiles, fn, out, ref, valid, name, *, masked, fused_gate,
                measure=latency_us, groups=LOCAL_EXPERTS):
    results = []
    for tile in dict.fromkeys(tiles):
        result = {"tile": asdict(tile)}
        try:
            error = compile_error(masked, fused_gate, tile, groups)
            if error is not None:
                raise RuntimeError(error)
            out.fill_(float("nan"))
            fn(tile)
            result["accuracy"] = compare(out, ref, valid)
            if not torch.isnan(out[~valid]).all().item():
                raise AssertionError("Kernel wrote to padding.")
            result["us"] = measure(lambda: fn(tile), repeat=12)
        except Exception as exc:
            result["error"] = str(exc).splitlines()[0][:200]
        results.append(result)
        print(name, result, flush=True)
    passing = [item for item in results if "us" in item]
    if not passing:
        raise RuntimeError(f"No correct TileLang configuration for {name}.")
    winner = min(passing, key=lambda item: item["us"])
    return Tile(**winner["tile"]), results


def pipeline_candidates(m, capacity, gate_default, down_default, aligned_only):
    if m <= 32:
        gate = [
            Tile(16, 64, 64, 128, 2, 2, True),
            Tile(16, 128, 32, 128, 2, 2, True),
            Tile(32, 128, 64, 128),
            Tile(32, 128, 32, 256, 2, 2, True),
        ]
        down_tiles = [Tile(32, 128, 64, 128), Tile(32, 128, 128, 128)]
    else:
        gate = [
            Tile(64, 128, 32, 256, 2, 2, True), Tile(64, 128, 64, 256),
            Tile(128, 128, 32, 512, 2, 2, True), Tile(128, 128, 64, 512),
            Tile(128, 256, 32, 512), Tile(256, 128, 32, 1024),
        ]
        down_tiles = [
            Tile(64, 128, 64, 256, 2, 2, True), Tile(64, 256, 64, 256),
            Tile(128, 256, 32, 512, 2, 2, True),
            Tile(256, 256, 32, 1024, 2, 2, True),
        ]
        if m <= 64:
            gate = [tile for tile in gate if tile.m <= 64]
            down_tiles = [tile for tile in down_tiles if tile.m <= 64]
    layout = dict(m_first=True, trans_c=True, rebase_weights=True)
    registers = Tile(
        32 if m <= 32 else 128, 128, 32, 128 if m <= 32 else 512, 2,
        trans_c=True, register_stages=2, m_first=True,
    )
    if aligned_only:
        if m > 64:
            gate.extend([
                Tile(128, 64, 64, 256, 2, 2, True),
                Tile(128, 64, 64, 512, 2, 2, True),
                Tile(128, 64, 32, 256, 3, 2, True),
                Tile(128, 128, 32, 256, 2, 2, True),
                Tile(128, 128, 64, 256),
                Tile(128, 64, 128, 512),
            ])
            if capacity >= 256:
                gate.extend([
                    Tile(256, 64, 32, 512, 2, 2, True),
                    Tile(256, 64, 64, 512),
                    Tile(256, 128, 32, 1024, 2, 2, True),
                ])
                down_tiles.extend([
                    Tile(256, 128, 32, 512, 2, 2, True),
                    Tile(256, 128, 64, 512),
                ])
        if capacity == 192:
            gate.extend([
                Tile(64, 64, 128, 256),
                Tile(96, 64, 128, 384),
                Tile(96, 128, 64, 384),
            ])
            down_tiles.extend([
                Tile(96, 128, 64, 384),
                Tile(96, 128, 64, 384, lds_output=True),
            ])
        gate = [replace(tile, **layout, aligned_rows=True) for tile in gate if capacity % tile.m == 0]
        down_tiles = [
            replace(tile, **layout, aligned_rows=True)
            for tile in down_tiles if capacity % tile.m == 0
        ]
        if capacity % registers.m == 0:
            aligned_reg = replace(registers, aligned_rows=True, rebase_weights=True)
            down_tiles.extend([aligned_reg, replace(aligned_reg, wave_split=True)])
        return [gate_default, *gate], [down_default, *down_tiles]
    return (
        [gate_default, replace(gate_default, m_first=True),
         *(replace(tile, **layout) for tile in gate)],
        [down_default, replace(down_default, m_first=True),
         *(replace(tile, **layout) for tile in down_tiles),
         registers, replace(registers, wave_split=True)],
    )


def run_case(case, config, wg, wd, *, tune, tiles=None, pipeline_tune=False, aligned_tune=False,
             candidates=None, measure=latency_us, sweep_das_pairs=False, routed_hint=False):
    groups = wg.shape[0]
    layout, counts, segments, meta, valid, x, route = make_case(config, groups)
    prefix = x.shape[:-1]

    def buffer(n):
        return torch.empty((*prefix, n), device="cuda", dtype=BF16)

    gate_ref, mid_ref, out_ref = buffer(2 * INTERMEDIATE), buffer(INTERMEDIATE), buffer(HIDDEN)
    fp32_reference(x, wg, wd, route, segments, gate_ref, mid_ref, out_ref)
    mid, out = buffer(INTERMEDIATE), buffer(HIDDEN)
    expected_m = max(counts)
    route_rows = expected_m if routed_hint else None
    gate_default, down_default = tiles or recommended_tiles(
        layout, prefix[-1], max_rows_per_expert=route_rows, expert_groups=groups,
    )
    if candidates is not None:
        gate_tiles, down_tiles = candidates
    elif pipeline_tune or aligned_tune:
        gate_tiles, down_tiles = pipeline_candidates(
            max(counts), prefix[-1], gate_default, down_default, aligned_tune
        )
    elif tune:
        if layout == "masked":
            m_range = range(16, 65) if max(counts) <= 64 else range(32, 257)
        else:
            m_range = range(32, 257)
        gate_tiles = [tile for tile in GATE_TILES if tile.m in m_range]
        down_tiles = [tile for tile in DOWN_TILES if tile.m in m_range]
    else:
        gate_tiles, down_tiles = (gate_default,), (down_default,)
    gate_tile, tile_gate = select_tile(
        gate_tiles, lambda tile: gate_up(x, wg, meta, route, layout=layout, out=mid, tile=tile),
        mid, mid_ref, valid, "gate_up+" + case, masked=layout == "masked", fused_gate=True,
        measure=measure, groups=groups,
    )
    down_tile, tile_down = select_tile(
        down_tiles, lambda tile: down(mid_ref, wd, meta, layout=layout, out=out, tile=tile),
        out, out_ref, valid, "down+" + case, masked=layout == "masked", fused_gate=False,
        measure=measure, groups=groups,
    )

    gate_base, mid_base, out_base = buffer(2 * INTERMEDIATE), buffer(INTERMEDIATE), buffer(HIDDEN)
    gate_label, baseline_gate, gate_modes, gate_runs = select_baseline(
        baseline_candidates(x, wg, meta, gate_base, layout, expected_m),
        gate_base, gate_ref, valid, "gate_up", measure,
    )
    mid_base[valid] = mid_ref[valid]
    down_label, baseline_down, down_modes, down_runs = select_baseline(
        baseline_candidates(mid_base, wd, meta, out_base, layout, expected_m),
        out_base, out_ref, valid, "down", measure,
    )
    activate = standalone_activation(layout == "masked", groups if layout == "masked" else 1)
    if layout == "masked":
        z3, r2, m3 = gate_base, route, mid_base
    else:
        z3, r2, m3 = gate_base.unsqueeze(0), route.unsqueeze(0), mid_base.unsqueeze(0)

    def baseline_gate_swiglu():
        baseline_gate()
        activate(z3, meta, r2, m3)

    def baseline():
        baseline_gate_swiglu()
        baseline_down()

    das_pairs = {}
    if sweep_das_pairs:
        winner = None
        for gate_mode, down_mode in product(gate_runs, down_runs):
            baseline_gate, baseline_down = gate_runs[gate_mode], down_runs[down_mode]
            key = f"{gate_mode}/{down_mode}"
            try:
                out_base.fill_(float("nan"))
                baseline()
                compare(out_base, out_ref, valid)
                us = measure(baseline, repeat=12)
                das_pairs[key] = us
                if winner is None or us < winner[0]:
                    winner = (us, gate_mode, down_mode)
            except (RuntimeError, AssertionError, ValueError) as exc:
                das_pairs[key] = str(exc).splitlines()[0][:200]
        if winner is None:
            raise RuntimeError(f"No correct DAS gate/down pair: {das_pairs}")
        _, gate_label, down_label = winner
        baseline_gate, baseline_down = gate_runs[gate_label], down_runs[down_label]

    def tilelang_forward():
        return forward(
            x, wg, wd, meta, route, layout=layout, intermediate=mid, out=out,
            gate_tile=None if routed_hint and tiles is None and gate_tile == gate_default else gate_tile,
            down_tile=None if routed_hint and tiles is None and down_tile == down_default else down_tile,
            max_rows_per_expert=route_rows,
        )

    def initial_forward():
        return forward(
            x, wg, wd, meta, route, layout=layout, intermediate=mid, out=out,
            gate_tile=INITIAL_GATE, down_tile=INITIAL_DOWN,
        )

    baseline()
    baseline_accuracy = compare(out_base, out_ref, valid)
    tilelang_forward()
    final_accuracy = compare(out, out_ref, valid)
    stage_accuracy = compare(mid, mid_ref, valid)
    tl_total, baseline_total = measure(tilelang_forward), measure(baseline)
    initial_total = measure(initial_forward)
    row = {
        "case": case, "layout": layout,
        "valid_rows": sum(counts), "storage_rows": valid.numel(),
        "max_rows_per_expert": max(counts),
        "active_experts": sum(count > 0 for count in counts),
        "expert_groups": groups,
        "x_stride": x.stride(), "gate_weight_stride": wg.stride(), "down_weight_stride": wd.stride(),
        "gate_output_stride": mid.stride(), "down_output_stride": out.stride(),
        "rows_per_expert": counts,
        "gate_tile": asdict(gate_tile), "down_tile": asdict(down_tile),
        "tilelang_gate_sweep": tile_gate, "tilelang_down_sweep": tile_down,
        "deepgemm_gate_mode": gate_label, "deepgemm_down_mode": down_label,
        "deepgemm_raw_gate_modes_us": gate_modes, "deepgemm_raw_down_modes_us": down_modes,
        "deepgemm_full_pairs_us": das_pairs,
        "tilelang_gate_swiglu_us": measure(
            lambda: gate_up(x, wg, meta, route, layout=layout, out=mid, tile=gate_tile)
        ),
        "tilelang_down_us": measure(
            lambda: down(mid, wd, meta, layout=layout, out=out, tile=down_tile)
        ),
        "deepgemm_gate_swiglu_us": measure(baseline_gate_swiglu),
        "deepgemm_down_us": measure(baseline_down),
        "tilelang_total_us": tl_total, "deepgemm_total_us": baseline_total,
        "tilelang_initial_total_us": initial_total,
        "speedup": round(baseline_total / tl_total, 4),
        "gate_accuracy": stage_accuracy,
        "tilelang_accuracy": final_accuracy, "deepgemm_accuracy": baseline_accuracy,
    }
    print(json.dumps(row), flush=True)
    return row


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    case_args = parser.add_mutually_exclusive_group()
    case_args.add_argument("--cases", nargs="+", choices=CASES)
    case_args.add_argument("--masked-m", nargs="+", type=int, metavar="M",
                           help="Test masked capacity M with exactly M valid rows per expert.")
    case_args.add_argument("--masked-batch", nargs="+", type=int, metavar="TOKENS",
                           help="Simulate top-6 routing, keeping one EP8 rank's rows.")
    case_args.add_argument("--case-file", type=Path,
                           help="Read explicit name, layout, capacity and expert row counts from JSON.")
    parser.add_argument("--capacity-align", type=int, default=1, metavar="ROWS",
                        help="Round masked capacity up while keeping valid row counts unchanged.")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--pipeline-tune", action="store_true",
                        help="Benchmark M-first scheduling, LDS overlap and wave scheduling.")
    parser.add_argument("--aligned-tune", action="store_true",
                        help="Benchmark tile-aligned activation loads on masked expert buffers.")
    parser.add_argument("--from-sweep", nargs="+", type=Path,
                        help="Replay the winning tiles from earlier tuning results.")
    parser.add_argument("--gpu-events", action="store_true",
                        help="Measure with GPU events.")
    parser.add_argument("--sweep-das-pairs", action="store_true",
                        help="Select the fastest correct DAS gate/down pair on the complete MoE path.")
    parser.add_argument("--routed-hint", action="store_true",
                        help="Exercise forward's known-largest-expert-load dispatch.")
    parser.add_argument("--das-revision", help="Source revision of the imported DAS build.")
    parser.add_argument("--pci-bus", type=lambda value: int(value, 16),
                        help="Require this PCI bus before creating a GPU workload.")
    parser.add_argument("--out", type=Path, default=Path("benchmark.json"))
    args = parser.parse_args()
    if args.capacity_align < 1:
        parser.error("--capacity-align requires a positive row alignment")
    if args.capacity_align != 1 and not (args.masked_m or args.masked_batch):
        parser.error("--capacity-align requires --masked-m or --masked-batch")
    if sum(bool(x) for x in (args.from_sweep, args.tune, args.pipeline_tune, args.aligned_tune)) > 1:
        parser.error("Select one of --tune, --pipeline-tune, --aligned-tune or --from-sweep")
    if args.masked_m:
        if any(m < 1 for m in args.masked_m):
            parser.error("--masked-m requires positive M values")
        cases = {
            f"masked_m{m}": ("masked", align_capacity(m, args.capacity_align), (m,))
            for m in args.masked_m
        }
    elif args.masked_batch:
        if any(batch < 1 for batch in args.masked_batch):
            parser.error("--masked-batch requires positive token counts")
        cases = {
            f"masked_batch{batch}": make_batch_case(batch, args.capacity_align)
            for batch in args.masked_batch
        }
    elif args.case_file:
        cases = {}
        for entry in json.loads(args.case_file.read_text(encoding="utf-8")):
            name = entry["name"]
            layout, capacity, counts = (entry[key] for key in ("layout", "capacity", "rows_per_expert"))
            if (
                name in cases or layout not in ("masked", "contiguous")
                or not 1 <= len(counts) <= LOCAL_EXPERTS
                or any(not isinstance(count, int) or count < 0 for count in counts)
                or not any(counts)
                or (layout == "masked" and max(counts) > capacity)
                or (layout == "contiguous" and capacity != 0)
            ):
                parser.error(f"Invalid explicit case {name}.")
            cases[name] = (layout, capacity, tuple(counts))
        if not cases:
            parser.error("The case file must contain at least one case.")
    else:
        cases = {case: CASES[case] for case in (args.cases or CASES)}
    if (args.pipeline_tune or args.aligned_tune) and any(config[0] != "masked" for config in cases.values()):
        parser.error("Pipeline experiments require masked workloads")
    selected = {}
    for path in args.from_sweep or []:
        for case in json.loads(path.read_text(encoding="utf-8"))["cases"]:
            selected[case["case"]] = (Tile(**case["gate_tile"]), Tile(**case["down_tile"]))
    device = torch.cuda.get_device_properties(0)
    if args.pci_bus is not None and device.pci_bus_id != args.pci_bus:
        parser.error(f"Expected PCI bus {args.pci_bus:02x}, got {device.pci_bus_id:02x}.")
    print(device, flush=True)
    torch.manual_seed(4108)
    wg = torch.randn((LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN), dtype=BF16, device="cuda")
    wd = torch.randn((LOCAL_EXPERTS, HIDDEN, INTERMEDIATE), dtype=BF16, device="cuda")
    wg.mul_(0.03)
    wd.mul_(0.02)
    measure = event_latency_us if args.gpu_events else latency_us
    das_module = Path(dg.op.__file__)
    output = {
        "pci_bus": f"{device.pci_bus_id:02x}:00.0",
        "arch": device.gcnArchName.split(":")[0],
        "tilelang": tilelang.__version__,
        "torch": torch.__version__,
        "das": {
            "revision": args.das_revision,
            "module": str(das_module),
            "module_sha256": sha256(das_module.read_bytes()).hexdigest(),
        },
        "timing": (
            "Median of five GPU event batches with preallocated buffers and weights."
            if args.gpu_events else
            "Median of five synchronized wall-clock batches; allocation, compile and weight packing excluded."
        ),
        "tilelang_routed_hint": args.routed_hint,
        "cases": [],
    }
    for case, config in cases.items():
        groups = len(config[2]) if args.case_file else LOCAL_EXPERTS
        output["cases"].append(
            run_case(case, config, wg[:groups], wd[:groups], tune=args.tune, tiles=selected.get(case),
                     pipeline_tune=args.pipeline_tune, aligned_tune=args.aligned_tune, measure=measure,
                     sweep_das_pairs=args.sweep_das_pairs, routed_hint=args.routed_hint)
        )
        args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
