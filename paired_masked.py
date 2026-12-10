"""Alternate TileLang and DAS on the same B.1 tensors."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median

import torch

from bench import BF16, baseline_candidates, compare, make_case, standalone_activation
from moe import HIDDEN, INTERMEDIATE, Tile, forward, recommended_tiles


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-file", type=Path, required=True)
    parser.add_argument("--baseline-file", type=Path, required=True)
    parser.add_argument("--case", nargs="+", help="Cases to compare. Defaults to all cases in the file.")
    parser.add_argument("--pci-bus", type=lambda value: int(value, 16), required=True)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--previous-orders", type=Path)
    parser.add_argument("--previous-down-option", action="append", default=[],
                        choices=("adaptive_down_ilp", "transpose_adaptive_down"))
    parser.add_argument("--previous-gate-ilp-off", action="store_true")
    parser.add_argument("--previous-down-order", action="store_true")
    parser.add_argument("--previous-gate-order", action="store_true")
    parser.add_argument("--previous-gate-tile", type=Path)
    parser.add_argument("--previous-down-tile", type=Path)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--contiguous-asm-graph", type=Path,
                        help="HIP launcher with preallocated arguments for the DAS asm1000 code object.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.pairs < 2:
        parser.error("--pairs must be at least 2.")
    props = torch.cuda.get_device_properties(0)
    if props.pci_bus_id != args.pci_bus or props.gcnArchName.split(":")[0] != "gfx936":
        parser.error("Expected the specified gfx936 card.")
    cases = {r["name"]: r for r in json.loads(args.case_file.read_text())}
    modes = {r["case"]: r for r in json.loads(args.baseline_file.read_text())["cases"]}
    selected = args.case or list(cases)
    if args.graph and any(cases[name]["layout"] == "contiguous" for name in selected):
        if not args.contiguous_asm_graph:
            parser.error("DAS asm1000 allocates during capture. Supply --contiguous-asm-graph for contiguous graph timing.")
        if not args.contiguous_asm_graph.is_file():
            parser.error("The contiguous ASM graph launcher library is missing.")
    previous_orders = json.loads(args.previous_orders.read_text()) if args.previous_orders else {}
    previous_gate_tiles = json.loads(args.previous_gate_tile.read_text()) if args.previous_gate_tile else {}
    previous_down_tiles = json.loads(args.previous_down_tile.read_text()) if args.previous_down_tile else {}
    results = []
    for name in selected:
        entry = cases[name]
        layout = entry["layout"]
        masked = layout == "masked"
        rows = entry["rows_per_expert"]
        groups = len(rows)
        torch.manual_seed(4108)
        wg = torch.randn((groups, 2 * INTERMEDIATE, HIDDEN), device="cuda", dtype=BF16).mul_(0.03)
        wd = torch.randn((groups, HIDDEN, INTERMEDIATE), device="cuda", dtype=BF16).mul_(0.02)
        _, _, _, meta, valid, x, route = make_case((layout, entry["capacity"], rows), groups)
        z = torch.empty((*x.shape[:-1], 2 * INTERMEDIATE), device="cuda", dtype=BF16)
        mid_tl = torch.empty((*x.shape[:-1], INTERMEDIATE), device="cuda", dtype=BF16)
        mid_das = torch.empty_like(mid_tl)
        y_tl = torch.empty_like(x)
        y_das = torch.empty_like(x)
        max_rows = max(rows)
        gate_mode, down_mode = (modes[name][key] for key in ("deepgemm_gate_mode", "deepgemm_down_mode"))
        gate = next(fn for key, fn in baseline_candidates(x, wg, meta, z, layout, max_rows) if key == gate_mode)
        down = next(fn for key, fn in baseline_candidates(mid_das, wd, meta, y_das, layout, max_rows)
                    if key == down_mode)
        activate = standalone_activation(masked, groups if masked else 1)
        gate_output, route_tensor, das_activation = (z, route, mid_das) if masked else (
            z.unsqueeze(0), route.unsqueeze(0), mid_das.unsqueeze(0))

        def tl_run():
            forward(x, wg, wd, meta, route, layout=layout, intermediate=mid_tl,
                    out=y_tl, max_rows_per_expert=max_rows)

        def das_run():
            gate()
            activate(gate_output, meta, route_tensor, das_activation)
            down()

        mid_tl.fill_(float("nan"))
        y_tl.fill_(float("nan"))
        for _ in range(4):
            tl_run()
            das_run()
        torch.cuda.synchronize()
        error = compare(y_tl, y_das, valid)
        if not torch.isnan(mid_tl[~valid]).all().item() or not torch.isnan(y_tl[~valid]).all().item():
            raise AssertionError(f"{name} wrote into TileLang padding.")
        graph_code_sha256 = None
        if args.graph and not masked:
            from das_contiguous_graph import ContiguousAsmGraph

            assert (gate_mode, down_mode) == ("asm1000", "asm1000")
            gate_expected = z[valid].clone()
            final_expected = y_das[valid].clone()
            gate = ContiguousAsmGraph(args.contiguous_asm_graph, x, wg, meta, z)
            down = ContiguousAsmGraph(args.contiguous_asm_graph, mid_das, wd, meta, y_das)
            assert gate.code_sha256 == down.code_sha256
            graph_code_sha256 = gate.code_sha256
            z.fill_(float("nan"))
            y_das.fill_(float("nan"))
            das_run()
            assert torch.equal(z[valid], gate_expected)
            assert torch.equal(y_das[valid], final_expected)
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        def timed(run):
            if not args.graph:
                return run
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            return graph.replay

        tilelang_timed, das_timed = timed(tl_run), timed(das_run)

        def measure(run):
            begin.record()
            for _ in range(12):
                run()
            end.record()
            end.synchronize()
            return round(begin.elapsed_time(end) * 1000 / 12, 3)

        pairs = []
        for batch in range(args.pairs):
            if batch % 2:
                tl_us, das_us = measure(tilelang_timed), measure(das_timed)
            else:
                das_us, tl_us = measure(das_timed), measure(tilelang_timed)
            pairs.append({"tilelang_us": tl_us, "das_us": das_us})
        differences = [round(row["das_us"] - row["tilelang_us"], 3) for row in pairs]
        result = {
            "case": name, "pci_bus": f"{args.pci_bus:02x}:00.0",
            "graph_replay": args.graph,
            "das_modes": [gate_mode, down_mode], "accuracy_against_das": error,
            "median_diff_us": median(differences), "tilelang_faster_pairs": sum(d > 0 for d in differences),
            "samples_us": pairs,
        }
        if graph_code_sha256 is not None:
            assert torch.equal(z[valid], gate_expected)
            assert torch.equal(y_das[valid], final_expected)
            result["das_graph_reference"] = "asm1000_with_preallocated_arguments"
            result["das_code_object_sha256"] = graph_code_sha256
        compared_config = (args.previous_down_option or args.previous_gate_ilp_off or args.previous_down_order or
                           args.previous_gate_order or name in previous_gate_tiles or name in previous_down_tiles)
        if name in previous_orders or compared_config:
            if not masked:
                parser.error(f"{name} must use the masked layout to compare a previous tile.")
            gate_tile, down_tile = recommended_tiles(layout, entry["capacity"], expert_groups=groups,
                                                     max_rows_per_expert=max_rows)
            if name in previous_gate_tiles:
                gate_tile = Tile(**previous_gate_tiles[name])
            if name in previous_down_tiles:
                down_tile = Tile(**previous_down_tiles[name])
            gate_order, down_order = previous_orders.get(name, (gate_tile.k_order, down_tile.k_order))
            gate_tile = replace(gate_tile, k_order=gate_order)
            if args.previous_gate_ilp_off:
                gate_tile = replace(gate_tile, gate_ilp=False)
            if args.previous_gate_order:
                gate_tile = replace(gate_tile, gate_expert_stride=1)
            down_tile = replace(down_tile, k_order=down_order,
                                **dict.fromkeys(args.previous_down_option, False))
            if args.previous_down_order:
                down_tile = replace(down_tile, down_expert_stride=1, down_k_stride=1)

            def previous_run():
                forward(x, wg, wd, meta, route, layout=layout, intermediate=mid_tl, out=y_tl,
                        gate_tile=gate_tile, down_tile=down_tile, max_rows_per_expert=max_rows)

            previous_run()
            compare(y_tl, y_das, valid)
            previous_timed = timed(previous_run)
            changes = []
            for batch in range(args.pairs):
                if batch % 2:
                    previous_us, current_us = measure(previous_timed), measure(tilelang_timed)
                else:
                    current_us, previous_us = measure(tilelang_timed), measure(previous_timed)
                changes.append({"previous_us": previous_us, "current_us": current_us})
            gains = [row["previous_us"] - row["current_us"] for row in changes]
            if compared_config:
                result["median_previous_gain_us"] = median(gains)
                result["wins_against_previous"] = sum(gain > 0 for gain in gains)
                result["previous_samples_us"] = changes
            else:
                result["median_k_gain_us"] = median(gains)
                result["new_order_faster_pairs"] = sum(gain > 0 for gain in gains)
                result["k_order_samples_us"] = changes
        results.append(result)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
