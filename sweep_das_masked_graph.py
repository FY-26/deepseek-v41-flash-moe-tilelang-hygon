"""Screen every available DAS BF16 mode pair using full-path graph replay."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import median

import torch

from bench import BF16, baseline_candidates, compare, fp32_reference, make_case, standalone_activation
from moe import HIDDEN, INTERMEDIATE, forward


def capture(run):
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    return graph


def paired(first, second, pairs, repeat=12):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    def measure(run):
        begin.record()
        for _ in range(repeat):
            run()
        end.record()
        end.synchronize()
        return round(begin.elapsed_time(end) * 1000 / repeat, 3)

    result = []
    for pair in range(pairs):
        if pair % 2:
            a, b = measure(first), measure(second)
        else:
            b, a = measure(second), measure(first)
        result.append([a, b])
    return {"median_first_us": median(a for a, _ in result), "median_second_us": median(b for _, b in result),
            "median_first_gain_us": median(round(b - a, 3) for a, b in result), "samples_us": result}


def one_case(spec, previous, screen_pairs, confirm_pairs):
    rows, capacity = spec["rows_per_expert"], spec["capacity"]
    groups = len(rows)
    torch.manual_seed(4108)
    wg = torch.randn((groups, 2 * INTERMEDIATE, HIDDEN), device="cuda", dtype=BF16).mul_(0.03)
    wd = torch.randn((groups, HIDDEN, INTERMEDIATE), device="cuda", dtype=BF16).mul_(0.02)
    _, _, segments, counts, valid, x, route = make_case(("masked", capacity, rows), groups)
    z = torch.empty((*x.shape[:-1], 2 * INTERMEDIATE), device=x.device, dtype=BF16)
    mid = torch.empty((*x.shape[:-1], INTERMEDIATE), device=x.device, dtype=BF16)
    output = torch.empty_like(x)
    mid_ref, out_ref = torch.empty_like(mid), torch.empty_like(x)
    fp32_reference(x, wg, wd, route, segments, z, mid_ref, out_ref)
    gate_modes = dict(baseline_candidates(x, wg, counts, z, "masked", max(rows)))
    down_modes = dict(baseline_candidates(mid, wd, counts, output, "masked", max(rows)))
    activation = standalone_activation(True, groups)

    def full(gate, down):
        gate_modes[gate]()
        activation(z, counts, route, mid)
        down_modes[down]()

    def capture_modes(modes):
        gate, down = modes
        return capture(lambda: full(gate, down))

    selected = previous["deepgemm_gate_mode"], previous["deepgemm_down_mode"]
    plate = capture_modes(selected)
    screening = {}
    graphs = {selected: plate}
    for combo in product(gate_modes, down_modes):
        label = "/".join(combo)
        if combo == selected:
            screening[label] = {"delta_us": 0.0, "previous_reference": True}
            continue
        try:
            output.fill_(float("nan"))
            graph = capture_modes(combo)
            graph.replay()
            quality = compare(output, out_ref, valid)
            comparison = paired(graph.replay, plate.replay, screen_pairs, repeat=8)
            screening[label] = {"delta_us": comparison["median_first_gain_us"], "accuracy": quality,
                                "comparison": comparison}
            graphs[combo] = graph
        except (AssertionError, RuntimeError, ValueError) as exc:
            screening[label] = {"failure": str(exc)}
    ranked = max(graphs, key=lambda mode: screening["/".join(mode)]["delta_us"])
    confirmation = paired(graphs[ranked].replay, plate.replay, confirm_pairs) if ranked != selected else None
    chosen = ranked if confirmation and confirmation["median_first_gain_us"] > 0 else selected

    mid_tl, out_tl = torch.empty_like(mid), torch.empty_like(output)
    mid_tl.fill_(float("nan"))
    out_tl.fill_(float("nan"))

    def ours():
        forward(x, wg, wd, counts, route, layout="masked", intermediate=mid_tl,
                out=out_tl, max_rows_per_expert=max(rows))

    ours()
    error = compare(out_tl, out_ref, valid)
    assert torch.isnan(mid_tl[~valid]).all().item() and torch.isnan(out_tl[~valid]).all().item()
    graph = capture(ours)
    result = paired(graph.replay, graphs[chosen].replay, confirm_pairs)
    return {
        "case": spec["name"],
        "original_modes": selected,
        "screened_fastest": ranked,
        "chosen_modes": chosen,
        "screen": screening,
        "fastest_vs_original": confirmation,
        "tl_accuracy": error,
        "tl_vs_fastest": result,
    }


@torch.inference_mode()
def main():
    import deepgemm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--modes", required=True, type=Path)
    parser.add_argument("--pci-bus", required=True, type=lambda value: int(value, 16))
    parser.add_argument("--screen-pairs", default=8, type=int)
    parser.add_argument("--confirm-pairs", default=64, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if min(args.screen_pairs, args.confirm_pairs) < 2:
        parser.error("Use at least two pairs for both phases.")
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx936" or props.pci_bus_id != args.pci_bus:
        parser.error("Run only on the specified gfx936 device.")
    modes = json.loads(args.modes.read_text())
    digest = hashlib.sha256(Path(deepgemm.op.__file__).read_bytes()).hexdigest()
    if digest != modes["das"]["module_sha256"] or modes["pci_bus"] != f"{args.pci_bus:02x}:00.0":
        parser.error("The DAS binary or PCI bus differs from the recorded benchmark.")
    prior = {entry["case"]: entry for entry in modes["cases"]}
    results = []
    for spec in json.loads(args.cases.read_text()):
        if spec["layout"] != "masked":
            continue
        result = one_case(spec, prior[spec["name"]], args.screen_pairs, args.confirm_pairs)
        results.append(result)
        payload = {"pci_bus": modes["pci_bus"], "das": modes["das"], "cases": results}
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(spec["name"], result["original_modes"], result["chosen_modes"],
              round(result["tl_vs_fastest"]["median_first_gain_us"], 3), flush=True)


if __name__ == "__main__":
    main()
