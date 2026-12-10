"""Check the dual-card B.1 modes and full-path paired benchmark artifacts."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


DAS_REVISION = "3910d3a89dcde925639e9997cb930370f00d2066"
DAS_MODULE = "b7b2209a841436b9cf6e3e9e71bc977076133d9cc8d241e504079e4493f33914"
DAS_CONTIGUOUS_CODE_OBJECT = "1a93ae1148dbf7359f3b243893bced86f64a226748741b0a065d13029493e66c"
PCI = {4: "85:00.0", 5: "b5:00.0"}


def accuracy(metrics):
    return (
        math.isfinite(metrics["max_abs"]) and metrics["max_abs"] >= 0
        and 0 <= metrics["relative_l2"] <= 0.007
    )


def index(rows, key, names):
    by_name = {r[key]: r for r in rows}
    if len(rows) != len(names) or set(by_name) != set(names):
        raise ValueError("The benchmark does not contain exactly the specification cases.")
    return by_name


def validate(directory, cases, card, pairs, eager_only):
    def read(name):
        return json.loads((directory / f"{name}_hcu{card}.json").read_text(encoding="utf-8"))

    if not eager_only and (directory / f"audit_hcu{card}.exit").read_text().strip() != "0":
        raise ValueError(f"Card {card + 1} did not finish the audit successfully.")
    source = read("modes")
    assert source["arch"] == "gfx936" and source["pci_bus"] == PCI[card]
    assert source["tilelang_routed_hint"]
    assert source["das"]["revision"] == DAS_REVISION and source["das"]["module_sha256"] == DAS_MODULE
    selected = index(source["cases"], "case", cases)
    for name, spec in cases.items():
        mode = selected[name]
        assert mode["layout"] == spec["layout"] and mode["rows_per_expert"] == spec["rows_per_expert"]
        assert all(accuracy(mode[key]) for key in ("gate_accuracy", "tilelang_accuracy", "deepgemm_accuracy"))
        assert mode["gate_weight_stride"][-1] == mode["down_weight_stride"][-1] == 1
        pair = f'{mode["deepgemm_gate_mode"]}/{mode["deepgemm_down_mode"]}'
        times = mode["deepgemm_full_pairs_us"]
        assert times[pair] == min(t for t in times.values() if isinstance(t, (float, int)))

    result = {}
    for kind in (("eager",) if eager_only else ("eager", "graph")):
        rows = index(read(kind), "case", cases)
        for name, row in rows.items():
            assert row["pci_bus"] == PCI[card] and row["graph_replay"] == (kind == "graph")
            assert row["das_modes"] == [selected[name]["deepgemm_gate_mode"], selected[name]["deepgemm_down_mode"]]
            assert accuracy(row["accuracy_against_das"])
            if kind == "graph" and cases[name]["layout"] == "contiguous":
                assert row["das_graph_reference"] == "asm1000_with_preallocated_arguments"
                assert row["das_code_object_sha256"] == DAS_CONTIGUOUS_CODE_OBJECT
            assert len(row["samples_us"]) == pairs
            differences = []
            for sample in row["samples_us"]:
                tilelang, das = sample["tilelang_us"], sample["das_us"]
                assert math.isfinite(tilelang) and math.isfinite(das) and min(tilelang, das) > 0
                differences.append(round(das - tilelang, 3))
            assert median(differences) == row["median_diff_us"]
            assert sum(d > 0 for d in differences) == row["tilelang_faster_pairs"]
        result[kind] = {
            "wins": sum(row["median_diff_us"] > 0 for row in rows.values()),
            "gaps_us": {name: round(-row["median_diff_us"], 3) for name, row in rows.items()
                        if row["median_diff_us"] <= 0},
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--pairs", type=int, default=48)
    parser.add_argument("--eager-only", action="store_true")
    args = parser.parse_args()
    specs = json.loads(args.cases.read_text(encoding="utf-8"))
    cases = {r["name"]: r for r in specs}
    assert len(cases) == len(specs) == 28
    result = {PCI[card]: validate(args.directory, cases, card, args.pairs, args.eager_only) for card in PCI}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
