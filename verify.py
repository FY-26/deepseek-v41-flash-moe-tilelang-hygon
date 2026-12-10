"""Validate hidden sizes, clipping, routing weights and untouched padding on an HCU."""

import argparse

import torch
import torch.nn.functional as F

from moe import CONTIGUOUS_ALIGNMENT, HIDDEN, INTERMEDIATE, LOCAL_EXPERTS, contiguous_row_ids, forward, local_expert_range


def check_mask_graph_replay(gate_weights, down_weights, capacity):
    groups = gate_weights.shape[0]
    device = gate_weights.device
    counts = torch.full((groups,), capacity, dtype=torch.int32, device=device)
    x = torch.randn((groups, capacity, HIDDEN), dtype=torch.bfloat16, device=device)
    route = torch.rand((groups, capacity), device=device)
    mid = torch.empty((groups, capacity, INTERMEDIATE), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(x)

    def launch():
        forward(x, gate_weights, down_weights, counts, route,
                layout="masked", intermediate=mid, out=out)

    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()

    changed = [((47 * index + 1) % capacity) for index in range(groups)]
    if groups > 1:
        changed[-1] = 0
    counts.copy_(torch.tensor(changed, dtype=counts.dtype, device=device))
    mid.fill_(float("nan"))
    out.fill_(float("nan"))
    graph.replay()
    valid = torch.arange(capacity, device=device)[None, :] < counts[:, None]
    expected = forward(x, gate_weights, down_weights, counts, route, layout="masked")
    torch.testing.assert_close(out[valid], expected[valid], rtol=0, atol=0)
    assert torch.isnan(mid[~valid]).all() and torch.isnan(out[~valid]).all()
    print(f"masked graph replay with E={groups}, C={capacity} and changed counts: PASS", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=("masked", "contiguous", "both"), default="both")
    parser.add_argument("--groups", type=int, default=LOCAL_EXPERTS)
    parser.add_argument("--masked-capacities", type=int, nargs="+")
    parser.add_argument("--graph-replay", action="store_true")
    parser.add_argument("--pci-bus", type=lambda value: int(value, 16))
    args = parser.parse_args()
    if not 1 <= args.groups <= LOCAL_EXPERTS:
        parser.error("--groups must be between 1 and 48.")
    if args.masked_capacities and any(capacity <= 0 for capacity in args.masked_capacities):
        parser.error("--masked-capacities values must be positive.")
    device = torch.device("cuda", 0)
    properties = torch.cuda.get_device_properties(device)
    if args.pci_bus is not None and properties.pci_bus_id != args.pci_bus:
        parser.error(f"Expected PCI bus {args.pci_bus:02x}, got {properties.pci_bus_id:02x}.")
    print(f"HCU PCI bus {properties.pci_bus_id:02x}:00.0")
    torch.manual_seed(430)
    bf = torch.bfloat16
    assert list(local_expert_range(7)) == list(range(336, 384))
    gate_weights = torch.randn(
        (args.groups, 2 * INTERMEDIATE, HIDDEN), dtype=bf, device=device
    ).mul_(0.13)
    down_weights = torch.randn(
        (args.groups, HIDDEN, INTERMEDIATE), dtype=bf, device=device
    ).mul_(0.02)
    cases = []
    if args.layout in ("masked", "both"):
        capacities = args.masked_capacities or (16, 32, 37, 64, 96, 128, 192, 256)
        cases.extend(("masked", capacity) for capacity in capacities)
    if args.layout in ("contiguous", "both"):
        cases.extend(("contiguous", capacity) for capacity in (16, 32, 37))
    for layout, capacity in cases:
        counts = [0] * args.groups
        for expert, count in [(1, 1), (5, 17), (7, capacity - 5), (args.groups - 1, capacity)]:
            if expert >= args.groups:
                continue
            counts[expert] = max(0, min(count, capacity))
        if layout == "masked":
            prefix = (args.groups, capacity)
            meta = torch.tensor(counts, dtype=torch.int32, device=device)
            segments = [(e, (e, slice(0, c))) for e, c in enumerate(counts) if c]
            invalid = torch.arange(prefix[1], device=device)[None, :] >= meta[:, None]
        else:
            meta = contiguous_row_ids(counts, device)
            prefix = (meta.numel(),)
            segments = [(e, meta == e) for e, c in enumerate(counts) if c]
            invalid = meta < 0
        x = torch.randn((*prefix, HIDDEN), dtype=bf, device=device)
        route = torch.rand(prefix, device=device)
        inter = torch.full((*prefix, INTERMEDIATE), float("nan"), dtype=bf, device=device)
        y = torch.full((*prefix, HIDDEN), float("nan"), dtype=bf, device=device)
        def run():
            return forward(
                x, gate_weights, down_weights, meta, route, layout=layout, intermediate=inter, out=y,
                max_rows_per_expert=capacity if layout == "contiguous" else None,
            )

        run()
        clipped = 0
        for expert, pos in segments:
            gate, up = (x[pos].float() @ gate_weights[expert].float().T).to(bf).float().chunk(2, -1)
            clipped += ((gate > 10) | (up.abs() > 10)).sum().item()
            ref = (F.silu(gate.clamp(max=10)) * up.clamp(-10, 10) * route[pos][..., None]).to(bf)
            expected = (ref.float() @ down_weights[expert].float().T).to(bf)
            # Rounding both BF16 projections can shift the product by two BF16 steps.
            torch.testing.assert_close(inter[pos], ref, atol=0.04, rtol=0.016)
            stage_error = (inter[pos].float() - ref.float()).norm() / ref.float().norm()
            assert stage_error.item() < 0.002
            torch.testing.assert_close(y[pos], expected, atol=0.09, rtol=0.012)
        assert clipped > 0
        assert torch.isnan(inter[invalid]).all() and torch.isnan(y[invalid]).all()
        if layout == "masked":
            y.fill_(float("nan"))
            inter.fill_(float("nan"))
            forward(
                x, gate_weights, down_weights, torch.zeros_like(meta), route, layout=layout,
                intermediate=inter, out=y,
            )
            assert torch.isnan(inter).all() and torch.isnan(y).all()
        else:
            empty = forward(
                x[:0], gate_weights, down_weights, meta[:0], route[:0], layout=layout
            )
            assert empty.shape == (0, HIDDEN)
            if args.graph_replay and capacity <= 32:
                original = y.clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    run()
                suffix = torch.arange(meta.numel(), device=device) % CONTIGUOUS_ALIGNMENT >= 8
                meta.masked_fill_(suffix, -1)
                inter.fill_(float("nan"))
                y.fill_(float("nan"))
                graph.replay()
                valid = meta >= 0
                torch.testing.assert_close(y[valid], original[valid], rtol=0, atol=0)
                assert torch.isnan(inter[~valid]).all() and torch.isnan(y[~valid]).all()
                print(f"contiguous graph replay with C={capacity} and shortened expert segments: PASS", flush=True)
        print(f"{layout} C={capacity}: PASS, {sum(counts)} valid rows, "
              f"{clipped} clipped elements", flush=True)
    if args.graph_replay:
        for capacity in args.masked_capacities or (16, 192, 256):
            check_mask_graph_replay(gate_weights, down_weights, capacity)


if __name__ == "__main__":
    main()
