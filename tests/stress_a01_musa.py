# SPDX-License-Identifier: LGPL-3.0-or-later
"""Real A01 10x108 / 15x72 S5000 stress benchmark for V22 + CSR ops."""

import argparse
import json
import statistics
import time

import numpy as np
import torch
import torch_musa  # noqa: F401

from musa_ops import build_v22_graph, segment_reduce_csr, v22_mask
from musa_ops.csr import _reduce_musa, make_csr, validate_csr_view


SHIFTS = [(0, 0, 0)] + [
    (i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
    if (i, j, k) != (0, 0, 0)
]


def load_a01(path, device):
    with np.load(path, allow_pickle=False) as archive:
        coord = archive["coord"].astype(np.float64)
        cell = archive["cell"].astype(np.float64)
        atype = archive["atype"]
        expected_edges = int(archive["col_idx"].shape[0])
    frames, nloc, _ = coord.shape
    shifts = np.asarray(SHIFTS, dtype=np.float64)
    xyz = np.concatenate(
        [
            coord + np.einsum("i,fij->fj", shift, cell)[:, None, :]
            for shift in shifts
        ],
        axis=1,
    )
    # coord is [F, N, 3]; each shifted image contributes one [F, 1, 3] slice.
    if xyz.shape != (frames, len(SHIFTS) * nloc, 3):
        raise RuntimeError(f"unexpected extended shape {xyz.shape}")
    types = np.tile(atype, (1, len(SHIFTS))).astype(np.int64)
    owner = np.tile(np.arange(nloc, dtype=np.int64), (frames, len(SHIFTS)))
    return (
        torch.tensor(xyz, dtype=torch.float32, device=device),
        torch.tensor(types, dtype=torch.int64, device=device),
        torch.tensor(owner, dtype=torch.int64, device=device),
        nloc,
        expected_edges,
    )


def bench(fn, warmup=8, repeats=64):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    start_event = torch.musa.Event(enable_timing=True)
    end_event = torch.musa.Event(enable_timing=True)
    start_event.record()
    wall_start = time.perf_counter()
    for _ in range(repeats):
        fn()
    end_event.record()
    torch.musa.synchronize()
    wall_us = (time.perf_counter() - wall_start) * 1.0e6 / repeats
    device_us = start_event.elapsed_time(end_event) * 1.0e3 / repeats
    return {"host_wall_us": wall_us, "device_event_us": device_us}


def abba(fn, rounds=6):
    samples = [bench(fn) for _ in range(rounds)]
    return {
        "median_host_wall_us": statistics.median(x["host_wall_us"] for x in samples),
        "median_device_event_us": statistics.median(x["device_event_us"] for x in samples),
        "rounds": samples,
    }


def run_case(name, path, device, cutoff):
    xyz, types, owner, nloc, expected_edges = load_a01(path, device)
    frames = int(xyz.shape[0])
    nall = int(xyz.shape[1])
    mask = v22_mask(xyz, types, nloc, cutoff)
    mask_edges = int(mask.sum().item())
    graph = build_v22_graph(xyz, types, owner, nloc, cutoff)
    edges = int(graph.edge_index.shape[1])
    if not torch.equal(mask.reshape(-1), v22_mask(xyz, types, nloc, cutoff).reshape(-1)):
        raise RuntimeError("mask repeatability failed")
    if mask_edges != expected_edges or edges != expected_edges:
        raise RuntimeError(
            f"edge mismatch: mask={mask_edges} graph={edges} expected={expected_edges}"
        )
    dst = graph.edge_index[1].contiguous()
    nodes = frames * nloc
    payload = torch.randn((edges, 32), dtype=torch.float32, device=device)
    order = graph.destination_order
    ptr = graph.destination_row_ptr
    active = graph.edge_mask
    expected = segment_reduce_csr(payload.cpu(), dst.cpu(), order.cpu(), ptr.cpu(), active.cpu())
    expected64 = segment_reduce_csr(
        payload.double().cpu(), dst.cpu(), order.cpu(), ptr.cpu(), active.cpu()
    )
    actual = segment_reduce_csr(payload, dst, order, ptr, active)
    diff32 = (actual.cpu() - expected).abs()
    diff64 = (actual.double().cpu() - expected64).abs()
    scale32 = float(expected.abs().max().item()) + 1e-12
    scale64 = float(expected64.abs().max().item()) + 1e-12
    max_abs = float(diff32.max().item())
    max_rel = float((diff32 / scale32).max().item())
    max_abs64 = float(diff64.max().item())
    max_rel64 = float((diff64 / scale64).max().item())
    if max_abs > 2.0e-5 or max_abs64 > 1.0e-5:
        raise RuntimeError(
            f"CSR parity failed max_abs={max_abs} max_abs64={max_abs64} "
            f"max_rel={max_rel} max_rel64={max_rel64}"
        )

    mask_call = lambda: v22_mask(xyz, types, nloc, cutoff)
    graph_call = lambda: build_v22_graph(xyz, types, owner, nloc, cutoff)
    csr_call = lambda: segment_reduce_csr(payload, dst, order, ptr, active)
    reduce_only = lambda: _reduce_musa(payload, order, ptr)
    validate_only = lambda: validate_csr_view(payload, dst, order, ptr, active)
    make_csr_call = lambda: make_csr(dst, nodes)
    flat = mask.reshape(-1)
    nonzero_call = lambda: torch.nonzero(flat, as_tuple=False).flatten()
    edgevec_call = lambda: xyz[torch.zeros(edges, dtype=torch.int64, device=device),
                               torch.zeros(edges, dtype=torch.int64, device=device)]

    result = {
        "case": name,
        "gpu": torch.musa.get_device_name(device),
        "workload": {
            "frames": frames,
            "local_atoms": nloc,
            "extended_atoms": nall,
            "pairs": frames * nloc * nall,
            "edges": edges,
            "nodes": nodes,
            "channels": 32,
        },
        "parity": {
            "max_abs_vs_cpu_fp32": max_abs,
            "max_rel_scaled_vs_cpu_fp32": max_rel,
            "max_abs_vs_cpu_fp64": max_abs64,
            "max_rel_scaled_vs_cpu_fp64": max_rel64,
        },
        "v22_mask": abba(mask_call),
        "v22_full_graph": abba(graph_call),
        "csr_reduce": abba(csr_call),
        "breakdown": {
            "mask_kernel": abba(mask_call),
            "nonzero": abba(nonzero_call, rounds=4),
            "make_csr_x2": abba(make_csr_call, rounds=4),
            "validate_csr": abba(validate_only, rounds=4),
            "reduce_kernel_only": abba(reduce_only, rounds=4),
        },
    }
    return result


parser = argparse.ArgumentParser()
parser.add_argument("--input-108", required=True)
parser.add_argument("--input-72", required=True)
parser.add_argument("--cutoff", type=float, default=6.0)
parser.add_argument("--output", default="")
args = parser.parse_args()
device = torch.device("musa:0")
torch.manual_seed(20261219)
results = [
    run_case("10x108", args.input_108, device, args.cutoff),
    run_case("15x72", args.input_72, device, args.cutoff),
]
text = json.dumps({"results": results}, indent=2)
if args.output:
    with open(args.output, "w") as handle:
        handle.write(text + "\n")
print("A01_STRESS_BENCH " + json.dumps(results), flush=True)
