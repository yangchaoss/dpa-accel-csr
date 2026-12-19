# SPDX-License-Identifier: LGPL-3.0-or-later
"""Synthetic S5000 microbenchmark for V22 graph build and CSR reduction."""

import json
import os
import statistics
import time

import torch
import torch_musa  # noqa: F401

from musa_ops import build_v22_graph, segment_reduce_csr, v22_mask


device = torch.device(os.environ.get("MUSA_DEVICE", "musa:0"))
torch.manual_seed(20261218)
frames, nloc, box, cutoff = 8, 96, 24.0, 6.0
local = torch.rand((frames, nloc, 3), device=device) * box
shifts = (
    (0.0, 0.0, 0.0),
    (box, 0.0, 0.0),
    (-box, 0.0, 0.0),
    (0.0, box, 0.0),
    (0.0, -box, 0.0),
    (0.0, 0.0, box),
    (0.0, 0.0, -box),
)
xyz = torch.cat(
    [local + torch.tensor(shift, device=device) for shift in shifts], dim=1
)
types = torch.zeros((frames, nloc * len(shifts)), dtype=torch.int64, device=device)
owner = torch.arange(nloc, dtype=torch.int64, device=device).repeat(frames, len(shifts))

mask_call = lambda: v22_mask(xyz, types, nloc, cutoff)
graph_call = lambda: build_v22_graph(xyz, types, owner, nloc, cutoff)
graph = graph_call()
dst = graph.edge_index[1]
nodes = frames * nloc
active = torch.arange(dst.numel(), device=device).remainder(13) != 0
keys = torch.where(active, dst, torch.full_like(dst, nodes))
order = torch.argsort(keys, stable=True)
ptr = torch.searchsorted(keys[order], torch.arange(nodes + 1, device=device))
payload = torch.randn((dst.numel(), 32), dtype=torch.float32, device=device)
reduce_call = lambda: segment_reduce_csr(payload, dst, order, ptr, active)


def bench(fn, warmup=8, repeats=64):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize(device)
    start_event = torch.musa.Event(enable_timing=True)
    end_event = torch.musa.Event(enable_timing=True)
    start_event.record()
    wall_start = time.perf_counter()
    for _ in range(repeats):
        fn()
    end_event.record()
    torch.musa.synchronize(device)
    wall_us = (time.perf_counter() - wall_start) * 1.0e6 / repeats
    device_us = start_event.elapsed_time(end_event) * 1.0e3 / repeats
    return {"host_wall_us": wall_us, "device_event_us": device_us}


def abba(fn):
    samples = [bench(fn) for _ in range(6)]
    return {
        "median_host_wall_us": statistics.median(item["host_wall_us"] for item in samples),
        "median_device_event_us": statistics.median(item["device_event_us"] for item in samples),
        "rounds": samples,
    }


result = {
    "gpu": torch.musa.get_device_name(device),
    "device": str(device),
    "workload": {
        "frames": frames,
        "local_atoms_per_frame": nloc,
        "extended_atoms_per_frame": int(xyz.shape[1]),
        "cutoff": cutoff,
        "csr_channels": int(payload.shape[1]),
        "edge_count": int(dst.numel()),
        "active_edges": int(active.sum().item()),
        "periodic_images": "explicit +/- single-axis translations supplied by caller",
    },
    "v22_mask": abba(mask_call),
    "v22_full_graph": abba(graph_call),
    "csr_reduce": abba(reduce_call),
}
print("V22_CSR_BENCH " + json.dumps(result), flush=True)
