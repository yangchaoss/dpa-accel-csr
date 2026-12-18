# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fresh-process MUSA opcheck and CPU-reference parity probe."""

import json
import os

import torch
import torch_musa  # noqa: F401

from musa_ops import build_v22_graph, csr_gather, segment_reduce_csr, v22_mask


device = torch.device(os.environ.get("MUSA_DEVICE", "musa:0"))
torch.manual_seed(20261218)
xyz_cpu = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0]]])
types_cpu = torch.tensor([[0, 1, 0, 0]], dtype=torch.int64)
owner_cpu = torch.tensor([[0, 1, 2, 0]], dtype=torch.int64)
xyz, types, owner = (x.to(device) for x in (xyz_cpu, types_cpu, owner_cpu))
cpu_mask = v22_mask(xyz_cpu, types_cpu, 3, 1.0)
gpu_mask = v22_mask(xyz, types, 3, 1.0)
assert torch.equal(gpu_mask.cpu(), cpu_mask)
graph = build_v22_graph(xyz, types, owner, 3, 1.0)
cpu_graph = build_v22_graph(xyz_cpu, types_cpu, owner_cpu, 3, 1.0)
for name in ("edge_index", "edge_mask", "destination_order", "destination_row_ptr", "source_order", "source_row_ptr"):
    assert torch.equal(getattr(graph, name).cpu(), getattr(cpu_graph, name)), name
torch.testing.assert_close(graph.edge_vec.cpu(), cpu_graph.edge_vec)

dst = torch.tensor([0, 1, 1, 2, 2], dtype=torch.int64)
mask = torch.tensor([1, 1, 0, 1, 1], dtype=torch.bool)
order = torch.argsort(torch.where(mask, dst, torch.full_like(dst, 3)), stable=True)
keys = torch.where(mask, dst, torch.full_like(dst, 3))[order]
ptr = torch.searchsorted(keys, torch.arange(4, dtype=torch.int64))
payload = torch.randn((5, 7), dtype=torch.float32)
expected = segment_reduce_csr(payload, dst, order, ptr, mask)
actual = segment_reduce_csr(payload.to(device), dst.to(device), order.to(device), ptr.to(device), mask.to(device))
torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=2e-5)
assert torch.equal(actual, segment_reduce_csr(payload.to(device), dst.to(device), order.to(device), ptr.to(device), mask.to(device)))
checks = {
    "v22_mask": torch.library.opcheck(v22_mask, (xyz, types, 3, 1.0), raise_exception=False),
    "segment_reduce_csr": torch.library.opcheck(segment_reduce_csr, (payload.to(device), dst.to(device), order.to(device), ptr.to(device), mask.to(device)), raise_exception=False),
    "csr_gather": torch.library.opcheck(csr_gather, (actual, dst.to(device), order.to(device), ptr.to(device), mask.to(device)), raise_exception=False),
}
assert all(value == "SUCCESS" for row in checks.values() for value in row.values()), checks
torch.musa.synchronize(device)
print("MUSA_OPCHECK " + json.dumps({"device": str(device), "checks": checks}, default=str), flush=True)
