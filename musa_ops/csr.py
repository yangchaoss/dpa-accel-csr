# SPDX-License-Identifier: LGPL-3.0-or-later
"""Stable CSR metadata and lock-free deterministic segmented reductions."""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import torch


def _csr_extent(data: torch.Tensor, dst: torch.Tensor, order: torch.Tensor, ptr: torch.Tensor, mask: torch.Tensor) -> Tuple[int, int]:
    edges = data.shape[0] if data.ndim == 2 else -1
    nodes = ptr.numel() - 1 if ptr.ndim == 1 else -1
    if (
        data.ndim != 2
        or data.layout != torch.strided
        or ptr.ndim != 1
        or nodes < 0
        or ptr.dtype != torch.int64
        or any(t.device != data.device for t in (dst, order, ptr, mask))
        or any(t.shape != (edges,) for t in (dst, order, mask))
        or order.dtype not in (torch.int32, torch.int64)
        or dst.dtype not in (torch.int32, torch.int64)
        or mask.dtype != torch.bool
    ):
        raise ValueError("invalid CSR tensor metadata")
    return edges, nodes


def _make_csr_ready(index: torch.Tensor, rows: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stable-sort an index already validated to lie in ``[0, rows)``."""
    device = index.device
    if index.numel() == 0:
        order = torch.empty((0,), dtype=torch.int64, device=device)
        ptr = torch.zeros((rows + 1,), dtype=torch.int64, device=device)
        return order, ptr
    if rows <= 2**31 - 1:
        key = index if index.dtype == torch.int32 else index.to(torch.int32)
    else:
        key = index.to(torch.int64)
    order = torch.argsort(key, stable=True)
    sorted_key = key.index_select(0, order)
    boundaries = torch.arange(rows + 1, dtype=key.dtype, device=device)
    ptr = torch.searchsorted(sorted_key, boundaries).to(torch.int64)
    return order.to(torch.int64), ptr


def make_csr(index: torch.Tensor, rows: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stable-sort one edge endpoint and return its permutation and row pointer."""
    if index.ndim != 1 or index.dtype not in (torch.int32, torch.int64):
        raise ValueError("CSR index must be a one-dimensional integer tensor")
    if type(rows) is not int or rows < 0:
        raise ValueError("row count must be a nonnegative integer")
    if index.numel() and bool(((index < 0) | (index >= rows)).any()):
        raise ValueError("CSR index is outside row range")
    return _make_csr_ready(index, rows)


@lru_cache(maxsize=1)
def _get_validate_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def check_edges(
        order,
        dst,
        mask,
        visited,
        counts,
        flag,
        edges,
        nodes,
        so,
        sd,
        sm,
        BLOCK: tl.constexpr,
    ):
        pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        active = pos < edges
        e = tl.load(order + pos * so, mask=active, other=0).to(tl.int64)
        in_range = active & (e >= 0) & (e < edges)
        es = tl.where(in_range, e, 0)
        d = tl.load(dst + es * sd, mask=in_range, other=0).to(tl.int64)
        m = tl.load(mask + es * sm, mask=in_range, other=0).to(tl.int32)
        dst_bad = in_range & ((d < 0) | (d >= nodes))
        old = tl.atomic_xchg(visited + es, 1, mask=in_range)
        dup_bad = in_range & (old != 0)
        key = tl.where(m != 0, d, nodes)
        hist_mask = in_range & (m != 0) & (d >= 0) & (d < nodes)
        tl.atomic_add(counts + tl.where(hist_mask, d, 0), 1, mask=hist_mask)
        next_pos = pos + 1
        has_next = active & (next_pos < edges)
        e2 = tl.load(order + next_pos * so, mask=has_next, other=0).to(tl.int64)
        r2 = has_next & (e2 >= 0) & (e2 < edges)
        es2 = tl.where(r2, e2, 0)
        d2 = tl.load(dst + es2 * sd, mask=r2, other=0).to(tl.int64)
        m2 = tl.load(mask + es2 * sm, mask=r2, other=0).to(tl.int32)
        key2 = tl.where(m2 != 0, d2, nodes)
        mono_bad = r2 & (key > key2)
        bad = (active & ~in_range) | dst_bad | dup_bad | mono_bad
        tl.atomic_add(flag, tl.sum(bad.to(tl.int32), axis=0))

    @triton.jit
    def check_ptr(ptr, counts, flag, nodes, sp, BLOCK: tl.constexpr):
        idx = tl.arange(0, BLOCK)
        valid = idx < nodes
        c = tl.load(counts + idx, mask=valid, other=0)
        prefix = tl.cumsum(c, axis=0)
        p = tl.load(ptr + (idx + 1) * sp, mask=valid, other=0).to(tl.int64)
        bad = valid & (p != prefix.to(tl.int64))
        p0 = tl.load(ptr).to(tl.int64)
        n_bad = tl.sum(bad.to(tl.int32), axis=0) + (p0 != 0).to(tl.int32)
        tl.atomic_add(flag, n_bad)

    return check_edges, check_ptr


def _validate_csr_slow(data: torch.Tensor, dst: torch.Tensor, order: torch.Tensor, ptr: torch.Tensor, mask: torch.Tensor, edges: int, nodes: int) -> None:
    edge_ids = torch.arange(edges, device=data.device, dtype=order.dtype)
    if not torch.equal(torch.sort(order).values, edge_ids):
        raise ValueError("CSR order must be an edge permutation")
    if edges and not bool(((dst >= 0) & (dst < nodes)).all()):
        raise ValueError("CSR destination outside node range")
    keys = torch.where(mask, dst, torch.full_like(dst, nodes)).index_select(0, order.to(torch.int64))
    boundaries = torch.arange(nodes + 1, device=data.device, dtype=dst.dtype)
    if not bool((keys[1:] >= keys[:-1]).all()) or not torch.equal(torch.searchsorted(keys, boundaries), ptr):
        raise ValueError("CSR row pointer does not match ordered active edges")


def _validate_csr_musa(data: torch.Tensor, dst: torch.Tensor, order: torch.Tensor, ptr: torch.Tensor, mask: torch.Tensor, edges: int, nodes: int) -> None:
    import triton

    check_edges, check_ptr = _get_validate_kernels()
    scratch = torch.zeros((edges + nodes + 1,), dtype=torch.int32, device=data.device)
    visited = scratch[:edges]
    counts = scratch[edges:edges + nodes]
    flag = scratch[edges + nodes:edges + nodes + 1]
    with torch.musa.device(data.device):
        if edges:
            check_edges[(triton.cdiv(edges, 512),)](
                order,
                dst,
                mask,
                visited,
                counts,
                flag,
                edges,
                nodes,
                order.stride(0),
                dst.stride(0),
                mask.stride(0),
                512,
                num_warps=4,
            )
        if nodes <= 8191:
            block = triton.next_power_of_2(max(nodes, 1))
            check_ptr[(1,)](ptr, counts, flag, nodes, ptr.stride(0), block, num_warps=4)
        else:
            _validate_csr_slow(data, dst, order, ptr, mask, edges, nodes)
            return
    if int(flag.item()) != 0:
        _validate_csr_slow(data, dst, order, ptr, mask, edges, nodes)


def validate_csr_view(
    data: torch.Tensor,
    dst: torch.Tensor,
    order: torch.Tensor,
    ptr: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    """Reject stale CSR views, masked-order errors and invalid destinations."""
    edges, nodes = _csr_extent(data, dst, order, ptr, mask)
    if data.device.type == "musa":
        _validate_csr_musa(data, dst, order, ptr, mask, edges, nodes)
        return
    _validate_csr_slow(data, dst, order, ptr, mask, edges, nodes)


def _reduce_cpu(data: torch.Tensor, order: torch.Tensor, ptr: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    nodes = ptr.numel() - 1
    rows = []
    for row in range(nodes):
        start, stop = int(ptr[row]), int(ptr[row + 1])
        edge_ids = order[start:stop].to(torch.int64)
        if edge_ids.numel():
            edge_ids = edge_ids[mask.index_select(0, edge_ids)]
        if edge_ids.numel():
            rows.append(data.index_select(0, edge_ids).sum(dim=0))
        else:
            rows.append(data.new_zeros((data.shape[1],)))
    if rows:
        return torch.stack(rows, dim=0)
    return data.new_zeros((0, data.shape[1]))


@lru_cache(maxsize=1)
def _get_reduce_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_rows(
        data,
        order,
        ptr,
        output,
        sx,
        sc,
        so,
        sp,
        nodes,
        channels,
        edges,
        parts: tl.constexpr,
        BLOCK: tl.constexpr,
        CHANNELS: tl.constexpr,
    ):
        row = tl.program_id(0)
        col = tl.program_id(1) * CHANNELS + tl.arange(0, CHANNELS)
        part = tl.program_id(2)
        start = tl.load(ptr + row * sp)
        stop = tl.load(ptr + (row + 1) * sp)
        segment = tl.cdiv(stop - start, parts)
        first = start + part * segment
        last = tl.minimum(stop, first + segment)
        acc = tl.full((CHANNELS,), 0.0, tl.float32)
        for base in range(first, last, BLOCK):
            pos = base + tl.arange(0, BLOCK)
            active = (pos < last) & (pos >= 0) & (pos < edges)
            edge = tl.load(order + pos * so, mask=active, other=0).to(tl.int64)
            valid = active & (edge >= 0) & (edge < edges)
            offset = edge[:, None] * sx + col[None, :] * sc
            values = tl.load(
                data + offset,
                mask=valid[:, None] & (col[None, :] < channels),
                other=0.0,
            )
            acc += tl.sum(values.to(tl.float32), axis=0)
        out = ((part * nodes + row).to(tl.int64) * channels) + col
        tl.store(output + out, acc, mask=col < channels)

    return reduce_rows


def _reduce_musa(data: torch.Tensor, order: torch.Tensor, ptr: torch.Tensor) -> torch.Tensor:
    import triton

    edges, channels = data.shape
    nodes = ptr.numel() - 1
    if data.dtype != torch.float32:
        raise RuntimeError("MUSA CSR supports FP32 payloads")
    if not edges or not nodes or not channels:
        return data.new_zeros((nodes, channels))
    parts = 4 if edges > 4096 and edges > nodes * 1024 else 1
    partials = data.new_empty((nodes, channels)) if parts == 1 else data.new_empty((parts, nodes, channels))
    kernel = _get_reduce_kernel()
    with torch.musa.device(data.device):
        kernel[(nodes, triton.cdiv(channels, 32), parts)](
            data,
            order,
            ptr,
            partials,
            *data.stride(),
            order.stride(0),
            ptr.stride(0),
            nodes,
            channels,
            edges,
            parts,
            16,
            32,
            num_warps=1,
        )
    if parts == 1:
        return partials
    return (partials[0] + partials[1]) + (partials[2] + partials[3])


@torch.library.custom_op("musa_ops::segment_reduce_csr", mutates_args=())
def segment_reduce_csr(
    data: torch.Tensor,
    dst: torch.Tensor,
    order: torch.Tensor,
    ptr: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Sum active `[edge, channel]` rows by destination with deterministic CSR."""
    validate_csr_view(data, dst, order, ptr, mask)
    if data.device.type == "cpu":
        return _reduce_cpu(data, order, ptr, mask)
    if data.device.type == "musa":
        return _reduce_musa(data, order, ptr)
    raise RuntimeError("CSR reduction supports CPU reference and MUSA")


@segment_reduce_csr.register_fake
def _fake_reduce(data, dst, order, ptr, mask):
    return data.new_empty((ptr.shape[0] - 1, data.shape[1]))


@torch.library.custom_op("musa_ops::csr_gather", mutates_args=())
def csr_gather(grad: torch.Tensor, dst: torch.Tensor, order: torch.Tensor, ptr: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if grad.ndim != 2 or dst.shape != mask.shape or dst.ndim != 1:
        raise ValueError("invalid CSR gather metadata")
    rows = grad.index_select(0, dst.to(torch.int64))
    return torch.where(mask[:, None], rows, torch.zeros_like(rows))


@csr_gather.register_fake
def _fake_gather(grad, dst, order, ptr, mask):
    return grad.new_empty((dst.shape[0], grad.shape[1]))


def _setup_reduce(ctx, inputs, output):
    _, dst, order, ptr, mask = inputs
    ctx.save_for_backward(dst, order, ptr, mask)


def _backward_reduce(ctx, grad_output):
    dst, order, ptr, mask = ctx.saved_tensors
    return csr_gather(grad_output, dst, order, ptr, mask), None, None, None, None


def _setup_gather(ctx, inputs, output):
    _, dst, order, ptr, mask = inputs
    ctx.save_for_backward(dst, order, ptr, mask)


def _backward_gather(ctx, grad_output):
    dst, order, ptr, mask = ctx.saved_tensors
    return segment_reduce_csr(grad_output, dst, order, ptr, mask), None, None, None, None


segment_reduce_csr.register_autograd(_backward_reduce, setup_context=_setup_reduce)
csr_gather.register_autograd(_backward_gather, setup_context=_setup_gather)
