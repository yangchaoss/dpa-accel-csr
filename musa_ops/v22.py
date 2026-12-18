# SPDX-License-Identifier: LGPL-3.0-or-later
"""V22 dense GPU neighbor search over caller-provided extended coordinates."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import torch

from .csr import _make_csr_ready


def _validate_mask_inputs(xyz: torch.Tensor, types: torch.Tensor, nloc: int, cutoff: float) -> None:
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or types.shape != xyz.shape[:2]:
        raise ValueError("expected xyz [frames, extended_atoms, 3] and types [frames, extended_atoms]")
    if xyz.device != types.device or xyz.dtype not in (torch.float32, torch.float64):
        raise ValueError("coordinates must be FP32/FP64 and share a device with types")
    if types.dtype not in (torch.int32, torch.int64):
        raise ValueError("atom types must be int32 or int64")
    if type(nloc) is not int or xyz.shape[0] < 1 or not 0 < nloc <= xyz.shape[1]:
        raise ValueError("invalid frame count or local atom count")
    if not math.isfinite(cutoff) or cutoff < 0:
        raise ValueError("cutoff must be finite and nonnegative")


def _mask_cpu(xyz: torch.Tensor, types: torch.Tensor, nloc: int, cutoff: float) -> torch.Tensor:
    frames, nall, _ = xyz.shape
    local = xyz[:, :nloc, :]
    delta = xyz[:, None, :, :] - local[:, :, None, :]
    dx, dy, dz = delta.unbind(dim=-1)
    distance = torch.sqrt((dx * dx + dz * dz) + dy * dy)
    valid_type = (types[:, :nloc] >= 0).unsqueeze(-1) & (types >= 0).unsqueeze(1)
    local_ids = torch.arange(nloc, device=xyz.device).view(1, nloc, 1)
    extended_ids = torch.arange(nall, device=xyz.device).view(1, 1, nall)
    return valid_type & (local_ids != extended_ids) & (distance <= cutoff)


@lru_cache(maxsize=1)
def _get_mask_kernel():
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["nloc", "nall", "cutoff_bits"])
    def mask_row_kernel(
        xyz,
        types,
        output,
        nloc,
        nall,
        cutoff_bits,
        DOUBLE: tl.constexpr,
        WIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row_id = tl.program_id(0)
        tile = tl.program_id(1)
        if WIDE:
            row_id = row_id.to(tl.int64)
            nloc = nloc.to(tl.int64)
            nall = nall.to(tl.int64)
        frame = row_id // nloc
        local = row_id - frame * nloc
        a = frame * nall + local
        col = tile * BLOCK + tl.arange(0, BLOCK)
        active = col < nall
        b = frame * nall + col
        ax = tl.load(xyz + 3 * a)
        ay = tl.load(xyz + 3 * a + 1)
        az = tl.load(xyz + 3 * a + 2)
        bx = tl.load(xyz + 3 * b, mask=active, other=0.0)
        by = tl.load(xyz + 3 * b + 1, mask=active, other=0.0)
        bz = tl.load(xyz + 3 * b + 2, mask=active, other=0.0)
        dx = bx - ax
        dy = by - ay
        dz = bz - az
        distance = tl.sqrt((dx * dx + dz * dz) + dy * dy)
        radius = cutoff_bits.to(tl.float64, bitcast=True)
        if not DOUBLE:
            radius = radius.to(tl.float32)
        ta = tl.load(types + a)
        tb = tl.load(types + b, mask=active, other=0)
        valid = (local != col) & (ta >= 0) & (tb >= 0) & (distance <= radius)
        tl.store(output + row_id * nall + col, valid, mask=active)

    return mask_row_kernel


def _mask_musa(xyz: torch.Tensor, types: torch.Tensor, nloc: int, cutoff: float) -> torch.Tensor:
    import triton

    frames, nall, _ = xyz.shape
    size = frames * nloc * nall
    output = torch.empty((frames, nloc, nall), dtype=torch.bool, device=xyz.device)
    cutoff_bits = struct.unpack("=q", struct.pack("=d", float(cutoff)))[0]
    kernel = _get_mask_kernel()
    block = 256
    with torch.musa.device(xyz.device):
        kernel[(frames * nloc, triton.cdiv(nall, block))](
            xyz.contiguous(),
            types.contiguous(),
            output,
            nloc,
            nall,
            cutoff_bits,
            xyz.dtype == torch.float64,
            max(xyz.numel(), size + block) >= 2**31,
            block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return output


@torch.library.custom_op("musa_ops::v22_mask", mutates_args=())
def v22_mask(xyz: torch.Tensor, types: torch.Tensor, nloc: int, cutoff: float) -> torch.Tensor:
    """Return the inclusive V22 dense cutoff mask on CPU or MUSA."""
    _validate_mask_inputs(xyz, types, nloc, cutoff)
    if xyz.device.type == "cpu":
        return _mask_cpu(xyz, types, nloc, cutoff)
    if xyz.device.type == "musa":
        return _mask_musa(xyz, types, nloc, cutoff)
    raise RuntimeError("V22 mask supports CPU reference and MUSA")


@v22_mask.register_fake
def _fake_mask(xyz: torch.Tensor, types: torch.Tensor, nloc: int, cutoff: float) -> torch.Tensor:
    return xyz.new_empty((xyz.shape[0], nloc, xyz.shape[1]), dtype=torch.bool)


@lru_cache(maxsize=1)
def _get_compact_kernels():
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["nloc", "nall", "nper", "cutoff_bits"])
    def count_mask(
        xyz,
        types,
        mask_out,
        counts,
        nloc,
        nall,
        nper,
        cutoff_bits,
        DOUBLE: tl.constexpr,
        WIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        tile = tl.program_id(1)
        if WIDE:
            row = row.to(tl.int64)
            nloc = nloc.to(tl.int64)
            nall = nall.to(tl.int64)
        frame = row // nloc
        local = row - frame * nloc
        a = frame * nall + local
        col = tile * BLOCK + tl.arange(0, BLOCK)
        active = col < nall
        b = frame * nall + col
        ax = tl.load(xyz + 3 * a)
        ay = tl.load(xyz + 3 * a + 1)
        az = tl.load(xyz + 3 * a + 2)
        bx = tl.load(xyz + 3 * b, mask=active, other=0.0)
        by = tl.load(xyz + 3 * b + 1, mask=active, other=0.0)
        bz = tl.load(xyz + 3 * b + 2, mask=active, other=0.0)
        dx = bx - ax
        dy = by - ay
        dz = bz - az
        distance = tl.sqrt((dx * dx + dz * dz) + dy * dy)
        radius = cutoff_bits.to(tl.int64).to(tl.float64, bitcast=True)
        if not DOUBLE:
            radius = radius.to(tl.float32)
        ta = tl.load(types + a)
        tb = tl.load(types + b, mask=active, other=0)
        valid = active & (local != col) & (ta >= 0) & (tb >= 0) & (distance <= radius)
        tl.store(mask_out + row * nall + col, valid, mask=active)
        tl.store(counts + row * nper + tile, tl.sum(valid.to(tl.int32), axis=0))

    @triton.jit(do_not_specialize=["nloc", "nall", "nper"])
    def emit_edges(
        scratch,
        mask_in,
        owner,
        offsets,
        total,
        nloc,
        nall,
        nper,
        WIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        tile = tl.program_id(1)
        if WIDE:
            row = row.to(tl.int64)
            nloc = nloc.to(tl.int64)
            nall = nall.to(tl.int64)
            total = total.to(tl.int64)
        frame = row // nloc
        local = row - frame * nloc
        col = tile * BLOCK + tl.arange(0, BLOCK)
        active = col < nall
        valid = tl.load(mask_in + row * nall + col, mask=active, other=0)
        v32 = valid.to(tl.int32)
        rank = tl.cumsum(v32, axis=0) - v32
        pos = tl.load(offsets + row * nper + tile).to(tl.int64) + rank.to(tl.int64)
        keep = active & valid
        own = tl.load(owner + frame * nall + col, mask=active, other=0).to(tl.int64)
        src = frame * nloc + own
        rowv = tl.zeros_like(pos) + row
        tl.store(scratch + pos, src, mask=keep)
        tl.store(scratch + total + pos, rowv, mask=keep)
        tl.store(scratch + 2 * total + pos, (frame * nall + col).to(tl.int64), mask=keep)
        tl.store(scratch + 3 * total + pos, (frame * nall + local).to(tl.int64), mask=keep)

    @triton.jit
    def check_owner(owner, flag, numel, high, BLOCK: tl.constexpr):
        p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        active = p < numel
        v = tl.load(owner + p, mask=active, other=0).to(tl.int64)
        bad = active & ((v < 0) | (v >= high))
        tl.atomic_add(flag, tl.sum(bad.to(tl.int32), axis=0))

    return count_mask, emit_edges, check_owner


def _build_v22_graph_torch(
    xyz: torch.Tensor, types: torch.Tensor, owner: torch.Tensor, nloc: int, cutoff: float
) -> "DenseNeighborGraph":
    frames, nall, _ = xyz.shape
    if bool(((owner < 0) | (owner >= nloc)).any()):
        raise ValueError("owner indices must address local atoms")
    keep = torch.nonzero(v22_mask(xyz.detach(), types, nloc, cutoff).reshape(-1), as_tuple=False).flatten()
    rows = torch.div(keep, nall, rounding_mode="floor")
    frame = torch.div(rows, nloc, rounding_mode="floor")
    local_dst = rows - frame * nloc
    extended_src = keep - rows * nall
    src_local = owner.reshape(-1).index_select(0, frame * nall + extended_src).to(torch.int64)
    src = frame * nloc + src_local
    dst = rows
    edge_index = torch.stack((src, dst), dim=0)
    edge_vec = xyz[frame, extended_src] - xyz[frame, local_dst]
    edge_mask = torch.ones((keep.numel(),), device=xyz.device, dtype=torch.bool)
    destination_order = torch.arange(keep.numel(), dtype=torch.int64, device=xyz.device)
    boundaries = torch.arange(frames * nloc + 1, dtype=torch.int64, device=xyz.device)
    destination_row_ptr = torch.searchsorted(dst, boundaries).to(torch.int64)
    source_order, source_row_ptr = _make_csr_ready(src, frames * nloc)
    n_node = torch.full((frames,), nloc, device=xyz.device, dtype=torch.int64)
    return DenseNeighborGraph(
        n_node=n_node,
        edge_index=edge_index,
        edge_vec=edge_vec,
        edge_mask=edge_mask,
        destination_order=destination_order,
        destination_row_ptr=destination_row_ptr,
        source_order=source_order,
        source_row_ptr=source_row_ptr,
    )


def _build_v22_graph_musa(
    xyz: torch.Tensor, types: torch.Tensor, owner: torch.Tensor, nloc: int, cutoff: float
) -> "DenseNeighborGraph":
    """Fuse the dense mask, ordered edge compaction and owner bounds check.

    One ordered two-pass compaction replaces ``torch.nonzero`` and the separate
    owner-bounds host sync: a counting kernel emits the validity mask and per-tile
    edge counts while a bounds kernel writes a single rejection flag, both are
    consumed by the one unavoidable ``total`` device-to-host read, and an emit
    kernel writes the row-major edge buffer directly.
    """
    import triton

    frames, nall, _ = xyz.shape
    rows = frames * nloc
    block = 256
    nper = triton.cdiv(nall, block)
    grid = (rows, nper)
    xyz_c = xyz.contiguous()
    types_c = types.contiguous()
    owner_c = owner.contiguous()
    cutoff_bits = struct.unpack("=q", struct.pack("=d", float(cutoff)))[0]
    count_mask, emit_edges, check_owner = _get_compact_kernels()
    wide = max(xyz.numel(), rows * nall + block) >= 2**31
    mask_buf = torch.empty((rows, nall), dtype=torch.bool, device=xyz.device)
    counts = torch.empty((rows * nper,), dtype=torch.int32, device=xyz.device)
    flag = torch.zeros((1,), dtype=torch.int32, device=xyz.device)
    ow_numel = owner_c.numel()
    with torch.musa.device(xyz.device):
        count_mask[grid](
            xyz_c, types_c, mask_buf, counts, nloc, nall, nper, cutoff_bits,
            xyz.dtype == torch.float64, wide, block, num_warps=4, enable_fp_fusion=False,
        )
        check_owner[(triton.cdiv(ow_numel, 1024),)](
            owner_c, flag, ow_numel, nloc, 1024, num_warps=4
        )
        incl = torch.cumsum(counts, 0)
        offsets = incl - counts
        # One packed host read yields both the edge total and the owner-bounds
        # verdict, so the fused path pays a single device-to-host sync.
        total_i, bad_i = torch.cat((incl[-1:], flag)).tolist()
    total = int(total_i)
    if int(bad_i) != 0:
        raise ValueError("owner indices must address local atoms")

    scratch = torch.empty((4 * total,), dtype=torch.int64, device=xyz.device)
    with torch.musa.device(xyz.device):
        emit_edges[grid](
            scratch, mask_buf, owner_c, offsets, total, nloc, nall, nper, wide, block,
            num_warps=4,
        )
    edge_index = scratch[: 2 * total].view(2, total)
    flat_src = scratch[2 * total : 3 * total]
    flat_local = scratch[3 * total :]
    src = edge_index[0]
    flat_xyz = xyz.reshape(-1, 3)
    edge_vec = flat_xyz.index_select(0, flat_src) - flat_xyz.index_select(0, flat_local)
    edge_mask = torch.ones((total,), device=xyz.device, dtype=torch.bool)
    # Rows are emitted in nondecreasing destination order, so the compacted edge
    # order is the stable destination permutation and each row pointer is the
    # exclusive prefix sum of the per-row edge counts, read off tile 0 of row.
    destination_order = torch.arange(total, dtype=torch.int64, device=xyz.device)
    row_starts = offsets.to(torch.int64).view(rows, nper)[:, 0]
    destination_row_ptr = torch.cat(
        (row_starts, torch.full((1,), total, dtype=torch.int64, device=xyz.device))
    )
    source_order, source_row_ptr = _make_csr_ready(src, rows)
    n_node = torch.full((frames,), nloc, device=xyz.device, dtype=torch.int64)
    return DenseNeighborGraph(
        n_node=n_node,
        edge_index=edge_index,
        edge_vec=edge_vec,
        edge_mask=edge_mask,
        destination_order=destination_order,
        destination_row_ptr=destination_row_ptr,
        source_order=source_order,
        source_row_ptr=source_row_ptr,
    )


@dataclass(frozen=True)
class DenseNeighborGraph:
    n_node: torch.Tensor
    edge_index: torch.Tensor
    edge_vec: torch.Tensor
    edge_mask: torch.Tensor
    destination_order: torch.Tensor
    destination_row_ptr: torch.Tensor
    source_order: torch.Tensor
    source_row_ptr: torch.Tensor


def build_v22_graph(
    xyz: torch.Tensor,
    types: torch.Tensor,
    owner: torch.Tensor,
    nloc: int,
    cutoff: float,
) -> DenseNeighborGraph:
    """Build directed edges and stable CSR views from V22 extended coordinates.

    `owner[f, j]` maps an extended atom/image in frame `f` to its local atom
    index. Periodic ghost enumeration stays with the caller; the mask, edge
    compaction, differentiable displacement and CSR construction are standalone.
    """
    _validate_mask_inputs(xyz, types, nloc, cutoff)
    if owner.shape != types.shape or owner.device != xyz.device:
        raise ValueError("owner must match the extended type tensor and device")
    if owner.dtype not in (torch.int32, torch.int64):
        raise ValueError("owner must be integral")
    if xyz.device.type == "musa":
        return _build_v22_graph_musa(xyz, types, owner, nloc, cutoff)
    return _build_v22_graph_torch(xyz, types, owner, nloc, cutoff)
