# SPDX-License-Identifier: LGPL-3.0-or-later
"""V22 dense GPU neighbor search over caller-provided extended coordinates."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import torch

from .csr import make_csr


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

    @triton.jit(do_not_specialize=["size", "nloc", "nall", "cutoff_bits"])
    def mask_kernel(
        xyz,
        types,
        output,
        size,
        nloc,
        nall,
        cutoff_bits,
        DOUBLE: tl.constexpr,
        WIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tile = tl.program_id(0)
        if WIDE:
            tile = tile.to(tl.int64)
            nloc = nloc.to(tl.int64)
            nall = nall.to(tl.int64)
        offset = tile * BLOCK + tl.arange(0, BLOCK)
        index = tl.minimum(offset, size - 1)
        frame = index // (nloc * nall)
        row = (index // nall) % nloc
        column = index % nall
        a = frame * nall + row
        b = frame * nall + column
        dx = tl.load(xyz + 3 * b) - tl.load(xyz + 3 * a)
        dy = tl.load(xyz + 3 * b + 1) - tl.load(xyz + 3 * a + 1)
        dz = tl.load(xyz + 3 * b + 2) - tl.load(xyz + 3 * a + 2)
        distance = tl.sqrt((dx * dx + dz * dz) + dy * dy)
        radius = cutoff_bits.to(tl.float64, bitcast=True)
        if not DOUBLE:
            radius = radius.to(tl.float32)
        ta = tl.load(types + a)
        tb = tl.load(types + b)
        valid = (row != column) & (ta >= 0) & (tb >= 0) & (distance <= radius)
        tl.store(output + offset, valid, offset < size)

    return mask_kernel


def _mask_musa(xyz: torch.Tensor, types: torch.Tensor, nloc: int, cutoff: float) -> torch.Tensor:
    import triton

    frames, nall, _ = xyz.shape
    size = frames * nloc * nall
    output = torch.empty((frames, nloc, nall), dtype=torch.bool, device=xyz.device)
    cutoff_bits = struct.unpack("=q", struct.pack("=d", float(cutoff)))[0]
    kernel = _get_mask_kernel()
    with torch.musa.device(xyz.device):
        kernel[(triton.cdiv(size, 128),)](
            xyz.contiguous(),
            types.contiguous(),
            output,
            size,
            nloc,
            nall,
            cutoff_bits,
            xyz.dtype == torch.float64,
            max(xyz.numel(), size + 127) >= 2**31,
            128,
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
    frames, nall, _ = xyz.shape
    if bool(((owner < 0) | (owner >= nloc)).any()):
        raise ValueError("owner indices must address local atoms")

    keep = torch.nonzero(v22_mask(xyz.detach(), types, nloc, cutoff).reshape(-1), as_tuple=False).flatten()
    rows = torch.div(keep, nall, rounding_mode="floor")
    frame = torch.div(rows, nloc, rounding_mode="floor")
    local_dst = rows % nloc
    extended_src = keep % nall
    src_local = owner.reshape(-1).index_select(0, frame * nall + extended_src).to(torch.int64)
    src = frame * nloc + src_local
    dst = frame * nloc + local_dst
    edge_index = torch.stack((src, dst), dim=0)
    edge_vec = xyz[frame, extended_src] - xyz[frame, local_dst]
    edge_mask = torch.ones((keep.numel(),), device=xyz.device, dtype=torch.bool)
    destination_order, destination_row_ptr = make_csr(dst, frames * nloc)
    source_order, source_row_ptr = make_csr(src, frames * nloc)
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
