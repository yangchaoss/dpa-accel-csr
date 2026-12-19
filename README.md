# MUSA V22 neighbor graph and deterministic CSR operators

A small, source-only Python package that extracts the V22 dense pair mask and the
deterministic CSR segmented reduction from the DeePMD adapters into a reusable,
device-generic operator layer. It imports no DeePMD modules, writes no fixed
paths, and ships no binaries: every GPU kernel is Triton source JIT-compiled on
first call.

## 1. Environment

| Component | Value |
| --- | --- |
| Accelerator | MTT S5000 GPU |
| Device stack | MUSA, `torch_musa` |
| Framework | PyTorch (CPU and MUSA builds) |
| DL library | DeePMD-kit, `pt_expt` backend |
| GPU kernel compiler | Triton (MUSA backend), JIT on first call |
| Python | >= 3.9 |
| Payload dtype (MUSA reduction) | FP32 |

The package targets the MUSA `torch_musa` extension module and its matching
Triton backend. The CPU path imports only PyTorch and runs anywhere, so it can be
used as the reference oracle without the accelerator stack.

## 2. Optimization principle and architecture

The design splits the neighbor work into two independently verifiable
operators:

- **V22 dense neighbor table** (`musa_ops/v22.py`). `build_v22_graph` performs a
  dense pairwise cutoff test over frame-major extended coordinates and compacts
  the surviving directed pairs. **Periodic images are supplied by the caller**:
  the operator receives `xyz` already extended with the ghost/image atoms (e.g.
  an `N_ext = nloc * n_images` layout) plus an `owner` map that resolves each
  extended atom to its local atom index. The operator never enumerates images or
  owns a box, which keeps it independent of the DeePMD model and of the caller's
  ghost policy.
- **Deterministic lock-free CSR reducer/gather** (`musa_ops/csr.py`,
  `segment_reduce_csr`). Edge payloads are summed by destination through a CSR
  view. Each destination/channel tile is owned by one program that writes
  private partials; a fixed final tree combines the partials. Output rows are
  never mutated with atomics, so results are bitwise deterministic and
  independent of scheduling. The autograd adjoint is a masked gather
  (`csr_gather`) whose own adjoint calls the same deterministic reducer.

On MUSA the V22 path fuses the dense mask, the ordered edge compaction and the
owner-bounds check into one ordered two-pass compaction plus a single packed
device-to-host read, replacing `torch.nonzero` and a separate bounds sync. On
CPU both operators fall back to a straightforward, fully validated reference
implementation.

## 3. API contract

```python
from musa_ops import build_v22_graph, segment_reduce_csr

graph = build_v22_graph(xyz, types, owner, nloc, cutoff)
summed = segment_reduce_csr(data, dst, order, row_ptr, mask)
```

### `build_v22_graph(xyz[F, N_ext, 3], types[F, N_ext], owner[F, N_ext], nloc, cutoff)`

- `xyz`: FP32/FP64 extended coordinates, `[frames, N_ext, 3]`.
- `types`: int32/int64 atom types, `[frames, N_ext]`; negative types are invalid.
- `owner`: int32/int64 map to local atom indices, `[frames, N_ext]`;
  `owner` entries must address a local atom in `[0, nloc)`.
- `nloc`: number of local (non-image) atoms per frame. `cutoff`: finite,
  nonnegative, inclusive.
- Returns a `DenseNeighborGraph` dataclass with `n_node [F]`, directed
  `edge_index [2, E]`, differentiable `edge_vec [E, 3]`, `edge_mask [E]`, and
  **stable bidirectional CSR metadata** `destination_order [E]` /
  `destination_row_ptr [F*nloc+1]` plus `source_order [E]` /
  `source_row_ptr [F*nloc+1]`.

The directed edge vector contract is `edge_vec[k] = xyz[src] - xyz[dst]` for the
`k`-th compacted pair, so it is differentiable with respect to `xyz`. The mask
preserves the V22 contract: local self slots are excluded, negative atom types
are invalid, and the cutoff is inclusive (`distance <= cutoff`).

### `segment_reduce_csr(data[E, C], dst[E], order[E], row_ptr[R+1], mask[E])`

- `data`: strided FP32 payload, `[edges, channels]`.
- `dst`: int32/int64 destination index per edge; `order`: an edge permutation
  that sorts active edges by destination; `row_ptr`: int64 `[R+1]` exclusive
  prefix sums over active edges; `mask`: bool `[E]`.
- Returns `[R, C]` FP32 sums, computed with the deterministic split-row scheme
  (private partials, fixed final tree, no atomic output updates).

`validate_csr_view` rejects stale or inconsistent CSR views (non-permutation
`order`, out-of-range `dst`, or a `row_ptr` that disagrees with the ordered
active edges) before any reduction runs.

## 4. Optimization content checklist

- [x] V22 mask compaction fused with the owner-bounds host sync: one counting
      pass emits the validity mask and per-tile counts, one bounds kernel writes
      a single rejection flag, and one packed device-to-host read yields both the
      edge total and the bounds verdict.
- [x] Deterministic lock-free CSR reduction and gather: per-tile private
      partials combined by a fixed tree, masked gather autograd, no atomic
      output updates.
- [x] `torch.library.opcheck` conformance for every custom operator
      (`v22_mask`, `segment_reduce_csr`, `csr_gather`).

## 5. Install and CLI usage

Source-only; no binaries are shipped. Either add the checkout to `PYTHONPATH` or
build a wheel:

```sh
# use in place
PYTHONPATH="$PWD" python3 -c "import musa_ops; print(musa_ops.__all__)"

# build/install a wheel
python3 -m pip wheel . -w dist
python3 -m pip install dist/musa_ops_v22_csr-*.whl

# optional extras: "musa" pulls the Triton backend, "test" pulls pytest
python3 -m pip install ".[test]"
```

MUSA kernels are JIT-compiled by `torch_musa`/Triton on their first call, so the
initial invocation includes the Triton compile time; steady-state numbers are
measured after warmup.

## 6. Measured data

- `torch.library.opcheck`: **12/12 passed** (4 checks each for `v22_mask`,
  `segment_reduce_csr`, `csr_gather`).
- Six-round device-event medians on the synthetic S5000 workload of 8 frames x
  96 local atoms x 672 extended atoms, 32 CSR channels:

  | Stage | Median device-event time |
  | --- | --- |
  | V22 mask | 112.29 us |
  | Full graph build | 1955.66 us |
  | CSR reduction | 919.90 us |

- MUSA/CPU parity tolerance: `atol=2e-5, rtol=2e-5`.

The numbers in the table come from `tests/benchmark_musa.py`; they cover the
dense mask, the full graph build and the CSR reducer separately.

## 7. Applicable boundary and Fail-Closed behavior

- **Caller-supplied periodic images.** The operator layer performs no periodic
  image enumeration and owns no simulation box; the caller must pass extended
  coordinates and a matching `owner` map.
- **Guaranteed determinism and stable CSR ordering.** The CSR reducer uses
  private partials and a fixed tree (no atomic output updates), and both CSR
  views are built from stable sorts, so edge order and row pointers are stable
  and repeatable.
- **CPU reference path is the contract oracle.** The CPU implementation defines
  the numerical and metadata contract; the MUSA path is accepted only when it
  matches it.
- **Fail-Closed.** Invalid inputs raise instead of degrading silently: malformed
  `xyz`/`types`, non-integral or out-of-bounds `owner`, out-of-range `dst`,
  non-permutation `order`, or a `row_ptr` inconsistent with the active edges all
  raise `ValueError` before any result is produced.

## 8. Unit test run method

CPU-only, no MUSA or Triton required:

```sh
PYTHONPATH="$PWD" python3 -m pytest -q tests/test_csr_cpu.py tests/test_v22_cpu.py
```

Hardware (MTT S5000) checks, each in a fresh process:

```sh
python3 tests/opcheck_musa.py       # opcheck + CPU-reference parity
python3 tests/benchmark_musa.py     # synthetic S5000 microbenchmark
python3 tests/stress_a01_musa.py --input-108 <a01_108.npz> --input-72 <a01_72.npz>
```

`tests/opcheck_musa.py` compares V22 masks, neighbor graph fields,
forward/backward CSR results, repeatability and `torch.library.opcheck` against
CPU references; the CSR path also exercises strided FP32 payloads, empty rows,
masked edges and deterministic long-row splitting. `tests/stress_a01_musa.py`
additionally checks real A01 graph edge counts and FP32/FP64 CSR parity.

For the Route 2 import signature, CSR tolerances and target checks, see
[`R2_INTEGRATION.md`](R2_INTEGRATION.md).
