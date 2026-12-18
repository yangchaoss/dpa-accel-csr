# Standalone MUSA V22 and CSR operators

This package extracts the V22 dense pair mask and deterministic CSR segmented
reduction from the DeePMD adapters into a reusable operator layer. It imports
no DeePMD modules and writes no fixed paths.

`build_v22_graph` accepts frame-major V22 extended coordinates, atom types and
an owner map. The caller owns periodic image enumeration; the package performs
the quadratic cutoff search on the selected device, compacts directed edges,
recomputes differentiable edge vectors, and constructs stable destination and
source CSR views. The mask preserves the V22 contract: local self slots are
excluded, negative atom types are invalid, and the cutoff is inclusive.

`segment_reduce_csr` sums `[edge, channel]` payloads by destination. The MUSA
Triton kernel assigns each destination/channel tile to one program and writes
private partials for exceptionally long rows. A fixed final tree combines
partials; output rows are never updated with atomics. CPU and MUSA paths share
the same validated CSR ABI. The autograd adjoint is a masked gather, whose
adjoint calls the same deterministic reducer.

## Local CPU verification

```bash
python3 -m pytest -q
python3 -m py_compile musa_ops/*.py tests/*.py
```

## MUSA verification

Install in an environment with `torch_musa` and its matching Triton backend,
then run:

```bash
python3 tests/opcheck_musa.py
```

The MUSA check compares V22 masks, neighbor graph fields, forward/backward CSR
results, repeatability and `torch.library.opcheck` against CPU references. The
CSR implementation supports strided FP32 payloads, empty rows, masked edges,
and deterministic long-row splitting.

Run `python3 tests/benchmark_musa.py` for an independent synthetic S5000
microbenchmark of the dense V22 mask, full graph build and CSR reducer. The
reported workload uses explicit extended coordinates; periodic image
enumeration is outside this operator package.

For the Route 2 import signature, CSR error tolerance and target checks, see
[`R2_INTEGRATION.md`](R2_INTEGRATION.md).
