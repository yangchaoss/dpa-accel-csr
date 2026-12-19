# Route 2 integration: V22 and deterministic CSR

This is an independent Python/Triton package with no DeePMD imports or fixed
paths. Import from the checkout with `PYTHONPATH` or build/install it with the
target environment's Python packaging tools. MUSA kernels JIT-compile on their
first call; `torch_musa` and its matching Triton backend must already be
installed.

## Python API

```python
from musa_ops import build_v22_graph, segment_reduce_csr

graph = build_v22_graph(xyz, types, owner, nloc, cutoff)
summed = segment_reduce_csr(data, dst, order, row_ptr, mask)
```

`build_v22_graph` takes `xyz: [F, N_ext, 3]` FP32/FP64,
`types: [F, N_ext]` integral, and `owner: [F, N_ext]` integral tensors on one
device, plus integer `nloc` and finite cutoff. The caller enumerates periodic
images. The returned `DenseNeighborGraph` contains `n_node [F]`, directed
`edge_index [2, E]`, differentiable `edge_vec [E, 3]`, `edge_mask [E]`, and
stable source/destination CSR `order [E]` and `row_ptr [F*nloc+1]` views.

`segment_reduce_csr` takes strided FP32 `data: [E, C]`, integer `dst/order`,
int64 `row_ptr: [R+1]`, and bool `mask: [E]`, all on one device; it returns
`[R, C]` FP32 sums. Deterministic split-row reduction uses private partials and
a fixed final tree, with no atomic output updates. The H `opcheck` contract is
12/12 checks; parity uses `atol=2e-5, rtol=2e-5`.

## Target checks

```sh
python3 tests/opcheck_musa.py
python3 tests/benchmark_musa.py
```

The recorded H S5000 benchmark separately reports dense mask, full graph build
and CSR reduction device-event time. Its synthetic workload explicitly
provides extended periodic coordinates; it does not include periodic-image
enumeration or DeePMD end-to-end time.
