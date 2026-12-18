import pytest
import torch

from musa_ops import csr_gather, make_csr, segment_reduce_csr


def _view(dst, mask, nodes):
    key = torch.where(mask, dst, torch.full_like(dst, nodes))
    order = torch.argsort(key, stable=True)
    ptr = torch.searchsorted(key[order], torch.arange(nodes + 1, dtype=dst.dtype))
    return order, ptr


@pytest.mark.parametrize("layout", ["contiguous", "transposed", "offset"])
def test_forward_is_repeatable_and_matches_cpu_sum(layout):
    torch.manual_seed(177)
    edges, nodes, channels = 37, 7, 5
    dst = torch.arange(edges, dtype=torch.int64).remainder(nodes)
    mask = torch.arange(edges).remainder(6) != 2
    order, ptr = _view(dst, mask, nodes)
    if layout == "contiguous":
        data = torch.randn(edges, channels)
    elif layout == "transposed":
        data = torch.randn(channels, edges).transpose(0, 1)
    else:
        data = torch.randn(edges + 3, channels)[3:]
        assert data.storage_offset() != 0
    expected = torch.zeros(nodes, channels)
    expected.index_add_(0, dst[mask], data[mask])
    first = segment_reduce_csr(data, dst, order, ptr, mask)
    second = segment_reduce_csr(data, dst, order, ptr, mask)
    torch.testing.assert_close(first, expected, atol=2e-6, rtol=2e-6)
    assert torch.equal(first, second)
    checks = torch.library.opcheck(
        segment_reduce_csr, (data, dst, order, ptr, mask), raise_exception=False
    )
    assert all(value == "SUCCESS" for value in checks.values()), checks


def test_empty_rows_and_empty_edges():
    nodes, channels = 4, 3
    dst = torch.empty((0,), dtype=torch.int64)
    mask = torch.empty((0,), dtype=torch.bool)
    order, ptr = _view(dst, mask, nodes)
    data = torch.empty((0, channels), dtype=torch.float32)
    out = segment_reduce_csr(data, dst, order, ptr, mask)
    assert torch.equal(out, torch.zeros((nodes, channels)))


def test_first_and_second_derivatives_match_segment_counts():
    dst = torch.tensor([0, 1, 1, 3, 0, 2, 1], dtype=torch.int64)
    mask = torch.tensor([1, 1, 0, 1, 1, 1, 1], dtype=torch.bool)
    order, ptr = _view(dst, mask, 4)
    data = torch.randn((dst.numel(), 3), requires_grad=True)
    out = segment_reduce_csr(data, dst, order, ptr, mask)
    (grad,) = torch.autograd.grad(out.square().sum(), data, create_graph=True)
    (second,) = torch.autograd.grad(grad.sum(), data)
    counts = torch.bincount(dst[mask], minlength=4)
    expected = (2 * counts[dst] * mask).to(data.dtype)
    torch.testing.assert_close(second, expected[:, None].expand_as(data), atol=1e-6, rtol=1e-6)


def test_gather_is_masked_and_opcheck_passes():
    dst = torch.tensor([0, 1, 1, 2], dtype=torch.int64)
    mask = torch.tensor([1, 0, 1, 1], dtype=torch.bool)
    order, ptr = _view(dst, mask, 3)
    grad = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    got = csr_gather(grad, dst, order, ptr, mask)
    expected = grad[dst] * mask[:, None]
    assert torch.equal(got, expected)
    checks = torch.library.opcheck(csr_gather, (grad, dst, order, ptr, mask), raise_exception=False)
    assert all(value == "SUCCESS" for value in checks.values()), checks


def test_stale_order_or_row_pointer_is_rejected():
    dst = torch.tensor([0, 1, 0], dtype=torch.int64)
    mask = torch.ones(3, dtype=torch.bool)
    order, ptr = _view(dst, mask, 2)
    data = torch.ones((3, 2))
    with pytest.raises(ValueError, match="permutation"):
        segment_reduce_csr(data, dst, torch.zeros_like(order), ptr, mask)
    with pytest.raises(ValueError, match="row pointer"):
        segment_reduce_csr(data, dst, order, torch.zeros_like(ptr), mask)
