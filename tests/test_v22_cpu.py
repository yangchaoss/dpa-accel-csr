import pytest
import torch

from musa_ops import build_v22_graph, v22_mask


def _case(requires_grad=False):
    xyz = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
          [2.0, 0.0, 0.0], [0.5, 0.5, 0.0]]],
        dtype=torch.float32,
        requires_grad=requires_grad,
    )
    types = torch.tensor([[0, 1, 0, 0, -1]], dtype=torch.int64)
    owner = torch.tensor([[0, 1, 2, 0, 1]], dtype=torch.int64)
    return xyz, types, owner


def _scalar_mask(xyz, types, nloc, cutoff):
    frames, nall, _ = xyz.shape
    result = torch.zeros((frames, nloc, nall), dtype=torch.bool)
    for frame in range(frames):
        for row in range(nloc):
            for col in range(nall):
                if row == col or types[frame, row] < 0 or types[frame, col] < 0:
                    continue
                delta = xyz[frame, col] - xyz[frame, row]
                distance = torch.sqrt((delta[0] ** 2 + delta[2] ** 2) + delta[1] ** 2)
                result[frame, row, col] = distance <= cutoff
    return result


def test_mask_matches_scalar_reference_and_inclusive_cutoff():
    xyz, types, _ = _case()
    actual = v22_mask(xyz, types, 3, 1.0)
    expected = _scalar_mask(xyz, types, 3, 1.0)
    assert torch.equal(actual, expected)
    assert actual[0, 0, 1] and actual[0, 0, 2]
    assert actual[0, 1, 3]  # periodic image owner 0 is at distance 1
    assert not actual[0, :, 4].any()
    checks = torch.library.opcheck(v22_mask, (xyz, types, 3, 1.0), raise_exception=False)
    assert all(value == "SUCCESS" for value in checks.values()), checks


def test_graph_edges_csr_and_differentiable_vectors():
    xyz, types, owner = _case(requires_grad=True)
    graph = build_v22_graph(xyz, types, owner, 3, 1.0)
    assert graph.n_node.tolist() == [3]
    assert torch.equal(graph.edge_mask, torch.ones_like(graph.edge_mask))
    dst = graph.edge_index[1]
    src = graph.edge_index[0]
    sorted_dst = dst[graph.destination_order]
    assert bool((sorted_dst[1:] >= sorted_dst[:-1]).all())
    assert int(graph.destination_row_ptr[-1]) == graph.edge_index.shape[1]
    assert int(graph.source_row_ptr[-1]) == graph.edge_index.shape[1]
    sorted_src = src[graph.source_order]
    assert bool((sorted_src[1:] >= sorted_src[:-1]).all())
    graph.edge_vec.square().sum().backward()
    assert xyz.grad is not None and torch.isfinite(xyz.grad).all()


def test_empty_neighbor_graph_has_valid_csr():
    xyz = torch.tensor([[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]]])
    types = torch.zeros((1, 2), dtype=torch.int64)
    owner = torch.arange(2).view(1, 2)
    graph = build_v22_graph(xyz, types, owner, 2, 0.5)
    assert graph.edge_index.shape == (2, 0)
    assert graph.edge_vec.shape == (0, 3)
    assert graph.destination_row_ptr.tolist() == [0, 0, 0]


def test_owner_out_of_local_range_is_rejected_fail_closed():
    xyz = torch.tensor([[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]])
    types = torch.zeros((1, 2), dtype=torch.int64)
    owner = torch.tensor([[0, 2]], dtype=torch.int64)  # 2 is outside [0, nloc)
    with pytest.raises(ValueError, match="owner"):
        build_v22_graph(xyz, types, owner, 2, 1.0)
    negative = torch.tensor([[0, -1]], dtype=torch.int64)
    with pytest.raises(ValueError, match="owner"):
        build_v22_graph(xyz, types, negative, 2, 1.0)
