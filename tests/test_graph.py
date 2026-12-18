import pytest
import torch

try:
    from torch_geometric.data import Batch, Data

    from graph import GIN, partition_indices

    _GRAPH_AVAILABLE = True
except Exception:
    _GRAPH_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not _GRAPH_AVAILABLE, reason="torch_geometric/ogb not importable"
)


def test_partition_indices_are_disjoint_and_cover_all():
    shards = [set(partition_indices(20, 4, i)) for i in range(4)]
    assert set().union(*shards) == set(range(20))
    for i in range(4):
        for j in range(i + 1, 4):
            assert not (shards[i] & shards[j])


def _make_graph(num_nodes, num_edges, label):
    x = torch.zeros(num_nodes, 9, dtype=torch.long)
    edge_index = torch.randint(0, num_nodes, (2, num_edges), dtype=torch.long)
    return Data(x=x, edge_index=edge_index, y=torch.tensor([[label]]))


def test_gin_forward_returns_one_logit_row_per_graph():
    batch = Batch.from_data_list(
        [_make_graph(5, 8, 0), _make_graph(7, 10, 1), _make_graph(4, 6, 0)]
    )
    model = GIN(hidden_dim=32, num_classes=2, num_layers=3)
    model.train()
    logits = model(batch)
    assert logits.shape == (3, 2)


def test_gin_backward_flows_gradients():
    batch = Batch.from_data_list(
        [_make_graph(6, 10, 1), _make_graph(5, 8, 0)]
    )
    model = GIN(hidden_dim=16, num_classes=2, num_layers=2)
    model.train()
    loss = torch.nn.functional.cross_entropy(model(batch), batch.y.view(-1).long())
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
    )
