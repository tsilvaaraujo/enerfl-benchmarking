import torch
import torch.nn as nn
from ogb.graphproppred import PygGraphPropPredDataset
from ogb.graphproppred.mol_encoder import AtomEncoder
from torch_geometric.loader import DataListLoader, DataLoader
from torch_geometric.nn import GINConv, GINEConv, global_add_pool


def register_pyg_safe_globals():
    """Allowlist PyG storage classes for torch.load under PyTorch 2.6 weights_only."""
    try:
        from torch.serialization import add_safe_globals
        from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
        from torch_geometric.data.storage import GlobalStorage
    except (ImportError, AttributeError):
        return
    add_safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage])


class GIN(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 300,
        num_classes: int = 2,
        num_layers: int = 5,
        node_encoder: str = "atom",
        edge_dim: int | None = None,
    ):
        super().__init__()
        self.node_encoder_kind = node_encoder
        if node_encoder == "atom":
            self.node_encoder = AtomEncoder(hidden_dim)
        else:
            self.node_encoder = nn.Embedding(1, hidden_dim)
        self.edge_dim = edge_dim
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            if edge_dim is not None:
                self.convs.append(GINEConv(mlp, train_eps=True, edge_dim=edge_dim))
            else:
                self.convs.append(GINConv(mlp, train_eps=True))
            self.norms.append(nn.BatchNorm1d(hidden_dim))
        self.lin = nn.Linear(hidden_dim, num_classes)

    def forward(self, data):
        x = self.node_encoder(data.x)
        edge_attr = None
        if self.edge_dim is not None and getattr(data, "edge_attr", None) is not None:
            edge_attr = data.edge_attr.float()
        for conv, norm in zip(self.convs, self.norms):
            if self.edge_dim is not None:
                x = torch.relu(norm(conv(x, data.edge_index, edge_attr)))
            else:
                x = torch.relu(norm(conv(x, data.edge_index)))
        x = global_add_pool(x, data.batch)
        return self.lin(x)


def partition_indices(num_graphs, num_partitions, partition_id, seed=42):
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(num_graphs, generator=generator).tolist()
    return permutation[partition_id::num_partitions]


def _add_node_zeros(data):
    data.x = torch.zeros(data.num_nodes, dtype=torch.long)
    return data


def load_graph_data(
    partition_id, num_partitions, batch_size, root, dataset_name, use_data_list=False
):
    register_pyg_safe_globals()
    transform = _add_node_zeros if dataset_name == "ogbg-ppa" else None
    dataset = PygGraphPropPredDataset(name=dataset_name, root=root, transform=transform)
    indices = partition_indices(len(dataset), num_partitions, partition_id)
    subset = dataset[torch.tensor(indices, dtype=torch.long)]
    split = int(0.8 * len(subset))
    train = subset[:split]
    test = subset[split:]
    loader_cls = DataListLoader if use_data_list else DataLoader
    train_loader = loader_cls(train, batch_size=batch_size, shuffle=True)
    test_loader = loader_cls(test, batch_size=batch_size)
    return train_loader, test_loader
