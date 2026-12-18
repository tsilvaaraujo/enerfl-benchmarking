import torch
import torch.nn as nn
from ogb.graphproppred import PygGraphPropPredDataset
from ogb.graphproppred.mol_encoder import AtomEncoder
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_add_pool


class GIN(nn.Module):
    def __init__(self, hidden_dim: int = 300, num_classes: int = 2, num_layers: int = 5):
        super().__init__()
        self.atom_encoder = AtomEncoder(hidden_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINConv(mlp, train_eps=True))
            self.norms.append(nn.BatchNorm1d(hidden_dim))
        self.lin = nn.Linear(hidden_dim, num_classes)

    def forward(self, data):
        x = self.atom_encoder(data.x)
        for conv, norm in zip(self.convs, self.norms):
            x = torch.relu(norm(conv(x, data.edge_index)))
        x = global_add_pool(x, data.batch)
        return self.lin(x)


def partition_indices(num_graphs, num_partitions, partition_id, seed=42):
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(num_graphs, generator=generator).tolist()
    return permutation[partition_id::num_partitions]


def load_graph_data(partition_id, num_partitions, batch_size, root, dataset_name):
    dataset = PygGraphPropPredDataset(name=dataset_name, root=root)
    indices = partition_indices(len(dataset), num_partitions, partition_id)
    subset = dataset[torch.tensor(indices, dtype=torch.long)]
    split = int(0.8 * len(subset))
    train = subset[:split]
    test = subset[split:]
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test, batch_size=batch_size)
    return train_loader, test_loader
