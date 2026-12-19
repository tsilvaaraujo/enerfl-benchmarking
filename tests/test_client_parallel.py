import torch
from torch_geometric.data import Data

import client


def test_cpu_is_always_single_gpu(monkeypatch):
    monkeypatch.setenv("CLIENT_GPUS", "all")
    assert client._resolve_gpu_count(torch.device("cpu")) == 1


def test_all_uses_every_visible_gpu(monkeypatch):
    monkeypatch.setenv("CLIENT_GPUS", "all")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    assert client._resolve_gpu_count(torch.device("cuda", 0)) == 8


def test_default_stays_single_gpu(monkeypatch):
    monkeypatch.delenv("CLIENT_GPUS", raising=False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    assert client._resolve_gpu_count(torch.device("cuda", 0)) == 1


def test_explicit_count_is_capped_to_available(monkeypatch):
    monkeypatch.setenv("CLIENT_GPUS", "16")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    assert client._resolve_gpu_count(torch.device("cuda", 0)) == 8


def test_invalid_value_falls_back_to_single(monkeypatch):
    monkeypatch.setenv("CLIENT_GPUS", "banana")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    assert client._resolve_gpu_count(torch.device("cuda", 0)) == 1


def test_non_parallelizable_returns_base_model():
    model = torch.nn.Linear(3, 3)
    assert (
        client._forward_model(model, torch.device("cpu"), parallelizable=False) is model
    )


def test_cpu_parallelizable_returns_base_model(monkeypatch):
    monkeypatch.setenv("CLIENT_GPUS", "all")
    model = torch.nn.Linear(3, 3)
    assert (
        client._forward_model(model, torch.device("cpu"), parallelizable=True) is model
    )


def test_graph_single_gpu_returns_base_model():
    model = torch.nn.Linear(3, 3)
    assert (
        client._forward_model(
            model, torch.device("cpu"), parallelizable=False, is_graph=True
        )
        is model
    )


def test_extract_batch_graph_parallel_reads_labels_from_list():
    data_list = [
        Data(y=torch.tensor([[1]])),
        Data(y=torch.tensor([[0]])),
        Data(y=torch.tensor([[1]])),
    ]
    inputs, labels = client._extract_batch(
        data_list, torch.device("cpu"), graph_parallel=True
    )
    assert inputs is data_list
    assert labels.dtype == torch.long
    assert labels.tolist() == [1, 0, 1]
