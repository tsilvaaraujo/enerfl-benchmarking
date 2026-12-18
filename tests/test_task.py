import task
from flwr_datasets.partitioner import DirichletPartitioner, IidPartitioner


def test_cifar100_is_registered():
    spec = task.DATASET_REGISTRY["CIFAR-100"]
    assert spec["hf_id"] == "uoft-cs/cifar100"
    assert spec["label_key"] == "fine_label"
    assert "CIFAR-100" in task.VISION_DATASETS
    assert task._infer_num_classes("CIFAR-100") == 100


def test_make_partitioner_defaults_to_iid(monkeypatch):
    monkeypatch.delenv("PARTITIONER", raising=False)
    partitioner = task._make_partitioner("CIFAR-100", 8)
    assert isinstance(partitioner, IidPartitioner)


def test_make_partitioner_uses_dirichlet_when_requested(monkeypatch):
    monkeypatch.setenv("PARTITIONER", "dirichlet")
    monkeypatch.setenv("DIRICHLET_ALPHA", "0.3")
    partitioner = task._make_partitioner("CIFAR-100", 8)
    assert isinstance(partitioner, DirichletPartitioner)
    assert partitioner._partition_by == "fine_label"
    assert partitioner._alpha[0] == 0.3