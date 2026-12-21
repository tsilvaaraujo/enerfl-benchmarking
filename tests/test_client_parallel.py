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


def test_parallel_degree_base_model_is_one():
    assert client._parallel_degree(torch.nn.Linear(4, 2)) == 1


def test_parallel_degree_counts_data_parallel_device_ids():
    class _Wrapped:
        device_ids = [0, 1, 2]

    assert client._parallel_degree(_Wrapped()) == 3


def test_phase_log_target_reads_events_dir(monkeypatch):
    monkeypatch.setenv("ENERGY_EVENTS_DIR", "/results/custom")
    out_dir, host = client._phase_log_target()
    assert out_dir == "/results/custom"
    assert host and "." not in host


def test_make_profiler_marks_wait_after_a_round_when_enabled(tmp_path, monkeypatch):
    import time
    import types

    from enerfl.analysis.phases import PhaseLog

    monkeypatch.setenv("ENERGY_EVENTS_DIR", str(tmp_path))
    context = types.SimpleNamespace(run_config={"profiler-enabled": True})

    cp = client._make_profiler(context)
    with cp.stage("local_training"):
        pass
    cp.mark_idle()
    end_ns = time.time_ns() + 1_000_000_000

    files = list(tmp_path.glob("*.events.csv"))
    assert len(files) == 1
    phases = [iv.phase for iv in PhaseLog.from_csv(str(files[0])).intervals(end_ns=end_ns)]
    assert "local_training" in phases
    assert phases[-1] == "wait"


def test_make_profiler_is_disabled_when_profiler_disabled(tmp_path, monkeypatch):
    import types

    monkeypatch.setenv("ENERGY_EVENTS_DIR", str(tmp_path))
    context = types.SimpleNamespace(run_config={"profiler-enabled": False})

    cp = client._make_profiler(context)
    with cp.stage("local_training"):
        pass
    cp.mark_idle()
    assert list(tmp_path.glob("*.events.csv")) == []
