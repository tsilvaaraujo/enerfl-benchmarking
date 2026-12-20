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


def test_mark_idle_writes_wait_phase_between_rounds(tmp_path):
    from enerfl import ClientProfiler
    from enerfl.analysis.phases import PhaseLog
    from enerfl.energy import PhaseLogWriter

    path = str(tmp_path / "node0.events.csv")
    stamps = iter([10, 20, 30, 40])
    writer = PhaseLogWriter(path, wall_clock=lambda: next(stamps))
    cp = ClientProfiler(enabled=True, phase_log=writer)

    with cp.stage("local_training"):
        pass
    client._mark_idle(cp)
    with cp.stage("model_creation"):
        pass
    writer.close()

    intervals = PhaseLog.from_csv(path).intervals(end_ns=40)
    assert [iv.phase for iv in intervals] == ["local_training", "wait", "model_creation"]
    wait = next(iv for iv in intervals if iv.phase == "wait")
    assert wait.end_ns - wait.start_ns == 10


def test_mark_idle_is_noop_when_profiler_disabled(tmp_path):
    from enerfl import ClientProfiler
    from enerfl.energy import PhaseLogWriter

    events = tmp_path / "node1.events.csv"
    cp = ClientProfiler(enabled=False, phase_log=PhaseLogWriter(str(events)))
    client._mark_idle(cp)
    assert not events.exists()
