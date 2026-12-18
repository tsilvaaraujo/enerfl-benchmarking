import numpy as np
import pytest
import torch
import torch.nn as nn

from scaffold import apply_control_correction, updated_client_control
from strategies.scaffold import _scaffold_step


def test_scaffold_step_updates_model_and_control():
    c = [np.zeros(1)]
    global_arrays = [np.zeros(1, dtype=np.float32)]
    clients = [[np.array([2.0], np.float32)], [np.array([4.0], np.float32)]]
    new_x, new_c = _scaffold_step(
        c, global_arrays, clients, [1.0, 1.0], lr=0.5, num_devices=2, global_lr=1.0
    )
    assert new_x[0][0] == pytest.approx(3.0)
    assert new_c[0][0] == pytest.approx(-6.0)


def test_scaffold_step_applies_the_global_step_size():
    c = [np.zeros(1)]
    global_arrays = [np.zeros(1, dtype=np.float32)]
    clients = [[np.array([2.0], np.float32)], [np.array([4.0], np.float32)]]
    new_x, _ = _scaffold_step(
        c, global_arrays, clients, [1.0, 1.0], lr=0.5, num_devices=2, global_lr=0.5
    )
    assert new_x[0][0] == pytest.approx(1.5)


def test_scaffold_step_leaves_integer_buffer_control_untouched():
    c = [np.zeros(1), np.zeros(1)]
    global_arrays = [np.zeros(1, dtype=np.float32), np.array([0], dtype=np.int64)]
    clients = [
        [np.array([2.0], np.float32), np.array([2], np.int64)],
        [np.array([4.0], np.float32), np.array([4], np.int64)],
    ]
    new_x, new_c = _scaffold_step(
        c, global_arrays, clients, [1.0, 1.0], lr=0.5, num_devices=2, global_lr=1.0
    )
    assert new_x[1].dtype == np.int64
    assert new_x[1][0] == 3
    assert new_c[1][0] == 0.0


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(1, 1, bias=False)
        self.register_buffer("buf", torch.zeros(1))


def test_apply_control_correction_adds_drift_to_params_only():
    model = _Tiny()
    model.lin.weight.grad = torch.tensor([[0.5]])
    pairs = {
        "lin.weight": (torch.tensor([[0.2]]), torch.tensor([[0.1]])),
        "buf": (torch.tensor([0.9]), torch.tensor([0.3])),
    }
    order = list(model.state_dict().keys())
    control = [pairs[name][0] for name in order]
    client_control = [pairs[name][1] for name in order]
    apply_control_correction(model, control, client_control)
    assert torch.allclose(model.lin.weight.grad, torch.tensor([[0.6]]))
    assert torch.allclose(model.buf, torch.zeros(1))


def test_updated_client_control_matches_option_two():
    new = updated_client_control(
        [torch.tensor([1.0])],
        [torch.tensor([0.5])],
        [torch.tensor([2.0])],
        [torch.tensor([1.0])],
        steps=2,
        lr=0.5,
    )
    assert torch.allclose(new[0], torch.tensor([1.5]))
