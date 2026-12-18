import numpy as np
import pytest
import torch

from feddyn_client import regularize_grads, updated_grad_state
from strategies.feddyn import _feddyn_step


def test_feddyn_step_applies_the_h_correction():
    global_arrays = [np.zeros(1, dtype=np.float32)]
    clients = [
        [np.array([1.0], dtype=np.float32)],
        [np.array([3.0], dtype=np.float32)],
    ]
    h = [np.zeros(1, dtype=np.float64)]
    new_global, new_h = _feddyn_step(
        global_arrays, clients, h, alpha=0.5, num_devices=2
    )
    assert new_h[0][0] == pytest.approx(-1.0)
    assert new_global[0][0] == pytest.approx(4.0)


def test_feddyn_step_accumulates_h_across_rounds():
    global_arrays = [np.zeros(1, dtype=np.float32)]
    clients = [[np.array([2.0], dtype=np.float32)]]
    h = [np.array([-1.0], dtype=np.float64)]
    _, new_h = _feddyn_step(global_arrays, clients, h, alpha=0.5, num_devices=1)
    assert new_h[0][0] == pytest.approx(-1.0 - 0.5 * 2.0)


def test_feddyn_step_rounds_integer_buffers():
    global_arrays = [np.zeros(1, dtype=np.float32), np.array([0], dtype=np.int64)]
    clients = [
        [np.array([1.0], dtype=np.float32), np.array([2], dtype=np.int64)],
        [np.array([3.0], dtype=np.float32), np.array([4], dtype=np.int64)],
    ]
    h = [np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64)]
    new_global, _ = _feddyn_step(global_arrays, clients, h, alpha=0.5, num_devices=2)
    assert new_global[1].dtype == np.int64
    assert new_global[1][0] == 3


def test_regularize_grads_adds_the_dynamic_term():
    p = torch.nn.Parameter(torch.tensor([2.0]))
    p.grad = torch.tensor([0.5])
    regularize_grads([p], [torch.tensor([1.0])], [torch.tensor([0.3])], alpha=0.5)
    assert torch.allclose(p.grad, torch.tensor([0.7]))


def test_updated_grad_state_subtracts_alpha_times_the_drift():
    new = updated_grad_state(
        [torch.tensor([0.3])], [torch.tensor([2.0])], [torch.tensor([1.0])], alpha=0.5
    )
    assert torch.allclose(new[0], torch.tensor([-0.2]))
