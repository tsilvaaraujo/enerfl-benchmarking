import numpy as np
import torch

from strategies.topk import _topk_step
from topk import sparsify


def test_sparsify_keeps_the_largest_magnitude_entries():
    indices, values, residual = sparsify(
        torch.tensor([1.0, -3.0, 2.0, 0.5]), torch.zeros(4), fraction=0.5
    )
    assert sorted(indices.tolist()) == [1, 2]
    assert torch.allclose(values, torch.tensor([-3.0, 2.0]))
    assert torch.allclose(residual, torch.tensor([1.0, 0.0, 0.0, 0.5]))


def test_sparsify_accumulates_the_residual_as_error_feedback():
    indices, values, residual = sparsify(
        torch.zeros(4), torch.tensor([1.0, 0.0, 0.0, 0.5]), fraction=0.25
    )
    assert indices.tolist() == [0]
    assert torch.allclose(values, torch.tensor([1.0]))
    assert torch.allclose(residual, torch.tensor([0.0, 0.0, 0.0, 0.5]))


def test_topk_step_scatters_and_adds_the_update():
    global_arrays = [np.zeros(2, np.float32), np.zeros(2, np.float32)]
    updates = [(np.array([1, 2]), np.array([-3.0, 2.0]))]
    new = _topk_step(global_arrays, updates, 1)
    assert np.allclose(new[0], [0.0, -3.0])
    assert np.allclose(new[1], [2.0, 0.0])


def test_topk_step_averages_over_clients():
    new = _topk_step(
        [np.zeros(2, np.float32)],
        [(np.array([0]), np.array([4.0])), (np.array([0]), np.array([2.0]))],
        2,
    )
    assert np.allclose(new[0], [3.0, 0.0])


def test_topk_step_rounds_integer_buffers():
    global_arrays = [np.zeros(1, np.float32), np.array([5], np.int64)]
    new = _topk_step(global_arrays, [(np.array([1]), np.array([2.6]))], 1)
    assert new[1].dtype == np.int64
    assert new[1][0] == 8
