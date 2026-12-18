import numpy as np
import pytest

from strategies.fedexp import _fedexp_step


def test_fedexp_extrapolates_beyond_the_uniform_mean():
    global_arrays = [np.zeros(2, dtype=np.float32)]
    clients = [
        [np.array([-3.0, 0.0], dtype=np.float32)],
        [np.array([1.0, 0.0], dtype=np.float32)],
        [np.array([-1.0, 0.0], dtype=np.float32)],
    ]
    new_global, eta = _fedexp_step(global_arrays, clients, epsilon=0.0)
    assert eta == pytest.approx(11.0 / 6.0)
    assert new_global[0] == pytest.approx(np.array([-11.0 / 6.0, 0.0]), abs=1e-4)


def test_fedexp_floors_at_one_when_clients_agree():
    global_arrays = [np.zeros(2, dtype=np.float32)]
    clients = [[np.array([-2.0, 0.0], dtype=np.float32)] for _ in range(4)]
    new_global, eta = _fedexp_step(global_arrays, clients, epsilon=0.0)
    assert eta == 1.0
    assert new_global[0] == pytest.approx(np.array([-2.0, 0.0]), abs=1e-6)


def test_fedexp_with_eta_one_matches_the_uniform_mean():
    global_arrays = [np.zeros(1, dtype=np.float32)]
    clients = [
        [np.array([2.0], dtype=np.float32)],
        [np.array([4.0], dtype=np.float32)],
    ]
    new_global, eta = _fedexp_step(global_arrays, clients, epsilon=1.0)
    assert eta == 1.0
    assert new_global[0] == pytest.approx(np.array([3.0]), abs=1e-6)


def test_fedexp_leaves_integer_buffers_as_the_rounded_mean():
    global_arrays = [np.zeros(1, dtype=np.float32), np.array([0], dtype=np.int64)]
    clients = [
        [np.array([-3.0], dtype=np.float32), np.array([2], dtype=np.int64)],
        [np.array([1.0], dtype=np.float32), np.array([4], dtype=np.int64)],
        [np.array([-1.0], dtype=np.float32), np.array([6], dtype=np.int64)],
    ]
    new_global, eta = _fedexp_step(global_arrays, clients, epsilon=0.0)
    assert eta == pytest.approx(11.0 / 6.0)
    assert new_global[1].dtype == np.int64
    assert new_global[1][0] == 4
