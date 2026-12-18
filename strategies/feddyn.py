import numpy as np
from flwr.common import ArrayRecord
from flwr.serverapp.strategy import FedAvg


def _feddyn_step(global_arrays, client_arrays, h, alpha, num_devices):
    new_h = []
    new_global = []
    for layer, (g, h_l) in enumerate(zip(global_arrays, h)):
        g64 = g.astype(np.float64)
        stack = np.stack([c[layer].astype(np.float64) for c in client_arrays], axis=0)
        mean = stack.mean(axis=0)
        delta_sum = np.sum(stack - g64, axis=0)
        h_new = h_l - (alpha / num_devices) * delta_sum
        new_h.append(h_new)
        if np.issubdtype(g.dtype, np.floating):
            server = mean - (1.0 / alpha) * h_new
            new_global.append(np.asarray(server, dtype=g.dtype))
        else:
            new_global.append(np.asarray(np.round(mean), dtype=g.dtype))
    return new_global, new_h


class FedDyn(FedAvg):
    def __init__(self, *args, alpha: float = 0.1, num_devices: int | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._alpha = alpha
        self._num_devices = num_devices
        self._global = None
        self._h = None

    def configure_train(self, server_round, arrays, config, grid):
        self._global = arrays.to_numpy_ndarrays()
        if self._h is None:
            self._h = [np.zeros_like(a, dtype=np.float64) for a in self._global]
        return super().configure_train(server_round, arrays, config, grid)

    def aggregate_train(self, server_round, replies):
        replies = list(replies)
        _, metrics = super().aggregate_train(server_round, replies)
        valid = [reply for reply in replies if not reply.has_error()]
        if not valid or self._global is None:
            return None, metrics
        client_arrays = [
            reply.content[self.arrayrecord_key].to_numpy_ndarrays() for reply in valid
        ]
        num_devices = self._num_devices or len(client_arrays)
        new_global, self._h = _feddyn_step(
            self._global, client_arrays, self._h, self._alpha, num_devices
        )
        return ArrayRecord.from_numpy_ndarrays(new_global), metrics
