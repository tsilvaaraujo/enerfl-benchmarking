import numpy as np
from flwr.common import ArrayRecord
from flwr.serverapp.strategy import FedAvg


def _fedexp_step(global_arrays, client_arrays, epsilon):
    count = len(client_arrays)
    means = []
    deltas_bar = []
    sum_sq_delta_i = 0.0
    sq_delta_bar = 0.0
    for layer, g in enumerate(global_arrays):
        stack = np.stack([c[layer].astype(np.float64) for c in client_arrays], axis=0)
        mean = stack.mean(axis=0)
        means.append(mean)
        delta_bar = g.astype(np.float64) - mean
        deltas_bar.append(delta_bar)
        if np.issubdtype(g.dtype, np.floating):
            sq_delta_bar += float(np.sum(delta_bar * delta_bar))
            sum_sq_delta_i += float(np.sum((g.astype(np.float64) - stack) ** 2))

    denominator = 2.0 * count * (sq_delta_bar + epsilon)
    eta = max(1.0, sum_sq_delta_i / denominator) if denominator > 0 else 1.0

    new_global = []
    for g, delta_bar, mean in zip(global_arrays, deltas_bar, means):
        if np.issubdtype(g.dtype, np.floating):
            new_global.append(np.asarray(g.astype(np.float64) - eta * delta_bar, dtype=g.dtype))
        else:
            new_global.append(np.asarray(np.round(mean), dtype=g.dtype))
    return new_global, eta


class FedExP(FedAvg):
    def __init__(self, *args, epsilon: float = 1e-3, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._epsilon = epsilon
        self._global = None

    def configure_train(self, server_round, arrays, config, grid):
        self._global = arrays.to_numpy_ndarrays()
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
        new_global, eta = _fedexp_step(self._global, client_arrays, self._epsilon)
        if metrics is not None:
            metrics["server_step_size"] = eta
        return ArrayRecord.from_numpy_ndarrays(new_global), metrics
