import numpy as np
from flwr.common import ArrayRecord
from flwr.serverapp.strategy import FedAvg


def _topk_step(global_arrays, client_updates, num_devices):
    sizes = [a.size for a in global_arrays]
    shapes = [a.shape for a in global_arrays]
    dim = int(sum(sizes))
    aggregate = np.zeros(dim, dtype=np.float64)
    for indices, values in client_updates:
        dense = np.zeros(dim, dtype=np.float64)
        dense[indices.astype(np.int64)] = values.astype(np.float64)
        aggregate += dense
    aggregate /= num_devices
    flat_global = np.concatenate(
        [a.astype(np.float64).reshape(-1) for a in global_arrays]
    )
    flat_new = flat_global + aggregate
    new_arrays = []
    offset = 0
    for array, size, shape in zip(global_arrays, sizes, shapes):
        chunk = flat_new[offset : offset + size].reshape(shape)
        if np.issubdtype(array.dtype, np.floating):
            new_arrays.append(np.asarray(chunk, dtype=array.dtype))
        else:
            new_arrays.append(np.asarray(np.round(chunk), dtype=array.dtype))
        offset += size
    return new_arrays


class TopK(FedAvg):
    def __init__(self, *args, num_devices: int | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._num_devices = num_devices
        self._global = None

    def configure_train(self, server_round, arrays, config, grid):
        self._global = arrays.to_numpy_ndarrays()
        return super().configure_train(server_round, arrays, config, grid)

    def aggregate_train(self, server_round, replies):
        replies = list(replies)
        valid = [reply for reply in replies if not reply.has_error()]
        metrics = None
        if valid:
            metrics = self.train_metrics_aggr_fn(
                [reply.content for reply in valid], self.weighted_by_key
            )
        if not valid or self._global is None:
            return None, metrics
        client_updates = [
            (
                reply.content["topk_indices"].to_numpy_ndarrays()[0],
                reply.content["topk_values"].to_numpy_ndarrays()[0],
            )
            for reply in valid
        ]
        num_devices = len(client_updates)
        new_arrays = _topk_step(self._global, client_updates, num_devices)
        return ArrayRecord.from_numpy_ndarrays(new_arrays), metrics
