import numpy as np
from flwr.common import ArrayRecord
from flwr.serverapp.strategy import FedAvg


def _scaffold_step(c, global_arrays, client_models, steps, lr, num_devices, global_lr):
    new_x = []
    new_c = [np.array(c_l, dtype=np.float64) for c_l in c]
    for layer in range(len(global_arrays)):
        g = global_arrays[layer].astype(np.float64)
        stack = np.stack([y[layer].astype(np.float64) for y in client_models], axis=0)
        mean = stack.mean(axis=0)
        if np.issubdtype(global_arrays[layer].dtype, np.floating):
            new_x.append(
                np.asarray(g + global_lr * (mean - g), dtype=global_arrays[layer].dtype)
            )
            drift = np.zeros_like(g)
            for y, k in zip(client_models, steps):
                drift += -c[layer] + (g - y[layer].astype(np.float64)) / (max(k, 1.0) * lr)
            new_c[layer] = c[layer] + drift / num_devices
        else:
            new_x.append(np.asarray(np.round(mean), dtype=global_arrays[layer].dtype))
    return new_x, new_c


class SCAFFOLD(FedAvg):
    def __init__(
        self,
        *args,
        lr: float = 0.01,
        global_lr: float = 1.0,
        num_devices: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._lr = lr
        self._global_lr = global_lr
        self._num_devices = num_devices
        self._global = None
        self._c = None

    def configure_train(self, server_round, arrays, config, grid):
        self._global = arrays.to_numpy_ndarrays()
        if self._c is None:
            self._c = [np.zeros_like(a, dtype=np.float64) for a in self._global]
        messages = list(super().configure_train(server_round, arrays, config, grid))
        control = ArrayRecord([c_l.astype(np.float32) for c_l in self._c])
        for message in messages:
            message.content["control"] = control
        return messages

    def aggregate_train(self, server_round, replies):
        replies = list(replies)
        _, metrics = super().aggregate_train(server_round, replies)
        valid = [reply for reply in replies if not reply.has_error()]
        if not valid or self._global is None:
            return None, metrics
        client_models = [
            reply.content[self.arrayrecord_key].to_numpy_ndarrays() for reply in valid
        ]
        steps = [
            float(next(iter(reply.content.metric_records.values()))["scaffold-steps"])
            for reply in valid
        ]
        num_devices = self._num_devices or len(client_models)
        new_x, self._c = _scaffold_step(
            self._c,
            self._global,
            client_models,
            steps,
            self._lr,
            num_devices,
            self._global_lr,
        )
        return ArrayRecord.from_numpy_ndarrays(new_x), metrics
