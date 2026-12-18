import torch


def flatten(tensors):
    return torch.cat([t.detach().reshape(-1).float() for t in tensors])


@torch.no_grad()
def sparsify(update_flat, residual_flat, fraction):
    corrected = update_flat + residual_flat
    k = int(fraction * corrected.numel())
    k = max(1, min(k, corrected.numel()))
    indices = torch.topk(corrected.abs(), k).indices
    values = corrected[indices]
    residual = corrected.clone()
    residual[indices] = 0.0
    return indices, values, residual
