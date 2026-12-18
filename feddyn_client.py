import torch


@torch.no_grad()
def regularize_grads(params, global_params, grad_state, alpha):
    for p, g0, gs in zip(params, global_params, grad_state):
        if p.grad is not None:
            p.grad.add_(alpha * (p - g0) - gs)


@torch.no_grad()
def updated_grad_state(grad_state, params, global_params, alpha):
    return [
        gs - alpha * (p - g0)
        for gs, p, g0 in zip(grad_state, params, global_params)
    ]
