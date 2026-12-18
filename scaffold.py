import torch


@torch.no_grad()
def apply_control_correction(model, control, client_control):
    params = dict(model.named_parameters())
    state = model.state_dict()
    for (name, _), c_l, ci_l in zip(state.items(), control, client_control):
        if name in params:
            p = params[name]
            if p.grad is not None:
                p.grad.add_(c_l - ci_l)


@torch.no_grad()
def updated_client_control(client_control, control, global_state, local_state, steps, lr):
    scale = 1.0 / (max(steps, 1) * lr)
    return [
        ci - c + (g - y) * scale
        for ci, c, g, y in zip(client_control, control, global_state, local_state)
    ]
