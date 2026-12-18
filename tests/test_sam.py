import pytest
import torch

from sam import SAM


def test_first_step_perturbs_by_rho_along_the_gradient():
    p = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    opt = SAM([p], torch.optim.SGD, rho=0.05, lr=0.1)
    p.grad = torch.tensor([3.0, 4.0])
    opt.first_step()
    assert torch.allclose(p.data, torch.tensor([3.03, 4.04]), atol=1e-5)


def test_second_step_restores_weights_then_applies_the_base_step():
    p = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    opt = SAM([p], torch.optim.SGD, rho=0.05, lr=0.1)
    p.grad = torch.tensor([3.0, 4.0])
    opt.first_step(zero_grad=True)
    p.grad = torch.tensor([1.0, 1.0])
    opt.second_step()
    assert torch.allclose(p.data, torch.tensor([2.9, 3.9]), atol=1e-5)


def test_the_perturbation_norm_equals_rho():
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0, 2.0]))
    opt = SAM([p], torch.optim.SGD, rho=0.1, lr=0.1)
    p.grad = torch.tensor([1.0, 2.0, 2.0])
    opt.first_step()
    assert float(opt.state[p]["e_w"].norm()) == pytest.approx(0.1, abs=1e-5)


def test_rho_must_be_non_negative():
    p = torch.nn.Parameter(torch.zeros(2))
    with pytest.raises(ValueError):
        SAM([p], torch.optim.SGD, rho=-0.1, lr=0.1)


def test_step_is_disabled():
    p = torch.nn.Parameter(torch.zeros(2))
    opt = SAM([p], torch.optim.SGD, rho=0.05, lr=0.1)
    with pytest.raises(RuntimeError):
        opt.step()


def test_sam_two_step_loop_decreases_the_loss():
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2)
    opt = SAM(model.parameters(), torch.optim.SGD, rho=0.05, lr=0.1, momentum=0.9)
    criterion = torch.nn.CrossEntropyLoss()
    x = torch.randn(16, 4)
    y = torch.randint(0, 2, (16,))
    first = criterion(model(x), y).item()
    for _ in range(25):
        opt.zero_grad()
        criterion(model(x), y).backward()
        opt.first_step(zero_grad=True)
        criterion(model(x), y).backward()
        opt.second_step(zero_grad=True)
    assert criterion(model(x), y).item() < first
