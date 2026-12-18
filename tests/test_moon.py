import math
import types

import pytest
import torch
import torch.nn as nn

from moon import classifier_module, contrastive_loss, forward_with_features


def test_contrastive_loss_rewards_closeness_to_the_global_model():
    z = torch.tensor([[1.0, 0.0]])
    z_global = torch.tensor([[1.0, 0.0]])
    z_prev = torch.tensor([[0.0, 1.0]])
    loss = contrastive_loss(z, z_global, z_prev, tau=0.5)
    expected = -math.log(math.exp(2.0) / (math.exp(2.0) + 1.0))
    assert loss.item() == pytest.approx(expected, rel=1e-5)


def test_contrastive_loss_is_log2_when_prev_equals_global():
    z = torch.tensor([[1.0, 0.0]])
    same = torch.tensor([[1.0, 0.0]])
    loss = contrastive_loss(z, same, same.clone(), tau=0.5)
    assert loss.item() == pytest.approx(math.log(2.0), rel=1e-5)


def test_forward_with_features_captures_the_penultimate_representation():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    x = torch.randn(3, 4)
    logits, z = forward_with_features(model, model[2], x)
    assert torch.allclose(z, torch.relu(model[0](x)))
    assert torch.allclose(logits, model(x))


def test_classifier_module_selects_the_final_layer_by_model_name():
    fc = nn.Linear(2, 2)
    assert classifier_module(types.SimpleNamespace(fc=fc), "ResNet-50") is fc
    fc2 = nn.Linear(2, 2)
    assert classifier_module(types.SimpleNamespace(fc2=fc2), "SimpleCNN") is fc2
