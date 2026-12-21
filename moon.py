import torch
import torch.nn as nn
import torch.nn.functional as F


def classifier_module(model, model_name):
    if model_name == "EfficientNet-B0":
        return model.classifier[1]
    if model_name == "ResNet-50":
        return model.fc
    if model_name == "VGG-16":
        return model.classifier[6]
    if model_name == "ViT-B/16":
        return model.heads.head
    if model_name == "LSTM":
        return model.fc
    if model_name == "GIN":
        return model.lin
    return model.fc2


class _FeatureCapture:
    def __init__(self, module):
        self._module = module
        self._handle = None
        self.features = None

    def __enter__(self):
        def hook(_module, args):
            self.features = args[0]

        self._handle = self._module.register_forward_pre_hook(hook)
        return self

    def __exit__(self, *exc):
        self._handle.remove()


def forward_with_features(model, classifier, inputs):
    with _FeatureCapture(classifier) as capture:
        logits = model(inputs)
    return logits, capture.features


class FeatureReturningModel(nn.Module):
    """Wrap a model so forward returns both logits and penultimate features.

    MOON needs the representation feeding the classifier. Capturing it with a
    forward hook does not survive DataParallel replication, so this module
    resolves the classifier from its own model on each call and returns the
    features as part of the output, which DataParallel gathers correctly.
    """

    def __init__(self, model, model_name):
        super().__init__()
        self.model = model
        self._model_name = model_name

    def forward(self, inputs):
        classifier = classifier_module(self.model, self._model_name)
        return forward_with_features(self.model, classifier, inputs)


def contrastive_loss(z, z_global, z_prev, tau):
    z = torch.flatten(z, 1)
    z_global = torch.flatten(z_global, 1)
    z_prev = torch.flatten(z_prev, 1)
    positive = F.cosine_similarity(z, z_global, dim=1) / tau
    negative = F.cosine_similarity(z, z_prev, dim=1) / tau
    logits = torch.stack([positive, negative], dim=1)
    labels = torch.zeros(z.size(0), dtype=torch.long, device=z.device)
    return F.cross_entropy(logits, labels)
