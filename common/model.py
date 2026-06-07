"""Model factory."""

from __future__ import annotations

import torch
from torchvision import models


def get_resnet18(num_classes: int = 100) -> torch.nn.Module:
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    return model
