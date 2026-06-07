"""Local SGD trainer on worker."""

from __future__ import annotations

import copy
from collections import OrderedDict

import torch
import torch.nn as nn

from common import config
from common.model import get_resnet18


class Trainer:
    def __init__(self, num_classes: int = 100) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = get_resnet18(num_classes).to(self.device)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=config.LR_INIT,
            momentum=config.MOMENTUM,
            weight_decay=config.WEIGHT_DECAY,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=200)
        self.criterion = nn.CrossEntropyLoss()

    def set_params(self, params: OrderedDict) -> None:
        state = self.model.state_dict()
        for name, arr in params.items():
            if name in state:
                state[name] = torch.as_tensor(arr, device=self.device)
        self.model.load_state_dict(state)

    def get_params_numpy(self) -> OrderedDict:
        result: OrderedDict = OrderedDict()
        for name, tensor in self.model.state_dict().items():
            result[name] = tensor.detach().cpu().numpy().astype("float32")
        return result

    def train_local_steps(self, dataloader, k: int = 20) -> float:
        self.model.train()
        losses = []
        data_iter = iter(dataloader)
        for _ in range(k):
            try:
                inputs, targets = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                inputs, targets = next(data_iter)
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            losses.append(float(loss.item()))
        return sum(losses) / max(len(losses), 1)

    def compute_delta(self, params_before: OrderedDict) -> OrderedDict:
        delta: OrderedDict = OrderedDict()
        current = self.get_params_numpy()
        for name in params_before:
            delta[name] = current[name] - params_before[name]
        return delta

    @property
    def learning_rate(self) -> float:
        return self.optimizer.param_groups[0]["lr"]
