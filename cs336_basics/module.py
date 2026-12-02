import torch
import torch.nn as nn


class Linear(nn.Module):
    def __init__(self, in_features, out_freatures, device=None, dtype=None):
        super().__init__()
        self.weights = torch.empty(
            in_features, out_freatures, dtype=dtype, device=device
        )
        std = 2 / (in_features + out_freatures)
        nn.init.trunc_normal_(self.weights, mean=0, std=std, a=-3 * std, b=3 * std)
        self.param = nn.Parameter(
            self.weights,
            requires_grad=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.param


class Embedding(nn.Module):
    def __init__(self, in_features, out_freatures, device=None, dtype=None):
        super().__init__()
        self.weights = torch.empty(
            in_features, out_freatures, dtype=dtype, device=device
        )
        nn.init.trunc_normal_(self.weights, mean=0, std=1, a=-3, b=3)
        self.param = nn.Parameter(
            self.weights,
            requires_grad=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.param[x]
