import torch
from torch import nn


class BaselineFeedForwardNetwork(nn.Module):
    def __init__(self, input_dimension: int, hidden_units: int = 32) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dimension, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, 1),
        )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.network(input_tensor).squeeze(-1)


class OptimizedFeedForwardNetwork(nn.Module):
    def __init__(
        self,
        input_dimension: int,
        first_hidden_units: int = 128,
        second_hidden_units: int = 64,
        dropout_probability: float = 0.25,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dimension, first_hidden_units),
            nn.BatchNorm1d(first_hidden_units),
            nn.ReLU(),
            nn.Dropout(p=dropout_probability),
            nn.Linear(first_hidden_units, second_hidden_units),
            nn.BatchNorm1d(second_hidden_units),
            nn.ReLU(),
            nn.Dropout(p=dropout_probability),
            nn.Linear(second_hidden_units, 1),
        )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.network(input_tensor).squeeze(-1)
