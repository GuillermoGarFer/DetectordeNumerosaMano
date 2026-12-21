"""Clasificador de densidades ópticas."""
from torch import nn, Tensor

class Lector(nn.Module):
    """MLP regularizado: (N,64) densidades normalizadas → (N,10) logits."""
    def __init__(self) -> None:
        super().__init__()
        self.capas = nn.Sequential(nn.Linear(64, 96), nn.ReLU(), nn.Dropout(.12),
                                   nn.Linear(96, 48), nn.ReLU(), nn.Linear(48, 10))

    def forward(self, x: Tensor) -> Tensor:
        """Calcula diez logits por imagen, sin aplicar softmax."""
        return self.capas(x)
