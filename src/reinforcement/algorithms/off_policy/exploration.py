import torch

class BetaExploratoryMixturePolicy:
    def __init__(self, beta: float, decay: float) -> None:
        self._beta = beta
        self._decay = decay
        
    def sample(self, base_policy: torch.Tensor) -> torch.Tensor:
        exploratory_policy = torch.sigmoid(2 * torch.randn_like(base_policy))
        return (1 - self._beta) * base_policy + self._beta *  exploratory_policy
     
    def decay_step(self):
        self._beta = max(0, self._beta - self._decay)
        
    @property
    def beta(self):
        return self._beta