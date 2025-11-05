"""
Continuous Diffusion Prediction Heads

Predicts noise/velocity for continuous variables (F, L).
"""

import torch.nn as nn


class ContinuousHead(nn.Module):
    """Head for predicting continuous noise."""
    
    def __init__(self, hidden_dim, output_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, feats):
        """Return noise prediction."""
        return self.mlp(feats)
