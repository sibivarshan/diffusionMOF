"""
Discrete Diffusion Prediction Heads

Predicts logits for categorical variables (Z, A).
"""

import torch.nn as nn


class DiscreteHead(nn.Module):
    """Head for predicting discrete categorical variables."""
    
    def __init__(self, hidden_dim, num_classes):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, node_feats):
        """Return logits for classes."""
        return self.mlp(node_feats)
