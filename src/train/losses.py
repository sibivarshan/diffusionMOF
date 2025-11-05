"""
Loss Functions

Multi-head loss for joint co-diffusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffusionLoss(nn.Module):
    """Joint loss for continuous and discrete diffusion."""
    
    def __init__(self, lambda_F=1.0, lambda_L=0.5, lambda_Z=1.0, lambda_A=0.5):
        super().__init__()
        self.lambda_F = lambda_F
        self.lambda_L = lambda_L
        self.lambda_Z = lambda_Z
        self.lambda_A = lambda_A
    
    def forward(self, predictions, targets):
        """Compute total loss."""
        # L_F: MSE on fractional coord noise (PBC-wrapped)
        loss_F = F.mse_loss(predictions['epsilon_F'], targets['epsilon_F'])
        
        # L_L: MSE on lattice noise
        loss_L = F.mse_loss(predictions['epsilon_L'], targets['epsilon_L'])
        
        # L_Z: Cross-entropy on species
        loss_Z = F.cross_entropy(predictions['logits_Z'], targets['atomic_numbers'])
        
        # L_A: Cross-entropy on bonds
        loss_A = F.cross_entropy(predictions['logits_A'], targets['bond_types'])
        
        total_loss = (
            self.lambda_F * loss_F +
            self.lambda_L * loss_L +
            self.lambda_Z * loss_Z +
            self.lambda_A * loss_A
        )
        
        return total_loss, {
            'loss_F': loss_F.item(),
            'loss_L': loss_L.item(),
            'loss_Z': loss_Z.item(),
            'loss_A': loss_A.item(),
        }
