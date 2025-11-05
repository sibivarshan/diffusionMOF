"""
Diffusion Noise Schedules

Implements various noise schedules for continuous and discrete diffusion.
"""

import torch
import numpy as np
from typing import Tuple


class DiffusionSchedule:
    """
    Base class for diffusion noise schedules.
    
    Implements variance-preserving (VP) and other schedules for continuous variables.
    """
    
    def __init__(
        self,
        timesteps: int = 1000,
        schedule: str = 'cosine',
        beta_start: float = 0.0001,
        beta_end: float = 0.02
    ):
        """
        Initialize diffusion schedule.
        
        Args:
            timesteps: Number of diffusion steps
            schedule: 'linear', 'cosine', 'sqrt'
            beta_start: Starting noise level
            beta_end: Ending noise level
        """
        self.timesteps = timesteps
        self.schedule = schedule
        
        # Compute beta schedule
        if schedule == 'linear':
            self.betas = torch.linspace(beta_start, beta_end, timesteps)
        
        elif schedule == 'cosine':
            # Cosine schedule from Improved DDPM
            s = 0.008
            steps = timesteps + 1
            x = torch.linspace(0, timesteps, steps)
            alphas_bar = torch.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
            alphas_bar = alphas_bar / alphas_bar[0]
            betas = 1 - (alphas_bar[1:] / alphas_bar[:-1])
            self.betas = torch.clip(betas, 0.0001, 0.9999)
        
        elif schedule == 'sqrt':
            # Square root schedule
            self.betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, timesteps) ** 2
        
        else:
            raise ValueError(f"Unknown schedule: {schedule}")
        
        # Compute alpha values
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([
            torch.tensor([1.0]),
            self.alphas_cumprod[:-1]
        ])
        
        # Useful precomputed values
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1.0)
    
    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Forward diffusion: q(x_t | x_0).
        
        Args:
            x_start: Initial data [B, ...]
            t: Timesteps [B]
            noise: Optional noise (sampled if None)
            
        Returns:
            Noisy data x_t
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alpha_t = self.sqrt_alphas_cumprod[t].view(-1, *([1] * (x_start.ndim - 1)))
        sqrt_one_minus_alpha_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, *([1] * (x_start.ndim - 1)))
        
        return sqrt_alpha_t * x_start + sqrt_one_minus_alpha_t * noise
    
    def get_coefficients(self, t: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Get schedule coefficients at timestep t."""
        sqrt_alpha = self.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t]
        sqrt_recip_alpha = self.sqrt_recip_alphas_cumprod[t]
        sqrt_recipm1_alpha = self.sqrt_recipm1_alphas_cumprod[t]
        
        return sqrt_alpha, sqrt_one_minus_alpha, sqrt_recip_alpha, sqrt_recipm1_alpha


class DiscreteDiffusionSchedule:
    """
    Discrete diffusion schedule for categorical variables (Z, A).
    
    Uses uniform corruption with class balancing.
    """
    
    def __init__(
        self,
        timesteps: int = 1000,
        num_classes: int = 119,  # Atomic numbers 1-118
        schedule: str = 'linear',
        class_balanced: bool = True
    ):
        """
        Initialize discrete diffusion schedule.
        
        Args:
            timesteps: Number of diffusion steps
            num_classes: Number of discrete classes
            schedule: Corruption schedule type
            class_balanced: Balance corruption by class frequency
        """
        self.timesteps = timesteps
        self.num_classes = num_classes
        
        # Corruption probabilities
        if schedule == 'linear':
            self.corruption_probs = torch.linspace(0.0, 0.9, timesteps)
        elif schedule == 'cosine':
            # Slower corruption at start
            x = torch.linspace(0, 1, timesteps)
            self.corruption_probs = 0.9 * (1 - torch.cos(x * np.pi / 2))
        else:
            raise ValueError(f"Unknown schedule: {schedule}")
    
    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        class_probs: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Corrupt discrete categories.
        
        Args:
            x_start: Original classes [B, ...]
            t: Timesteps [B]
            class_probs: Class distribution for sampling
            
        Returns:
            Corrupted classes
        """
        corruption_prob = self.corruption_probs[t]
        
        # Randomly corrupt
        mask = torch.rand_like(x_start.float()) < corruption_prob.view(-1, *([1] * (x_start.ndim - 1)))
        
        # Sample uniform classes where corrupted
        if class_probs is None:
            random_classes = torch.randint(0, self.num_classes, x_start.shape, device=x_start.device)
        else:
            # Sample from class distribution
            random_classes = torch.multinomial(
                class_probs.expand(x_start.numel(), -1),
                1
            ).view(x_start.shape)
        
        x_t = torch.where(mask, random_classes, x_start)
        return x_t
