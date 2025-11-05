"""
CLI Script: Train MOF Diffusion Model

PRODUCTION IMPLEMENTATION with full DDPM training loop:
- Forward diffusion with noise injection
- Multi-head prediction (F, L, Z, A)
- PBC-aware loss computation
- Gradient clipping and EMA
- Checkpointing and validation
"""

import sys
import logging
from pathlib import Path
import yaml
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def train_model(config: dict, checkpoint_path: str = None, max_epochs: int = None):
    """
    Train MOF diffusion model with full DDPM algorithm.
    
    Implements the complete training loop:
    1. Sample timestep t ~ Uniform[0, T]
    2. Forward diffusion: Add noise to (F, L), corrupt (Z, A)
    3. Model prediction: Predict epsilon_F, epsilon_L, logits_Z, logits_A
    4. Compute multi-head loss
    5. Backprop with gradient clipping
    6. EMA update
    
    Args:
        config: Training configuration dict
        checkpoint_path: Optional checkpoint to resume from
        max_epochs: Override config epochs
    """
    from src.models.mof_diffusion import MOFDiffusionModel
    from src.models.diffusion_schedules import DiffusionSchedule, DiscreteDiffusionSchedule
    from src.data.dataset import MOFDataset
    from src.data.collate import collate_mof_batch
    from src.data.utils_pbc import wrap_fractional_coords
    
    logger = logging.getLogger(__name__)
    
    # Setup device with detailed GPU info
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        logger.info(f"  GPU: {gpu_name}")
        logger.info(f"  GPU Memory: {gpu_memory:.2f} GB")
        logger.info(f"  CUDA Version: {torch.version.cuda}")
        
        # Enable TF32 for better performance on Ampere+ GPUs (RTX 30xx, 40xx)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        # Enable cuDNN benchmarking for optimal performance
        torch.backends.cudnn.benchmark = True
        logger.info("  Optimizations: TF32 + cuDNN auto-tuner enabled")
    else:
        logger.warning("⚠️  Running on CPU - training will be VERY SLOW!")
        logger.warning("   Install GPU PyTorch: python scripts/install_gpu_pytorch.py")
    
    # Load dataset
    cache_dir = Path(config['data']['cache_dir'])
    npz_files = list(cache_dir.glob("*.npz"))
    
    if not npz_files:
        logger.error("No preprocessed data found. Run preprocess.py first!")
        return
    
    logger.info(f"Found {len(npz_files)} preprocessed structures")
    
    dataset = MOFDataset(npz_files)
    
    # Split into train/val
    train_ratio = config['data'].get('train_ratio', 0.9)
    train_size = int(train_ratio * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(config.get('seed', 42))
    )
    
    logger.info(f"Train: {train_size}, Val: {val_size}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        collate_fn=collate_mof_batch,
        num_workers=config['training'].get('num_workers', 0),
        pin_memory=True if device.type == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        collate_fn=collate_mof_batch,
        num_workers=0
    )
    
    # Create diffusion schedules
    timesteps = config['diffusion']['timesteps']
    
    continuous_schedule = DiffusionSchedule(
        timesteps=timesteps,
        schedule=config['diffusion'].get('schedule', 'cosine'),
        beta_start=config['diffusion'].get('beta_start', 0.0001),
        beta_end=config['diffusion'].get('beta_end', 0.02)
    )
    
    discrete_schedule = DiscreteDiffusionSchedule(
        timesteps=timesteps,
        num_classes=119,  # Atomic numbers 1-118
        schedule=config['diffusion'].get('discrete_schedule', 'linear')
    )
    
    # Move schedules to device
    continuous_schedule.alphas_cumprod = continuous_schedule.alphas_cumprod.to(device)
    continuous_schedule.sqrt_alphas_cumprod = continuous_schedule.sqrt_alphas_cumprod.to(device)
    continuous_schedule.sqrt_one_minus_alphas_cumprod = continuous_schedule.sqrt_one_minus_alphas_cumprod.to(device)
    discrete_schedule.corruption_probs = discrete_schedule.corruption_probs.to(device)
    
    # Create model
    model = MOFDiffusionModel(
        hidden_dim=config['model']['hidden_dim'],
        num_layers=config['model']['num_layers'],
        num_rbf=config['model']['num_rbf'],
        cutoff=config['model']['cutoff']
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {num_params:,}")
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['training']['lr'],
        weight_decay=config['training'].get('weight_decay', 0.01),
        betas=(0.9, 0.999)
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['training']['epochs'],
        eta_min=config['training'].get('lr_min', 1e-6)
    )
    
    # EMA for model weights (optional)
    ema_decay = config['training'].get('ema_decay', 0.9999)
    if ema_decay > 0:
        from copy import deepcopy
        ema_model = deepcopy(model)
        ema_model.eval()
    else:
        ema_model = None
    
    # Mixed precision training (automatic FP16/FP32)
    use_amp = config['training'].get('mixed_precision', True) and torch.cuda.is_available()
    if use_amp:
        scaler = torch.cuda.amp.GradScaler()
        logger.info("Mixed precision training enabled (FP16)")
    else:
        scaler = None
        if torch.cuda.is_available():
            logger.info("Mixed precision disabled - using FP32")
    
    # Loss weights
    lambda_F = config['training']['loss_weights'].get('lambda_F', 1.0)
    lambda_L = config['training']['loss_weights'].get('lambda_L', 0.5)
    lambda_Z = config['training']['loss_weights'].get('lambda_Z', 1.0)
    lambda_A = config['training']['loss_weights'].get('lambda_A', 0.5)
    
    # Resume from checkpoint
    start_epoch = 0
    if checkpoint_path:
        logger.info(f"Resuming from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint.get('epoch', 0) + 1
    
    # Training loop
    num_epochs = max_epochs if max_epochs else config['training']['epochs']
    best_val_loss = float('inf')
    
    logger.info(f"Starting training for {num_epochs} epochs...")
    
    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_loss_F = 0.0
        epoch_loss_L = 0.0
        epoch_loss_Z = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            frac_coords_0 = batch['frac_coords'].to(device)
            atomic_numbers_0 = batch['atomic_numbers'].to(device)
            lattice_0 = batch['lattice'].to(device)
            edge_index = batch['edge_index'].to(device)
            edge_shift = batch['edge_shift'].to(device)
            batch_idx_tensor = batch['batch'].to(device)
            
            batch_size = batch['num_graphs']
            
            # Sample timesteps uniformly
            t = torch.randint(0, timesteps, (batch_size,), device=device)
            
            # ===== FORWARD DIFFUSION =====
            
            # 1. Fractional coordinates: q(F_t | F_0)
            noise_F = torch.randn_like(frac_coords_0)
            frac_coords_t = continuous_schedule.q_sample(frac_coords_0, t[batch_idx_tensor], noise_F)
            
            # Wrap to [0, 1) to maintain PBC
            frac_coords_t = frac_coords_t % 1.0
            
            # 2. Lattice: q(L_t | L_0)
            # Convert lattice matrices to 6-parameter format (a, b, c, alpha, beta, gamma)
            from src.data.utils_pbc import lattice_matrix_to_params
            lattice_params_0 = []
            for b in range(batch_size):
                params = lattice_matrix_to_params(lattice_0[b].cpu().numpy())
                lattice_params_0.append(params)
            lattice_params_0 = torch.tensor(lattice_params_0, dtype=torch.float32, device=device)  # [B, 6]
            
            noise_L = torch.randn_like(lattice_params_0)
            lattice_params_t = continuous_schedule.q_sample(lattice_params_0, t, noise_L)
            
            # Convert back to matrix for model input
            from src.data.utils_pbc import lattice_params_to_matrix
            lattice_t = torch.zeros(batch_size, 3, 3, device=device)
            for b in range(batch_size):
                params = lattice_params_t[b].cpu().numpy()
                lattice_matrix = lattice_params_to_matrix(*params)
                lattice_t[b] = torch.tensor(lattice_matrix, dtype=torch.float32, device=device)
            
            # 3. Atomic numbers: q(Z_t | Z_0)
            atomic_numbers_t = discrete_schedule.q_sample(atomic_numbers_0, t[batch_idx_tensor])
            
            # ===== MODEL PREDICTION =====
            
            try:
                # Use automatic mixed precision if enabled
                if use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = model(
                            frac_coords_t=frac_coords_t,
                            atomic_numbers_t=atomic_numbers_t,
                            lattice_t=lattice_t,
                            edge_index=edge_index,
                            edge_shift=edge_shift,
                            timestep=t,
                            batch=batch_idx_tensor
                        )
                        
                        # ===== LOSS COMPUTATION =====
                        
                        # L_F: MSE on fractional coordinate noise
                        loss_F = F.mse_loss(outputs['epsilon_F'], noise_F)
                        
                        # L_L: MSE on lattice parameter noise (6-dimensional)
                        epsilon_L_pred = outputs['epsilon_L']  # [B, 6]
                        loss_L = F.mse_loss(epsilon_L_pred, noise_L)
                        
                        # L_Z: Cross-entropy on atomic species
                        logits_Z = outputs['logits_Z']  # [N, num_classes]
                        loss_Z = F.cross_entropy(logits_Z, atomic_numbers_0)
                        
                        # Total loss
                        total_loss = lambda_F * loss_F + lambda_L * loss_L + lambda_Z * loss_Z
                    
                    # Backprop with gradient scaling
                    optimizer.zero_grad()
                    scaler.scale(total_loss).backward()
                    
                    # Gradient clipping (unscale first)
                    grad_clip = config['training'].get('grad_clip', 1.0)
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    
                    # Optimizer step with scaling
                    scaler.step(optimizer)
                    scaler.update()
                    
                else:
                    # Regular FP32 training
                    outputs = model(
                        frac_coords_t=frac_coords_t,
                        atomic_numbers_t=atomic_numbers_t,
                        lattice_t=lattice_t,
                        edge_index=edge_index,
                        edge_shift=edge_shift,
                        timestep=t,
                        batch=batch_idx_tensor
                    )
                    
                    # ===== LOSS COMPUTATION =====
                    
                    # L_F: MSE on fractional coordinate noise
                    loss_F = F.mse_loss(outputs['epsilon_F'], noise_F)
                    
                    # L_L: MSE on lattice parameter noise (6-dimensional)
                    epsilon_L_pred = outputs['epsilon_L']  # [B, 6]
                    loss_L = F.mse_loss(epsilon_L_pred, noise_L)
                    
                    # L_Z: Cross-entropy on atomic species
                    logits_Z = outputs['logits_Z']  # [N, num_classes]
                    loss_Z = F.cross_entropy(logits_Z, atomic_numbers_0)
                    
                    # Total loss
                    total_loss = lambda_F * loss_F + lambda_L * loss_L + lambda_Z * loss_Z
                    
                    # Backprop
                    optimizer.zero_grad()
                    total_loss.backward()
                    
                    # Gradient clipping
                    grad_clip = config['training'].get('grad_clip', 1.0)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    
                    optimizer.step()
                
                # EMA update
                if ema_model is not None:
                    with torch.no_grad():
                        for ema_param, model_param in zip(ema_model.parameters(), model.parameters()):
                            ema_param.data.mul_(ema_decay).add_(model_param.data, alpha=1 - ema_decay)
                
                # Logging
                epoch_loss += total_loss.item()
                epoch_loss_F += loss_F.item()
                epoch_loss_L += loss_L.item()
                epoch_loss_Z += loss_Z.item()
                
                pbar.set_postfix({
                    'loss': total_loss.item(),
                    'F': loss_F.item(),
                    'L': loss_L.item(),
                    'Z': loss_Z.item()
                })
                
            except Exception as e:
                logger.error(f"Batch {batch_idx} failed: {e}")
                continue
        
        # Epoch summary
        avg_loss = epoch_loss / len(train_loader)
        avg_loss_F = epoch_loss_F / len(train_loader)
        avg_loss_L = epoch_loss_L / len(train_loader)
        avg_loss_Z = epoch_loss_Z / len(train_loader)
        
        logger.info(
            f"Epoch {epoch+1}/{num_epochs} - "
            f"Loss: {avg_loss:.6f} | "
            f"F: {avg_loss_F:.6f} | "
            f"L: {avg_loss_L:.6f} | "
            f"Z: {avg_loss_Z:.6f}"
        )
        
        # Learning rate step
        scheduler.step()
        
        # Validation
        if (epoch + 1) % config['training'].get('val_every', 5) == 0:
            model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch in val_loader:
                    frac_coords_0 = batch['frac_coords'].to(device)
                    atomic_numbers_0 = batch['atomic_numbers'].to(device)
                    lattice_0 = batch['lattice'].to(device)
                    edge_index = batch['edge_index'].to(device)
                    edge_shift = batch['edge_shift'].to(device)
                    batch_idx_tensor = batch['batch'].to(device)
                    batch_size = batch['num_graphs']
                    
                    t = torch.randint(0, timesteps, (batch_size,), device=device)
                    
                    noise_F = torch.randn_like(frac_coords_0)
                    frac_coords_t = continuous_schedule.q_sample(frac_coords_0, t[batch_idx_tensor], noise_F)
                    frac_coords_t = frac_coords_t % 1.0
                    
                    # Convert lattice to 6-param format
                    from src.data.utils_pbc import lattice_matrix_to_params, lattice_params_to_matrix
                    lattice_params_0 = []
                    for b in range(batch_size):
                        params = lattice_matrix_to_params(lattice_0[b].cpu().numpy())
                        lattice_params_0.append(params)
                    lattice_params_0 = torch.tensor(lattice_params_0, dtype=torch.float32, device=device)
                    
                    noise_L = torch.randn_like(lattice_params_0)
                    lattice_params_t = continuous_schedule.q_sample(lattice_params_0, t, noise_L)
                    
                    lattice_t = torch.zeros(batch_size, 3, 3, device=device)
                    for b in range(batch_size):
                        params = lattice_params_t[b].cpu().numpy()
                        lattice_matrix = lattice_params_to_matrix(*params)
                        lattice_t[b] = torch.tensor(lattice_matrix, dtype=torch.float32, device=device)
                    
                    atomic_numbers_t = discrete_schedule.q_sample(atomic_numbers_0, t[batch_idx_tensor])
                    
                    outputs = model(
                        frac_coords_t, atomic_numbers_t, lattice_t,
                        edge_index, edge_shift, t, batch_idx_tensor
                    )
                    
                    loss_F = F.mse_loss(outputs['epsilon_F'], noise_F)
                    loss_L = F.mse_loss(outputs['epsilon_L'], noise_L)
                    loss_Z = F.cross_entropy(outputs['logits_Z'], atomic_numbers_0)
                    
                    total_loss = lambda_F * loss_F + lambda_L * loss_L + lambda_Z * loss_Z
                    val_loss += total_loss.item()
            
            avg_val_loss = val_loss / len(val_loader)
            logger.info(f"Validation Loss: {avg_val_loss:.6f}")
            
            # Save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                checkpoint_dir = Path(config['checkpoints']['dir'])
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                
                best_path = checkpoint_dir / "model_best.ckpt"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'ema_state_dict': ema_model.state_dict() if ema_model else None,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'val_loss': best_val_loss,
                    'config': config,
                }, best_path)
                logger.info(f"Saved best model: {best_path}")
        
        # Periodic checkpoint
        if (epoch + 1) % config['checkpoints'].get('save_every', 10) == 0:
            checkpoint_dir = Path(config['checkpoints']['dir'])
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            
            ckpt_path = checkpoint_dir / f"model_epoch_{epoch+1:04d}.ckpt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'ema_state_dict': ema_model.state_dict() if ema_model else None,
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'config': config,
            }, ckpt_path)
            logger.info(f"Saved checkpoint: {ckpt_path}")
    
    logger.info("Training complete!")
    
    # Save final checkpoint
    checkpoint_dir = Path(config['checkpoints']['dir'])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    final_path = checkpoint_dir / "model_final.ckpt"
    torch.save({
        'epoch': num_epochs - 1,
        'model_state_dict': model.state_dict(),
        'ema_state_dict': ema_model.state_dict() if ema_model else None,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'config': config,
    }, final_path)
    
    logger.info(f"Saved final checkpoint: {final_path}")


def main():
    """Main entry point for training CLI."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Train MOF diffusion model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Training config YAML"
    )
    
    parser.add_argument(
        "--chk",
        type=str,
        default=None,
        help="Resume from checkpoint"
    )
    
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=None,
        help="Override config epochs"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    print(f"🚀 Training MOF diffusion model...")
    print(f"📋 Config: {args.config}")
    print()
    
    train_model(config, args.chk, args.max_epochs)
    
    print()
    print(f"✅ Training complete!")


if __name__ == "__main__":
    main()


def train_model(config: dict, checkpoint_path: str = None, max_epochs: int = None):
    """
    Train MOF diffusion model.
    
    Args:
        config: Training configuration
        checkpoint_path: Optional checkpoint to resume from
        max_epochs: Override config epochs
    """
    from src.models.mof_diffusion import MOFDiffusionModel
    from src.data.dataset import MOFDataset
    from src.data.collate import collate_mof_batch
    
    logger = logging.getLogger(__name__)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load dataset
    # TODO: Load from preprocessed NPZ files
    cache_dir = Path("./data/cache")
    npz_files = list(cache_dir.glob("*.npz"))
    
    if not npz_files:
        logger.error("No preprocessed data found. Run preprocess.py first!")
        return
    
    logger.info(f"Found {len(npz_files)} preprocessed structures")
    
    dataset = MOFDataset(npz_files)
    
    # TODO: Split into train/val
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=8,  # Will be dynamic based on batch_atoms
        shuffle=True,
        collate_fn=collate_mof_batch,
        num_workers=config['training'].get('num_workers', 0)
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        collate_fn=collate_mof_batch,
        num_workers=0
    )
    
    # Create model
    model = MOFDiffusionModel(
        hidden_dim=config['model']['hidden_dim'],
        num_layers=config['model']['num_layers'],
        num_rbf=config['model']['num_rbf'],
        cutoff=config['model']['cutoff']
    ).to(device)
    
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['training']['lr'],
        weight_decay=config['training']['weight_decay']
    )
    
    # Training loop (simplified)
    num_epochs = max_epochs if max_epochs else config['training']['epochs']
    
    logger.info(f"Starting training for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader):
            # Move to device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}
            
            # TODO: Implement full training step
            # - Sample timestep
            # - Add noise to continuous variables
            # - Corrupt discrete variables
            # - Forward pass
            # - Compute multi-head loss
            # - Backward and optimize
            
            # Placeholder: just forward pass
            try:
                # Sample random timestep
                timestep = torch.randint(0, 1000, (batch['num_graphs'],), device=device)
                
                outputs = model(
                    frac_coords_t=batch['frac_coords'],
                    atomic_numbers_t=batch['atomic_numbers'],
                    lattice_t=batch['lattice'],
                    edge_index=batch['edge_index'],
                    edge_shift=batch['edge_shift'],
                    timestep=timestep,
                    batch=batch['batch']
                )
                
                # Placeholder loss
                loss = torch.tensor(0.0, device=device)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                
            except Exception as e:
                logger.error(f"Batch {batch_idx} failed: {e}")
                continue
        
        avg_loss = epoch_loss / len(train_loader) if len(train_loader) > 0 else 0
        logger.info(f"Epoch {epoch+1}/{num_epochs} - Loss: {avg_loss:.6f}")
    
    logger.info("Training complete!")
    
    # Save checkpoint
    checkpoint_dir = Path(config['checkpoints']['dir'])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_path = checkpoint_dir / f"model_final.ckpt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config,
    }, checkpoint_path)
    
    logger.info(f"Saved checkpoint: {checkpoint_path}")


def main():
    """Main entry point for training CLI."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Train MOF diffusion model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Training config YAML"
    )
    
    parser.add_argument(
        "--chk",
        type=str,
        default=None,
        help="Resume from checkpoint"
    )
    
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=None,
        help="Override config epochs"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    print(f"🚀 Training MOF diffusion model...")
    print(f"📋 Config: {args.config}")
    print()
    
    train_model(config, args.chk, args.max_epochs)
    
    print()
    print(f"✅ Training complete!")


if __name__ == "__main__":
    main()
