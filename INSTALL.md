# Installation Guide

## System Requirements

- **Python:** 3.10 or higher
- **OS:** Windows, Linux, or macOS
- **GPU:** NVIDIA GPU with CUDA support (recommended for training)
- **RAM:** 16GB+ recommended
- **Disk Space:** 10GB+ for datasets

## Quick Install (Recommended)

### Option 1: Automated GPU Setup

```powershell
# Clone the repository
git clone https://github.com/sibivarshan/diffusionMOF.git
cd diffusionMOF

# Install with GPU support (automatic)
python scripts/install_gpu_pytorch.py

# Install the package
pip install -e .
```

### Option 2: Manual Installation

#### Step 1: Install PyTorch with CUDA Support

**For NVIDIA GPU (RTX 3050, RTX 3060, etc.):**
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**For CPU-only (slower):**
```powershell
pip install torch torchvision torchaudio
```

#### Step 2: Install PyTorch Geometric

```powershell
pip install torch_geometric
```

#### Step 3: Install Other Dependencies

```powershell
pip install -r requirements.txt
```

#### Step 4: Install the Package

```powershell
pip install -e .
```

## Verification

Check your installation:

```powershell
# Check GPU setup
python scripts/check_gpu.py

# Run tests
pytest src/tests/ -v

# Test algorithms
python scripts/test_algorithms.py
```

**Expected output:**
```
✅ NVIDIA GPU detected: GeForce RTX 3050 Laptop
✅ CUDA Toolkit installed: 12.6
✅ PyTorch: GPU version (2.x.x+cu121)
✅ GPU is ready for training!
```

## Known Issues & Fixes

### Issue 1: "No module named 'pymatgen'"

```powershell
pip install pymatgen
```

### Issue 2: "Buffer dtype mismatch" (Windows)

**This is a known pymatgen/Windows issue and is already handled!**

Your code automatically falls back to a manual graph builder. You'll see warnings but processing continues normally.

### Issue 3: PyTorch CPU-only despite having GPU

**Fix:**
```powershell
# Uninstall CPU version
pip uninstall -y torch torchvision torchaudio

# Reinstall with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Verify
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### Issue 4: "CUDA out of memory" during training

**Fix:** Reduce batch size in `configs/train_atomistic.yaml`:
```yaml
training:
  batch_size: 2  # Reduce from 4 to 2 (or even 1)
  mixed_precision: true  # Enable FP16
```

### Issue 5: PyTorch Geometric installation fails

```powershell
# Install from conda-forge (alternative)
conda install -c conda-forge pytorch-geometric

# Or build from source
pip install git+https://github.com/pyg-team/pytorch_geometric.git
```

## Package Versions

### Core Dependencies

| Package | Version | Notes |
|---------|---------|-------|
| Python | 3.10+ | Required |
| PyTorch | 2.0+ | CUDA 12.1 recommended |
| PyTorch Geometric | 2.3+ | Auto-installs dependencies |
| pymatgen | 2024.8+ | Materials science |
| numpy | 1.25+ | <2.0 for compatibility |
| pandas | 2.0+ | Data processing |

### GPU Requirements

| GPU | VRAM | Batch Size | Training Time (100 epochs) |
|-----|------|------------|---------------------------|
| RTX 3050 | 4GB | 2-4 | ~8-12 hours |
| RTX 3060 | 12GB | 8-16 | ~4-6 hours |
| RTX 4070 | 12GB | 16-32 | ~3-4 hours |
| A100 | 40GB | 64-128 | ~1-2 hours |

## Environment Setup

### Using Conda (Recommended)

```powershell
# Create environment
conda create -n mof-diffusion python=3.10
conda activate mof-diffusion

# Install PyTorch with CUDA
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia

# Install PyTorch Geometric
conda install pyg -c pyg

# Install remaining dependencies
pip install -r requirements.txt
pip install -e .
```

### Using venv

```powershell
# Create environment
python -m venv venv

# Activate (Windows)
.\venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Follow manual installation steps above
```

## Troubleshooting

### Check Python Version

```powershell
python --version  # Should be 3.10+
```

### Check CUDA Version

```powershell
nvidia-smi  # Check CUDA version in top-right
nvcc --version  # Check CUDA toolkit
```

### Check Installed Packages

```powershell
pip list | Select-String "torch"
pip list | Select-String "pymatgen"
```

### Reinstall Everything (Nuclear Option)

```powershell
# Remove all packages
pip freeze | ForEach-Object { pip uninstall -y $_ }

# Start fresh
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install torch_geometric
pip install -r requirements.txt
pip install -e .
```

## Development Setup

For contributors:

```powershell
# Install development dependencies
pip install -r requirements.txt
pip install black isort flake8 pytest-cov

# Install pre-commit hooks
pip install pre-commit
pre-commit install

# Run tests with coverage
pytest --cov=src --cov-report=html

# Format code
black src/ scripts/
isort src/ scripts/

# Lint
flake8 src/ scripts/
```

## Next Steps

After installation:

1. **Verify setup:** `python scripts/check_gpu.py`
2. **Get CIF data:** Download MOF structures (CoRE, QMOF, etc.)
3. **Follow pipeline:** See `COMMANDS.md` for complete workflow
4. **Read docs:** Check `GPU_SETUP_GUIDE.md` for optimization tips

## Support

- **Issues:** https://github.com/sibivarshan/diffusionMOF/issues
- **Docs:** See `README.md` and `COMMANDS.md`
- **GPU Setup:** See `GPU_SETUP_GUIDE.md`

## License

This project uses MIT License. See `LICENSE` for details.
