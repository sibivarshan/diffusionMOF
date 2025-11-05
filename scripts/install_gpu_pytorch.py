"""
GPU Setup Script

Reinstalls PyTorch with CUDA support for your NVIDIA GPU.
"""

import subprocess
import sys


def run_command(cmd, description):
    """Run a command and print output."""
    print(f"\n{'='*70}")
    print(f"{description}")
    print(f"{'='*70}")
    print(f"Running: {cmd}")
    print()
    
    result = subprocess.run(cmd, shell=True, capture_output=False, text=True)
    
    if result.returncode != 0:
        print(f"❌ Failed: {description}")
        return False
    else:
        print(f"✓ Success: {description}")
        return True


def main():
    print("\n" + "="*70)
    print(" "*15 + "PyTorch GPU Installation")
    print("="*70)
    print()
    print("Detected: NVIDIA RTX 3050 with CUDA 12.8")
    print()
    print("This will:")
    print("  1. Uninstall CPU-only PyTorch")
    print("  2. Install PyTorch with CUDA 12.1 support")
    print("  3. Reinstall PyTorch Geometric for GPU")
    print()
    
    response = input("Continue? (y/n): ").strip().lower()
    
    if response != 'y':
        print("Aborted.")
        return
    
    # Step 1: Uninstall CPU PyTorch
    if not run_command(
        "pip uninstall -y torch torchvision torchaudio",
        "Step 1/3: Uninstalling CPU-only PyTorch"
    ):
        return
    
    # Step 2: Install GPU PyTorch (CUDA 12.1 - compatible with 12.8)
    if not run_command(
        "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121",
        "Step 2/3: Installing PyTorch with CUDA 12.1 support"
    ):
        return
    
    # Step 3: Reinstall PyTorch Geometric for GPU
    if not run_command(
        "pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.5.0+cu121.html",
        "Step 3/3: Installing PyTorch Geometric extensions"
    ):
        print("⚠️  PyTorch Geometric extensions failed, but PyTorch GPU should work")
    
    # Verify installation
    print("\n" + "="*70)
    print("Verifying Installation")
    print("="*70)
    
    subprocess.run([sys.executable, "-c", """
import torch
print('\\n✓ PyTorch version:', torch.__version__)
print('✓ CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('✓ CUDA version:', torch.version.cuda)
    print('✓ GPU device:', torch.cuda.get_device_name(0))
    print('✓ GPU memory:', f'{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB')
    print()
    print('🎉 GPU setup complete! You can now train on GPU.')
else:
    print('❌ CUDA still not available - installation may have failed')
"""])
    
    print("\n" + "="*70)
    print("Next Steps")
    print("="*70)
    print()
    print("Run GPU check again:")
    print("  python scripts/check_gpu.py")
    print()
    print("Start training on GPU:")
    print("  python scripts/train.py --config configs/train_atomistic.yaml")
    print()


if __name__ == "__main__":
    main()
