"""
GPU Availability Checker

Checks CUDA/GPU setup and provides installation instructions if needed.
"""

import sys
import subprocess


def check_pytorch_gpu():
    """Check PyTorch GPU setup."""
    try:
        import torch
        
        print("="*70)
        print("PyTorch GPU Setup Check")
        print("="*70)
        print()
        
        print(f"✓ PyTorch installed: v{torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  cuDNN version: {torch.backends.cudnn.version()}")
            print(f"  Number of GPUs: {torch.cuda.device_count()}")
            print()
            
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"  GPU {i}: {props.name}")
                print(f"    - Compute Capability: {props.major}.{props.minor}")
                print(f"    - Total Memory: {props.total_memory / 1024**3:.2f} GB")
                print(f"    - Multi-Processors: {props.multi_processor_count}")
            print()
            print("✅ GPU is ready for training!")
            return True
        else:
            print()
            print("⚠️  CUDA not available - running on CPU")
            print()
            
            # Check if this is CPU-only PyTorch
            if '+cpu' in torch.__version__ or 'cpu' in torch.__version__:
                print("❌ You have CPU-only PyTorch installed")
                print()
                print("To enable GPU acceleration, reinstall PyTorch with CUDA support:")
                print()
                print("1. Uninstall current PyTorch:")
                print("   pip uninstall torch torchvision torchaudio")
                print()
                print("2. Check your CUDA version:")
                print("   nvidia-smi")
                print()
                print("3. Install PyTorch with CUDA (choose based on your CUDA version):")
                print()
                print("   For CUDA 11.8:")
                print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
                print()
                print("   For CUDA 12.1:")
                print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
                print()
                print("   For latest CUDA 12.x:")
                print("   pip install torch torchvision torchaudio")
                print()
            else:
                print("❌ No NVIDIA GPU detected or CUDA drivers not installed")
                print()
                print("To enable GPU:")
                print("1. Install NVIDIA GPU drivers: https://www.nvidia.com/Download/index.aspx")
                print("2. Install CUDA Toolkit: https://developer.nvidia.com/cuda-downloads")
                print("3. Reinstall PyTorch with CUDA support (see above)")
                print()
            
            return False
            
    except ImportError:
        print("❌ PyTorch not installed!")
        print("Install with: pip install torch torchvision torchaudio")
        return False


def check_nvidia_gpu():
    """Check if NVIDIA GPU is present."""
    print("="*70)
    print("NVIDIA GPU Check")
    print("="*70)
    print()
    
    try:
        result = subprocess.run(
            ['nvidia-smi'], 
            capture_output=True, 
            text=True,
            timeout=5
        )
        
        if result.returncode == 0:
            print("✓ NVIDIA GPU detected:")
            print()
            print(result.stdout)
            return True
        else:
            print("❌ nvidia-smi command failed")
            return False
            
    except FileNotFoundError:
        print("❌ nvidia-smi not found")
        print("   NVIDIA drivers may not be installed")
        return False
    except Exception as e:
        print(f"❌ Error checking GPU: {e}")
        return False


def check_cuda_toolkit():
    """Check CUDA toolkit installation."""
    print("="*70)
    print("CUDA Toolkit Check")
    print("="*70)
    print()
    
    try:
        result = subprocess.run(
            ['nvcc', '--version'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0:
            print("✓ CUDA Toolkit installed:")
            print(result.stdout)
            return True
        else:
            print("❌ nvcc command failed")
            return False
            
    except FileNotFoundError:
        print("❌ nvcc not found")
        print("   CUDA Toolkit may not be installed or not in PATH")
        print()
        print("   Download from: https://developer.nvidia.com/cuda-downloads")
        return False
    except Exception as e:
        print(f"❌ Error checking CUDA: {e}")
        return False


def main():
    """Run all checks."""
    print("\n" + "="*70)
    print(" "*20 + "GPU SETUP VERIFICATION")
    print("="*70 + "\n")
    
    # Check 1: NVIDIA GPU
    has_gpu = check_nvidia_gpu()
    print()
    
    # Check 2: CUDA Toolkit
    has_cuda = check_cuda_toolkit()
    print()
    
    # Check 3: PyTorch GPU support
    has_pytorch_gpu = check_pytorch_gpu()
    print()
    
    # Summary
    print("="*70)
    print("SUMMARY")
    print("="*70)
    print()
    
    if has_gpu and has_cuda and has_pytorch_gpu:
        print("✅ ALL CHECKS PASSED - GPU training ready!")
        print()
        print("You can now train with:")
        print("  python scripts/train.py --config configs/train_atomistic.yaml")
        print()
        print("Training will automatically use GPU for acceleration.")
    elif has_gpu and has_cuda:
        print("⚠️  GPU hardware detected but PyTorch needs GPU support")
        print()
        print("Follow the PyTorch installation instructions above.")
    elif has_gpu:
        print("⚠️  GPU detected but CUDA Toolkit not installed")
        print()
        print("Install CUDA Toolkit, then reinstall PyTorch with CUDA support.")
    else:
        print("ℹ️  No GPU detected - will train on CPU")
        print()
        print("Note: Training on CPU will be MUCH slower (10-100x)")
        print("Consider using:")
        print("  - Google Colab (free GPU): https://colab.research.google.com/")
        print("  - Kaggle Notebooks (free GPU): https://www.kaggle.com/code")
        print("  - AWS/Azure/GCP cloud GPUs")
    
    print()
    print("="*70)


if __name__ == "__main__":
    main()
