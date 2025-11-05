# MOF Diffusion - Quick Command Reference

## 🚀 Complete Pipeline (One Script)

Run the full interactive pipeline:
```powershell
.\run_pipeline.ps1
```

---

## 📋 Individual Commands

### 0️⃣ **GPU Setup (Do This First!)**

Check GPU status:
```powershell
python scripts/check_gpu.py
```

Install GPU PyTorch (if needed):
```powershell
python scripts/install_gpu_pytorch.py
```

---

### 1️⃣ **Verify Installation**

Run unit tests:
```powershell
pytest src/tests/ -v
```

Test algorithm implementations:
```powershell
python scripts/test_algorithms.py
```

---

### 2️⃣ **Data Preparation** (If you have CIF files)

Create CIF inventory:
```powershell
python scripts/inventory.py --root ./cifs --out data/splits/all_files.csv
```

Auto-repair CIF files:
```powershell
python scripts/sanitize_cifs.py `
    --in data/splits/all_files.csv `
    --out data/splits/cleaned.csv `
    --quarantine ./data/quarantine
```

Preprocess to graph tensors:
```powershell
python scripts/preprocess.py `
    --config configs/preprocess.yaml `
    --paths configs/paths.local.yaml
```

---

### 3️⃣ **Training**

Quick test (2 epochs, ~10 minutes on GPU):
```powershell
python scripts/train.py --config configs/train_atomistic.yaml --max_epochs 2
```

Full training (100 epochs, ~8-12 hours on GPU):
```powershell
python scripts/train.py --config configs/train_atomistic.yaml
```

Resume from checkpoint:
```powershell
python scripts/train.py `
    --config configs/train_atomistic.yaml `
    --chk outputs/checkpoints/model_epoch_0050.ckpt
```

With verbose logging:
```powershell
python scripts/train.py --config configs/train_atomistic.yaml --verbose
```

---

### 4️⃣ **Sampling**

Generate 10 structures:
```powershell
python scripts/sample.py `
    --config configs/sample.yaml `
    --checkpoint outputs/checkpoints/model_best.ckpt `
    --num 10 `
    --outdir outputs/samples
```

Generate 100 structures:
```powershell
python scripts/sample.py `
    --config configs/sample.yaml `
    --checkpoint outputs/checkpoints/model_best.ckpt `
    --num 100 `
    --outdir outputs/samples
```

Custom output directory:
```powershell
python scripts/sample.py `
    --config configs/sample.yaml `
    --checkpoint outputs/checkpoints/model_final.ckpt `
    --num 50 `
    --outdir outputs/samples_final `
    --verbose
```

---

### 5️⃣ **Export to CIF**

Export all samples:
```powershell
python scripts/export.py --input outputs/samples/ --out outputs/cif/
```

Export specific samples:
```powershell
python scripts/export.py --input outputs/samples/ --out outputs/cif_subset/ --max-files 10
```

---

### 6️⃣ **Evaluation** (Optional)

Evaluate generated structures:
```powershell
python scripts/evaluate.py --input outputs/cif/ --report outputs/evaluation_report.json
```

---

## 🎯 Quick Start (No CIF Files)

If you don't have CIF data yet, you can still test the pipeline:

```powershell
# 1. Install GPU PyTorch
python scripts/install_gpu_pytorch.py

# 2. Verify installation
python scripts/check_gpu.py
python scripts/test_algorithms.py

# 3. Quick training test (will fail without data, but tests the setup)
python scripts/train.py --config configs/train_atomistic.yaml --max_epochs 1

# Note: You'll get "No preprocessed data found" - this is expected!
```

**To get real results**, you need MOF CIF files. Download from:
- CoRE MOF Database: https://github.com/gregchung/gregchung.github.io/tree/master/CoRE-MOFs
- Cambridge Structural Database (CSD)
- Materials Project
- CCDC (Cambridge Crystallographic Data Centre)

---

## 📊 Monitor Training

### Watch GPU usage (in another terminal):
```powershell
nvidia-smi -l 1
```

### Watch training log:
```powershell
Get-Content outputs/train.log -Wait
```

---

## 🔧 Configuration

All parameters are in YAML files - edit them to customize:

### Training parameters:
```powershell
notepad configs/train_atomistic.yaml
```

Key settings:
```yaml
training:
  batch_size: 4              # Adjust for your GPU memory
  epochs: 100                # Total epochs
  lr: 0.0001                 # Learning rate
  mixed_precision: true      # Enable FP16 (recommended)
  
model:
  hidden_dim: 256            # Model size
  num_layers: 6              # Depth
```

### Sampling parameters:
```powershell
notepad configs/sample.yaml
```

Key settings:
```yaml
sampler:
  type: ddim                 # 'ddim' or 'ddpm'
  steps: 100                 # Sampling steps
  eta: 0.0                   # Stochasticity (0=deterministic)

generation:
  num_atoms_range: [50, 200] # Structure size
  allowed_elements: [6, 7, 8, 26, 29, 30]  # C, N, O, Fe, Cu, Zn
```

---

## 💾 Output Files

After running the pipeline:

```
diffusionMOF/
├── outputs/
│   ├── checkpoints/
│   │   ├── model_best.ckpt      # Best validation loss
│   │   ├── model_final.ckpt     # Final epoch
│   │   └── model_epoch_*.ckpt   # Periodic checkpoints
│   │
│   ├── samples/
│   │   ├── sample_0000.npz      # Generated structures (NPZ)
│   │   ├── sample_0000.json     # Metadata
│   │   └── ...
│   │
│   ├── cif/
│   │   ├── sample_0000.cif      # Exported CIF files
│   │   └── ...
│   │
│   └── evaluation_report.json   # Metrics
│
└── data/
    ├── cache/                   # Preprocessed graphs
    ├── splits/                  # Train/val splits
    └── quarantine/              # Failed CIF files
```

---

## 🐛 Troubleshooting

### "No preprocessed data found"
```powershell
# You need to preprocess CIF files first
python scripts/preprocess.py --config configs/preprocess.yaml --paths configs/paths.local.yaml
```

### "CUDA out of memory"
```yaml
# Reduce batch size in configs/train_atomistic.yaml
training:
  batch_size: 2  # or even 1
```

### "No module named 'src'"
```powershell
# Reinstall in editable mode
pip install -e .
```

### GPU not detected
```powershell
# Reinstall GPU PyTorch
python scripts/install_gpu_pytorch.py
```

---

## ⚡ Performance Tips

### For RTX 3050 (4GB VRAM):
```yaml
training:
  batch_size: 4              # Good balance
  mixed_precision: true      # Essential!
  
model:
  hidden_dim: 256            # Max recommended
  num_layers: 6              # Works well
```

### For faster sampling:
```yaml
sampler:
  type: ddim                 # Faster than ddpm
  steps: 50                  # Reduce from 100
  eta: 0.0                   # Deterministic
```

### For more diverse samples:
```yaml
sampler:
  type: ddpm                 # More stochastic
  steps: 100                 # More steps
  eta: 1.0                   # More randomness
```

---

## 📚 Additional Commands

### Relax structures (energy minimization):
```powershell
python scripts/relax.py --input outputs/cif/ --out outputs/relaxed/
```

### View structure info:
```powershell
python -c "from pymatgen.core import Structure; s = Structure.from_file('outputs/cif/sample_0000.cif'); print(s)"
```

### Batch process all CIFs:
```powershell
Get-ChildItem outputs/cif/*.cif | ForEach-Object { python your_analysis.py $_.FullName }
```

---

## 🎓 Complete Example Workflow

```powershell
# Step 1: Setup
python scripts/install_gpu_pytorch.py
python scripts/check_gpu.py

# Step 2: Prepare data (if you have CIFs)
python scripts/inventory.py --root ./cifs --out data/splits/all.csv
python scripts/sanitize_cifs.py --in data/splits/all.csv --out data/splits/clean.csv
python scripts/preprocess.py --config configs/preprocess.yaml --paths configs/paths.local.yaml

# Step 3: Quick test
python scripts/train.py --config configs/train_atomistic.yaml --max_epochs 2

# Step 4: Full training (leave overnight)
python scripts/train.py --config configs/train_atomistic.yaml

# Step 5: Generate structures
python scripts/sample.py --config configs/sample.yaml --checkpoint outputs/checkpoints/model_best.ckpt --num 100

# Step 6: Export
python scripts/export.py --input outputs/samples/ --out outputs/cif/

# Step 7: Evaluate
python scripts/evaluate.py --input outputs/cif/ --report outputs/report.json
```

---

## 🎉 You're Ready!

Use `.\run_pipeline.ps1` for an interactive guided workflow, or copy-paste individual commands as needed!
