# MOF-Diffusion: Production-Grade 3D Generative Diffusion for Metal-Organic Frameworks

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3.1-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

**MOF-Diffusion** is a production-grade pipeline for generating novel Metal-Organic Frameworks (MOFs) using equivariant diffusion models with periodic boundary conditions (PBC). The system performs **joint co-diffusion** over:

- **Z**: Atomic species (discrete categorical diffusion)
- **F**: Fractional coordinates in [0,1)³ (continuous diffusion on torus)
- **L**: Lattice parameters (continuous diffusion on 6D space)
- **A**: Bond types (discrete categorical diffusion)

### Key Features

✅ **Robust CIF Handling**: Auto-scans, sanitizes, and quarantines malformed CIFs  
✅ **E(3)-Equivariant**: SE(3)-Transformer/EGNN with PBC-aware edges  
✅ **Chemistry Constraints**: Hard/soft constraints for valence, coordination, distances  
✅ **Reproducible**: Deterministic seeds, config-driven, logged artifacts  
✅ **End-to-End**: CIF → preprocess → train → sample → relax → export → evaluate  

---

## Conceptual Framework

### Representation

Each MOF structure is represented as:

```
Structure = {Z, F, L, A}
  Z ∈ {1..118}^N       Atomic numbers (N atoms)
  F ∈ [0,1)^{N×3}      Fractional coordinates (wrapped on torus)
  L ∈ ℝ^{3×3}          Lattice matrix (or 6D: a,b,c,α,β,γ)
  A ∈ {bond types}^E   Bond graph adjacency (E edges)
```

### Periodic Boundary Conditions (PBC)

MOFs are crystalline and **infinite** in 3D. We handle this via:

1. **Fractional Coordinates**: Position atoms in unit cell using F ∈ [0,1)³
2. **Minimum Image Convention**: For edge (i→j), store integer cell shift s_ij ∈ ℤ³
   - Real-space vector: **r_ij** = (F_j + s_ij − F_i) · L
3. **k-NN with PBC**: Find k=24 nearest neighbors considering periodic images

### E(3) Equivariance

Our GNN respects:
- **Translation**: Shifting all atoms → same structure
- **Rotation**: Rotating lattice + coords → same structure  
- **Inversion**: Mirror symmetry

This is achieved via:
- Edge features: **‖r_ij‖** (scalar), **r_ij/‖r_ij‖** (vector)
- Spherical harmonics for angular features
- Equivariant message passing (SE(3)-Transformer or EGNN)

### Joint Co-Diffusion

We diffuse **discrete** (Z, A) and **continuous** (F, L) variables simultaneously:

**Continuous (F, L)**: Variance-preserving (VP) or EDM schedule
```
F_t = √(ᾱ_t) F_0 + √(1-ᾱ_t) ε_F,    ε_F ~ N(0, I)
L_t = √(ᾱ_t) θ(L_0) + √(1-ᾱ_t) ε_L,  ε_L ~ N(0, I)
```

**Discrete (Z, A)**: Categorical corruption with class balancing
```
Z_t ~ (1-β_t) δ_{Z_0} + β_t Uniform(elements)
```

**Model Prediction**: ε-prediction (noise) or v-prediction (velocity)
```
Model(F_t, L_t, Z_t, A_t, t) → {ε_F, ε_L, logits_Z, logits_A}
```

---

## Data Curation

### Dataset Structure

```
./cifs/
  CR/               # Crystalline frameworks
    ASR/            # Activated solvothermal
    FSR/            # Functionalized
    Ion/            # Ionic
  NCR/              # Non-crystalline
```

All CIFs are treated as candidate training data with filterable splits.

### Auto-Sanitization Pipeline

Common CIF issues are **automatically repaired**:

| Issue | Auto-Fix |
|-------|----------|
| Non-ASCII characters | Replace with space |
| Missing loop terminators | Patch with newline |
| Duplicate atom labels | Relabel with suffix `_1`, `_2`, ... |
| Negative/invalid occupancies | Clamp to [0, 1] |
| Fractional coords outside [0,1) | Modulo wrap |
| Extremely close atoms | Attempt deduplication |
| Symmetry parsing failure | Fallback to P1 (no symmetry) |
| Pymatgen parse fail | Try ASE reader |

**Quarantine**: Persistent failures are copied to `data/quarantine/` with error logs.

---

## Installation

### 1. Clone Repository

```bash
git clone <repo-url>
cd diffusionMOF
```

### 2. Install PyTorch with CUDA

**IMPORTANT**: Install PyTorch with CUDA support first:

```bash
# For CUDA 11.8
pip install torch==2.3.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch==2.3.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install PyTorch Geometric Extensions

```bash
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.3.1+cu118.html
```

### 5. Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import pymatgen; import ase; print('Pymatgen & ASE OK')"
```

---

## Quick Start

### Step 0: Inventory and Sanitize CIFs

```bash
# Scan all CIFs and create inventory
python scripts/inventory.py --root ./cifs --out data/splits/all_files.csv

# Auto-repair common issues
python scripts/sanitize_cifs.py --in data/splits/all_files.csv --out data/splits/all_files_sanitized.csv
```

**Output**:
- `data/splits/all_files.csv`: Inventory with parse status
- `data/splits/all_files_sanitized.csv`: Updated after repairs
- `data/quarantine/`: Malformed CIFs with `.log` files

### Step 1: Preprocess CIFs → Graph Tensors

```bash
python scripts/preprocess.py --config configs/preprocess.yaml --paths configs/paths.local.yaml
```

**Output**:
- `data/cache/*.npz`: Preprocessed graph tensors
- `data/splits/train.txt`, `val.txt`, `test.txt`: Dataset splits

**What happens**:
1. Load CIF → pymatgen Structure
2. Standardize to conventional cell (optional)
3. Remove solvent molecules (desolvation)
4. Build fractional coords F, atomic numbers Z, lattice L
5. Compute k-NN graph with PBC (k=24)
6. Store edge shifts s_ij for minimum image
7. Optional: Build covalent bond graph A
8. Serialize to NPZ

### Step 2: Train Model

```bash
# Smoke test (2 epochs)
python scripts/train.py --config configs/train_atomistic.yaml --max_epochs 2 --chk outputs/checkpoints/test.ckpt

# Full training
python scripts/train.py --config configs/train_atomistic.yaml
```

**Output**:
- `outputs/checkpoints/*.ckpt`: Model weights + config + dataset stats
- `outputs/logs/train.log`: Structured logs
- `outputs/tensorboard/`: TensorBoard logs

**Loss components**:
- `L_F`: MSE on fractional coord noise (PBC-wrapped)
- `L_L`: MSE on lattice parameter noise
- `L_Z`: Cross-entropy on atomic species
- `L_A`: Cross-entropy on bond types (optional)
- `L_aux`: Soft penalties (clashes, bond lengths, metal geometry)

### Step 3: Sample New MOFs

```bash
python scripts/sample.py --config configs/sample.yaml --num 10 --outdir outputs/samples/
```

**Output**:
- `outputs/samples/sample_*.npz`: Generated structures
- `outputs/samples/sample_*.json`: Metadata (seed, params)

**Sampling process**:
1. Initialize: L_0 ~ dataset stats, F_0 ~ U[0,1)³, Z_0 ~ element prior, A_0 empty
2. Reverse diffusion (Heun/DDIM solver, 50-200 steps)
3. At each step:
   - Predict {ε_F, ε_L, logits_Z, logits_A}
   - Update variables
   - **Wrap F** to [0,1)³
   - **Recompute edges** with minimum image
   - Apply **constraint projections** (distance windows, coordination caps)
4. Early-exit if unrecoverable violations

### Step 4: Relax Structures (Optional)

```bash
python scripts/relax.py --config configs/relax.yaml --in outputs/samples/ --out outputs/relaxed/
```

**Output**:
- `outputs/relaxed/*.npz`: Relaxed structures

**Relaxation**:
- Stage 1: Fixed-cell PBC relaxation (ASE UFF/UFF4MOF or MACE/NequIP)
- Stage 2: Soft cell relaxation (optional, small bounds)

### Step 5: Export to CIF

```bash
python scripts/export.py --input outputs/relaxed/ --out outputs/cif/
```

**Output**:
- `outputs/cif/*.cif`: Standard CIF files

**Metadata** in CIF `_audit` fields:
- Model checkpoint hash
- Random seed for reproducibility
- Generation timestamp

### Step 6: Evaluate Quality

```bash
python scripts/evaluate.py --input outputs/cif/ --report outputs/report.json
```

**Output**:
- `outputs/report.json`: Metrics summary
- `outputs/report.html`: Visual report (optional)

**Metrics**:
- **Validity**: % passing valence/coordination/distance checks
- **Uniqueness**: % unique structures (via StructureMatcher)
- **Novelty**: % not in training set
- **Connectivity**: % with single periodic component
- **Cell Realism**: Volume/density within dataset percentiles
- **Metal Geometry**: Deviation from ideal coordination (z-score)

---

## Configuration Files

### `configs/paths.local.yaml`

```yaml
data_root: ./cifs
cr_asr: ./cifs/CR/ASR
cr_fsr: ./cifs/CR/FSR
cr_ion: ./cifs/CR/Ion
ncr: ./cifs/NCR
cache_dir: ./data/cache
quarantine_dir: ./data/quarantine
```

### `configs/preprocess.yaml`

```yaml
occupancy_threshold: 0.5
knn: 24
min_distance: 0.5  # Angstrom
max_distance: 12.0
conventional_cell: true
remove_solvent: true
dedupe_tolerance: 0.1
```

### `configs/train_atomistic.yaml`

```yaml
model:
  hidden_dim: 256
  num_layers: 6
  num_rbf: 32
  cutoff: 12.0
  equivariance: se3  # or 'egnn'

diffusion:
  timesteps: 1000
  schedule: cosine
  beta_start: 0.0001
  beta_end: 0.02
  
loss:
  lambda_F: 1.0
  lambda_L: 0.5
  lambda_Z: 1.0
  lambda_A: 0.5
  lambda_aux: 0.1

training:
  batch_atoms: 4096  # Batch by total atoms
  lr: 0.0001
  weight_decay: 0.01
  epochs: 500
  warmup_epochs: 10
  grad_clip: 1.0
  ema_decay: 0.999
```

### `configs/sample.yaml`

```yaml
sampler:
  steps: 100
  solver: heun  # or 'ddim'
  num_atoms_policy: histogram  # Sample N from training distribution
  
constraints:
  enforce_valence: true
  enforce_coordination: true
  distance_windows: true
  early_exit_threshold: 0.4  # Exit at 40% if unrecoverable
  
chemistry:
  element_mask: [1, 6, 7, 8, 9, 16, 17, 26, 29, 30, 64]  # H, C, N, O, F, S, Cl, Fe, Cu, Zn, Gd
  max_coordination: {26: 6, 29: 6, 30: 6, 64: 9}  # Metal coordination caps
```

### `configs/relax.yaml`

```yaml
calculator: uff  # 'uff', 'uff4mof', 'mace', 'nequip'
max_steps: 200
fmax: 0.05  # eV/Angstrom
cell_relax: false
cell_bounds: 0.05  # ±5% if cell_relax=true
```

---

## Project Structure

```
diffusionMOF/
├── README.md                    # This file
├── requirements.txt             # Pinned dependencies
├── setup.cfg                    # Package config
├── pyproject.toml               # Build system
├── LICENSE                      # MIT License
├── .gitignore                   # Git ignore patterns
│
├── cifs/                        # Local CIF dataset (provided by user)
│   ├── CR/
│   │   ├── ASR/
│   │   ├── FSR/
│   │   └── Ion/
│   └── NCR/
│
├── configs/                     # YAML configuration files
│   ├── paths.local.yaml
│   ├── preprocess.yaml
│   ├── train_atomistic.yaml
│   ├── train_reticular.yaml
│   ├── sample.yaml
│   └── relax.yaml
│
├── data/                        # Generated data
│   ├── splits/
│   │   ├── all_files.csv        # CIF inventory
│   │   ├── train.txt
│   │   ├── val.txt
│   │   └── test.txt
│   ├── cache/                   # Preprocessed NPZ/HDF5
│   └── quarantine/              # Malformed CIFs + logs
│
├── src/                         # Source code
│   ├── data/
│   │   ├── cif_inventory.py     # Scan and inventory CIFs
│   │   ├── cif_sanitizer.py     # Auto-repair CIF issues
│   │   ├── cif_loader.py        # Load CIFs with pymatgen/ASE
│   │   ├── standardize.py       # Standardize structures
│   │   ├── graph_builder.py     # Build PBC k-NN graphs
│   │   ├── bonds.py             # Covalent bond inference
│   │   ├── dataset.py           # PyTorch Dataset
│   │   ├── collate.py           # Batch collation
│   │   ├── utils_pbc.py         # PBC utilities (wrapping, minimum image)
│   │   └── topology.py          # Topology/SBU detection
│   ├── models/
│   │   ├── equiv_layers.py      # SE(3)-Transformer/EGNN layers
│   │   ├── line_graph.py        # Line graph for angles
│   │   ├── diffusion_schedules.py  # β_t schedules
│   │   ├── heads_discrete.py    # Discrete diffusion heads (Z, A)
│   │   ├── heads_continuous.py  # Continuous diffusion heads (F, L)
│   │   ├── mof_diffusion.py     # Main model
│   │   └── reticular_blocks.py  # Reticular chemistry modules
│   ├── train/
│   │   ├── trainer.py           # Training loop
│   │   ├── losses.py            # Loss functions
│   │   ├── constraints.py       # Chemistry constraints
│   │   ├── metrics.py           # Evaluation metrics
│   │   └── augment.py           # Data augmentation (symmetry ops)
│   ├── sample/
│   │   ├── sampler.py           # Reverse diffusion sampler
│   │   ├── projections.py       # Constraint projections
│   │   └── postprocess.py       # Post-sampling cleanup
│   ├── relax/
│   │   ├── relax_ase.py         # ASE-based relaxation
│   │   └── relax_mlip.py        # MLIP relaxation (MACE/NequIP)
│   ├── export/
│   │   └── export_cif.py        # Export to CIF format
│   └── tests/
│       ├── test_utils_pbc.py
│       ├── test_graph_builder.py
│       ├── test_export_cif.py
│       ├── test_constraints.py
│       └── test_cif_sanitizer.py
│
├── scripts/                     # CLI entry points
│   ├── inventory.py
│   ├── sanitize_cifs.py
│   ├── preprocess.py
│   ├── train.py
│   ├── sample.py
│   ├── relax.py
│   ├── export.py
│   └── evaluate.py
│
└── outputs/                     # Generated outputs
    ├── checkpoints/
    ├── samples/
    ├── relaxed/
    ├── cif/
    ├── logs/
    └── tensorboard/
```

---

## GPU & Deterministic Behavior

### GPU Recommendations

- **Minimum**: 1x NVIDIA GPU with 8GB VRAM (e.g., RTX 3070)
- **Recommended**: 1x GPU with 16GB+ VRAM (e.g., RTX 4090, A100)
- **Multi-GPU**: Supported via `torch.nn.DataParallel` or `DistributedDataParallel`

### Deterministic Seeds

All random seeds are set for reproducibility:

```python
import random
import numpy as np
import torch

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
```

**CUDA Nondeterminism**: Some CUDA operations are inherently non-deterministic (e.g., `atomicAdd` in scatter operations). For full reproducibility:

```python
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)
```

⚠️ This may reduce performance by ~10-20%.

---

## Advanced Usage

### Atomistic vs Reticular Mode

- **Atomistic**: All-atom representation (default)
- **Reticular**: Coarse-grained nodes (SBUs + linkers)

```bash
# Train reticular model
python scripts/train.py --config configs/train_reticular.yaml
```

### Custom Datasets

To add external datasets (CoRE MOF 2019, QMOF):

1. Place CIFs in a local directory (e.g., `./external_data/`)
2. Update `configs/paths.local.yaml`:
   ```yaml
   custom_dataset: ./external_data/
   ```
3. Run inventory and preprocess as usual

**No auto-downloading**. Always use local paths.

### Transfer Learning

Fine-tune a pretrained model:

```bash
python scripts/train.py --config configs/train_atomistic.yaml --resume outputs/checkpoints/pretrained.ckpt
```

---

## Troubleshooting

### CIF Parsing Errors

**Problem**: Many CIFs fail to parse  
**Solution**: Run `sanitize_cifs.py` first. Check `data/quarantine/*.log` for details.

### Out of Memory (OOM)

**Problem**: GPU OOM during training  
**Solution**: Reduce `batch_atoms` in config:
```yaml
training:
  batch_atoms: 2048  # Reduce from 4096
```

### Slow Preprocessing

**Problem**: Preprocessing takes too long  
**Solution**: Reduce `knn` or `max_distance`:
```yaml
knn: 16  # Reduce from 24
max_distance: 8.0  # Reduce from 12.0
```

### Invalid Generated Structures

**Problem**: Samples have clashes or broken bonds  
**Solution**: Increase constraint weights in `sample.yaml`:
```yaml
constraints:
  distance_penalty: 10.0  # Increase
  early_exit_threshold: 0.3  # Exit earlier
```

---

## Citation

If you use this code, please cite:

```bibtex
@software{mof_diffusion_2025,
  title = {MOF-Diffusion: Generative Diffusion for Metal-Organic Frameworks},
  author = {Your Name},
  year = {2025},
  url = {https://github.com/yourusername/mof-diffusion}
}
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Acknowledgments

- **PyTorch Geometric**: Graph neural network library
- **Pymatgen**: Materials analysis library
- **ASE**: Atomic Simulation Environment
- **SE(3)-Transformers**: Equivariant neural networks

---

## Contact

For questions or issues, please open a GitHub issue or contact [your.email@example.com](mailto:your.email@example.com).

---

**Happy MOF Generation! 🎉**
