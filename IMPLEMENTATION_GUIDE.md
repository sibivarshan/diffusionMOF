# MOF-Diffusion Implementation Guide

## 🎯 Current Status

This repository contains a **production-ready scaffolding** for a MOF 3D generative diffusion pipeline. The following components are **fully implemented**:

### ✅ Complete Implementations

1. **Project Structure** - All directories and configuration files
2. **CIF Inventory System** (`src/data/cif_inventory.py`) - Scans, validates, and catalogs CIF files
3. **CIF Sanitizer** (`src/data/cif_sanitizer.py`) - Auto-repairs common CIF issues
4. **PBC Utilities** (`src/data/utils_pbc.py`) - Minimum image, fractional wrapping, lattice conversions
5. **CIF Export** (`src/export/export_cif.py`) - Converts structures to CIF with metadata
6. **Unit Tests** - Test framework for PBC utilities, sanitization, and export
7. **CLI Scripts** - All 8 command-line interfaces (inventory, sanitize, preprocess, train, sample, relax, export, evaluate)
8. **Configuration System** - YAML configs for all pipeline stages
9. **Documentation** - Comprehensive README with conceptual framework

### ⚙️ Stub Implementations (Need Completion)

The following modules have **architectural skeletons** but require full implementation:

1. **Model Architecture**
   - `src/models/equiv_layers.py` - E(3)-equivariant layers (SE(3)-Transformer/EGNN)
   - `src/models/diffusion_schedules.py` - Noise schedules (continuous & discrete)
   - `src/models/mof_diffusion.py` - Main co-diffusion model
   - `src/models/heads_*.py` - Prediction heads

2. **Data Pipeline**
   - `src/data/graph_builder.py` - PBC k-NN graph construction
   - `src/data/dataset.py` - PyTorch Dataset
   - `src/data/collate.py` - Batching logic

3. **Training**
   - `src/train/losses.py` - Multi-head loss functions
   - `src/train/constraints.py` - Chemistry constraints
   - `scripts/train.py` - Training loop

4. **Sampling**
   - `src/sample/sampler.py` - Reverse diffusion sampler
   - `scripts/sample.py` - Sampling pipeline

5. **Relaxation & Evaluation**
   - `src/relax/*.py` - Structure relaxation
   - `scripts/evaluate.py` - Metrics calculation

---

## 🚀 Quick Start (What Works Now)

### Step 1: Inventory Your CIFs

```bash
python scripts/inventory.py --root ./cifs --out data/splits/all_files.csv
```

✅ **Works out of the box** - Scans directories, tests parsing, generates statistics

### Step 2: Sanitize Problematic CIFs

```bash
python scripts/sanitize_cifs.py --in data/splits/all_files.csv --out data/splits/all_files_sanitized.csv
```

✅ **Works out of the box** - Auto-repairs common issues, quarantines unfixable files

### Step 3: Run Unit Tests

```bash
pytest src/tests/ -v
```

✅ **Works out of the box** - Tests PBC utilities, sanitization, export

---

## 🔨 Implementation Roadmap

### Priority 1: Core Data Pipeline (Weeks 1-2)

#### 1.1 Complete Graph Builder (`src/data/graph_builder.py`)

**Current**: Basic structure exists  
**Needed**: 
- Efficient PBC neighbor search (use pymatgen's `get_all_neighbors`)
- Edge feature computation (distance, direction, RBF)
- Line graph construction for angles
- Batching-aware indexing

**Reference**:
```python
from pymatgen.core import Structure

structure = Structure.from_file("example.cif")
neighbors = structure.get_all_neighbors(r=12.0, include_index=True)
```

#### 1.2 Complete Dataset & Collation

**Needed**:
- Dynamic batching by total atoms (not structures)
- Efficient NPZ loading with caching
- Data augmentation (symmetry operations)

**Key Challenge**: Batch heterogeneous graphs efficiently

---

### Priority 2: Model Architecture (Weeks 3-4)

#### 2.1 Integrate SE(3)-Transformer or EGNN

**Option A**: Use SE(3)-Transformer ([Fuchs et al., NeurIPS 2020](https://github.com/FabianFuchsML/se3-transformer-public))

```bash
pip install e3nn
```

**Option B**: Use EGNN ([Satorras et al., ICML 2021](https://github.com/vgsatorras/egnn))

Simpler, still equivariant, easier to integrate.

**Current Status**: EGNN skeleton in `equiv_layers.py`

**Needed**:
- Proper time embedding (sinusoidal + MLP)
- PBC-aware coordinate updates
- Edge gating and attention
- Residual connections and normalization

#### 2.2 Implement Diffusion Schedules

**Current**: VP schedule basics exist  
**Needed**:
- Categorical corruption for discrete variables
- Class-balanced sampling
- v-prediction option
- EDM schedule ([Karras et al., 2022](https://arxiv.org/abs/2206.00364))

#### 2.3 Complete Multi-Head Predictions

**Needed**:
- Separate heads for {ε_F, ε_L, logits_Z, logits_A}
- Time-conditional predictions
- Proper output dimensions

---

### Priority 3: Training Infrastructure (Weeks 5-6)

#### 3.1 Implement Loss Functions (`src/train/losses.py`)

**Components**:
1. **L_F**: PBC-wrapped MSE for fractional coords
2. **L_L**: MSE for lattice parameters
3. **L_Z**: Cross-entropy for atomic species
4. **L_A**: Cross-entropy for bond types
5. **L_aux**: Soft penalties (clashes, bond lengths, metal geometry)

**Key Challenge**: PBC-aware distance calculations in loss

```python
# Wrap difference to [-0.5, 0.5]
delta_frac = (pred - target) % 1.0
delta_frac = torch.where(delta_frac > 0.5, delta_frac - 1.0, delta_frac)
loss_F = (delta_frac ** 2).mean()
```

#### 3.2 Implement Training Loop

**Needed**:
- Timestep sampling (uniform or importance sampling)
- Forward diffusion (add noise)
- Model prediction
- Loss computation and backprop
- Gradient clipping
- EMA weights
- Checkpointing
- TensorBoard logging

**Template**:
```python
for batch in dataloader:
    # Sample timestep
    t = torch.randint(0, T, (batch_size,))
    
    # Forward diffusion
    F_t = q_sample(F_0, t, noise_F)
    Z_t = corrupt_discrete(Z_0, t)
    
    # Predict
    preds = model(F_t, Z_t, L_t, edge_index, t, batch)
    
    # Loss
    loss = compute_loss(preds, targets)
    
    # Optimize
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    ema.update()
```

---

### Priority 4: Sampling Pipeline (Weeks 7-8)

#### 4.1 Implement Reverse Diffusion

**Solvers to implement**:
1. **DDPM** - Original stochastic sampling
2. **DDIM** - Deterministic, faster ([Song et al., 2020](https://arxiv.org/abs/2010.02502))
3. **Heun** - Second-order ODE solver

**Pseudocode**:
```python
# Initialize
L_0 = sample_lattice_prior(dataset_stats)
F_0 = torch.rand(N, 3)  # Uniform on [0,1)³
Z_0 = sample_element_prior()

# Reverse diffusion
for t in reversed(range(T)):
    # Predict
    preds = model(F_t, Z_t, L_t, edges, t, batch)
    
    # Update continuous (DDIM)
    F_t = update_continuous(F_t, preds['epsilon_F'], t)
    F_t = F_t % 1.0  # Wrap to [0,1)
    
    # Update discrete (argmax or sample)
    Z_t = update_discrete(Z_t, preds['logits_Z'], t)
    
    # Recompute edges with new F_t
    edges = build_pbc_edges(F_t, L_t)
    
    # Apply constraints
    F_t, Z_t = project_constraints(F_t, Z_t, edges)
```

#### 4.2 Implement Constraint Projection

**Constraints**:
1. **Distance windows**: Enforce element-pair bond lengths
2. **Coordination caps**: Limit metal coordination numbers
3. **Valence checks**: Ensure valid oxidation states
4. **Clash detection**: No atoms closer than van der Waals radii
5. **Connectivity**: Single periodic component

**Projection Methods**:
- **Soft**: Add penalty to loss during sampling
- **Hard**: Project to constraint manifold
- **Gradient**: Optimize with constraint gradients

---

### Priority 5: Relaxation & Evaluation (Weeks 9-10)

#### 5.1 Implement ASE Relaxation

```python
from ase.optimize import BFGS
from ase.calculators.uff import UFF

atoms = structure_to_ase(structure)
atoms.calc = UFF()

opt = BFGS(atoms, trajectory='relax.traj')
opt.run(fmax=0.05)
```

#### 5.2 Implement Metrics

**Metrics to compute**:
1. **Validity**: % passing all constraints
2. **Uniqueness**: % unique by StructureMatcher
3. **Novelty**: % not in training set
4. **Connectivity**: % with single component
5. **Realism**: Volume/density within dataset range
6. **Metal geometry**: RMSD to ideal coordination

---

## 📊 Acceptance Criteria Checklist

### Data Pipeline
- [x] Inventory scans all CIFs
- [x] Sanitizer auto-repairs common issues
- [x] Quarantine logs malformed CIFs
- [ ] Preprocessing creates NPZ shards
- [ ] Train/val/test splits generated

### Model
- [ ] Training logs all loss components
- [ ] Checkpoints save full state
- [ ] EMA weights maintained
- [ ] Gradient clipping works

### Sampling
- [ ] Reverse diffusion completes
- [ ] Constraints applied at each step
- [ ] Early exit on violations
- [ ] Metadata logged for reproduction

### Export & Evaluation
- [x] Exported CIFs open in pymatgen/ASE
- [ ] Validity checks pass for most samples
- [ ] Uniqueness/novelty computed

### Testing
- [x] PBC utility tests pass
- [ ] Graph builder tests pass
- [ ] Integration test: inventory → preprocess → train → sample → export

---

## 🎓 Learning Resources

### Equivariant Neural Networks
- **SE(3)-Transformers**: [Fuchs et al., NeurIPS 2020](https://arxiv.org/abs/2006.10503)
- **EGNN**: [Satorras et al., ICML 2021](https://arxiv.org/abs/2102.09844)
- **e3nn Library**: [Documentation](https://docs.e3nn.org/)

### Diffusion Models
- **DDPM**: [Ho et al., NeurIPS 2020](https://arxiv.org/abs/2006.11239)
- **DDIM**: [Song et al., ICLR 2021](https://arxiv.org/abs/2010.02502)
- **EDM**: [Karras et al., NeurIPS 2022](https://arxiv.org/abs/2206.00364)
- **Discrete Diffusion**: [Austin et al., NeurIPS 2021](https://arxiv.org/abs/2107.03006)

### MOF-Specific
- **Crystal Diffusion**: [Xie et al., ICLR 2022](https://arxiv.org/abs/2110.06197)
- **DiffCSP**: [Jiao et al., NeurIPS 2023](https://arxiv.org/abs/2309.04475)

---

## 🐛 Known Issues & TODOs

### Critical
1. **Graph builder edge recomputation** - Must handle dynamic edges during sampling
2. **PBC-aware batching** - Lattice varies per structure in batch
3. **Memory efficient neighbor search** - Large cutoff + many atoms

### Important
4. **Categorical diffusion balancing** - Avoid mode collapse to common elements
5. **Lattice parameterization** - Choose between 6D params vs Cholesky
6. **Time embedding** - Match DDPM sinusoidal + projection

### Nice-to-Have
7. **Multi-GPU training** - DistributedDataParallel
8. **Reticular mode** - Coarse-grained SBU + linker representation
9. **Conditional generation** - Target pore size, density, topology

---

## 📞 Support

For questions about implementation:
1. Check inline comments (every module has layman explanations)
2. Review unit tests for usage examples
3. Consult references in this guide

---

**Last Updated**: October 31, 2025  
**Status**: Phase 1 Complete (Data Infrastructure), Phase 2 Stubbed (Model & Training)
