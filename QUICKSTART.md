# MOF-Diffusion Quick Start Guide

## 🎉 What You Have Now

A **production-grade scaffolding** for a MOF 3D generative diffusion pipeline with:

✅ **Complete & Working**:
- CIF inventory and auto-sanitization system
- PBC utilities (minimum image, wrapping, lattice conversions)
- CIF export with metadata
- Comprehensive configuration system
- Unit test framework
- All CLI scripts (with stubs for complex operations)

⚙️ **Architectural Stubs** (need full implementation):
- E(3)-equivariant GNN (EGNN/SE(3)-Transformer skeleton)
- Diffusion schedules (continuous & discrete)
- Multi-head co-diffusion model
- Training loop
- Reverse diffusion sampler

---

## 📦 Installation

### 1. Install PyTorch with CUDA

```bash
# For CUDA 11.8
pip install torch==2.3.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch==2.3.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Install PyTorch Geometric Extensions

```bash
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.3.1+cu118.html
```

---

## 🚀 Try It Now (What Works)

### Inventory Your CIFs

```bash
python scripts/inventory.py --root ./cifs --out data/splits/all_files.csv
```

**Output**: CSV with file metadata, parse status, size, hash

### Auto-Repair CIF Issues

```bash
python scripts/sanitize_cifs.py \\
  --in data/splits/all_files.csv \\
  --out data/splits/all_files_sanitized.csv \\
  --quarantine ./data/quarantine
```

**What it does**:
- Fixes newlines, encoding, duplicate labels
- Clamps occupancies
- Wraps fractional coords
- Removes close duplicates
- Quarantines unfixable files with detailed logs

### Run Tests

```bash
pytest src/tests/ -v
```

**Tests**:
- PBC minimum image convention
- Fractional coordinate wrapping
- Lattice conversions
- CIF export round-trip

---

## 📋 Next Steps (For Full Implementation)

### Priority 1: Complete Data Pipeline (1-2 weeks)

**File**: `src/data/graph_builder.py`

**Task**: Implement efficient PBC k-NN graph construction

**Hint**: Use pymatgen's `get_all_neighbors` with `include_image=True`

```python
from pymatgen.core import Structure

structure = Structure.from_file("example.cif")
neighbors = structure.get_all_neighbors(r=12.0, include_image=True)

for i, neighs in enumerate(neighbors):
    for neigh in neighs:
        j = neigh.index
        dist = neigh.nn_distance
        image = neigh.image  # Cell shift [a, b, c]
        # Add edge (i, j) with shift
```

**Run**:
```bash
python scripts/preprocess.py \\
  --config configs/preprocess.yaml \\
  --paths configs/paths.local.yaml
```

---

### Priority 2: Integrate Equivariant GNN (2-3 weeks)

**Option A**: EGNN (Simpler)

```bash
git clone https://github.com/vgsatorras/egnn
# Copy egnn_clean/models.py to src/models/egnn_impl.py
```

**Option B**: SE(3)-Transformer (More powerful)

```bash
pip install e3nn
# Use e3nn's TensorProduct and SphericalHarmonics
```

**File to edit**: `src/models/equiv_layers.py`

**Key points**:
- Pass edge vectors (not just distances) to maintain equivariance
- Use PBC-aware edge vectors: `dr = (frac_j + shift_ij - frac_i) @ lattice`
- Time embedding: sinusoidal + MLP

---

### Priority 3: Implement Training Loop (2 weeks)

**File**: `scripts/train.py`

**Algorithm**:

```python
for batch in train_loader:
    # 1. Sample timestep uniformly
    t = torch.randint(0, T, (batch_size,))
    
    # 2. Forward diffusion (add noise)
    noise_F = torch.randn_like(batch['frac_coords'])
    F_t = sqrt_alpha[t] * F_0 + sqrt_one_minus_alpha[t] * noise_F
    
    noise_L = torch.randn_like(batch['lattice'])
    L_t = sqrt_alpha[t] * L_0 + sqrt_one_minus_alpha[t] * noise_L
    
    Z_t = corrupt_discrete(batch['atomic_numbers'], t)
    
    # 3. Predict noise
    preds = model(F_t, Z_t, L_t, batch['edge_index'], t, batch['batch'])
    
    # 4. Compute loss
    loss_F = F.mse_loss(preds['epsilon_F'], noise_F)
    loss_L = F.mse_loss(preds['epsilon_L'], noise_L)
    loss_Z = F.cross_entropy(preds['logits_Z'], batch['atomic_numbers'])
    
    loss = loss_F + 0.5 * loss_L + loss_Z
    
    # 5. Optimize
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
```

**Run**:
```bash
python scripts/train.py --config configs/train_atomistic.yaml --max_epochs 2
```

---

### Priority 4: Implement Reverse Diffusion Sampler (2 weeks)

**File**: `scripts/sample.py`

**Algorithm (DDIM)**:

```python
# Initialize
F = torch.rand(N, 3)  # Uniform [0,1)³
L = sample_lattice_prior()
Z = sample_element_prior()

# Reverse diffusion
for t in reversed(range(T)):
    # Predict
    preds = model(F, Z, L, edges, t, batch)
    
    # Update (DDIM formula)
    alpha_t = sqrt_alpha[t]
    alpha_t_prev = sqrt_alpha[t-1]
    
    pred_F_0 = (F - sqrt_one_minus_alpha[t] * preds['epsilon_F']) / alpha_t
    F = alpha_t_prev * pred_F_0 + sqrt_one_minus_alpha[t-1] * preds['epsilon_F']
    F = F % 1.0  # Wrap to [0,1)
    
    # Update discrete
    Z = torch.argmax(preds['logits_Z'], dim=-1)
    
    # Recompute edges with new positions
    edges = build_pbc_edges(F, L, k=24)
```

**Run**:
```bash
python scripts/sample.py \\
  --config configs/sample.yaml \\
  --checkpoint outputs/checkpoints/model_final.ckpt \\
  --num 10 \\
  --outdir outputs/samples
```

---

### Priority 5: Export & Evaluate

**Already works!**

```bash
# Export to CIF
python scripts/export.py --input outputs/samples/ --out outputs/cif/

# Evaluate (stub - needs metrics implementation)
python scripts/evaluate.py --input outputs/cif/ --report outputs/report.json
```

---

## 🔬 Testing Your Implementation

### Unit Tests

Add tests as you implement:

```python
# src/tests/test_graph_builder.py
def test_pbc_knn():
    structure = Structure.from_file("test.cif")
    graph = build_pbc_graph(structure, knn=24, cutoff=12.0)
    
    assert graph['edge_index'].shape[0] == 2
    assert graph['edge_shift'].shape[1] == 3
    assert (graph['edge_dist'] <= 12.0).all()
```

Run: `pytest src/tests/test_graph_builder.py -v`

### Integration Test

End-to-end smoke test:

```bash
# 1. Inventory
python scripts/inventory.py --root ./cifs --out data/splits/test.csv

# 2. Sanitize
python scripts/sanitize_cifs.py --in data/splits/test.csv --out data/splits/test_clean.csv --max-files 5

# 3. Preprocess
python scripts/preprocess.py --config configs/preprocess.yaml --paths configs/paths.local.yaml

# 4. Train (smoke test)
python scripts/train.py --config configs/train_atomistic.yaml --max_epochs 1

# 5. Sample
python scripts/sample.py --config configs/sample.yaml --checkpoint outputs/checkpoints/model_final.ckpt --num 2

# 6. Export
python scripts/export.py --input outputs/samples/ --out outputs/cif/
```

---

## 📚 Key Files to Understand

### Configuration
- `configs/paths.local.yaml` - Points to your CIF directories
- `configs/preprocess.yaml` - Graph construction parameters
- `configs/train_atomistic.yaml` - Model architecture, training hyperparameters
- `configs/sample.yaml` - Sampling parameters, constraints

### Data Processing
- `src/data/utils_pbc.py` - **COMPLETE** - PBC utilities (use as reference)
- `src/data/graph_builder.py` - **STUB** - Needs k-NN implementation
- `src/data/cif_sanitizer.py` - **COMPLETE** - Auto-repair logic

### Model
- `src/models/mof_diffusion.py` - **STUB** - Main model structure
- `src/models/equiv_layers.py` - **STUB** - Needs full EGNN/SE(3)-Transformer
- `src/models/diffusion_schedules.py` - **STUB** - Needs discrete corruption

### Training
- `scripts/train.py` - **STUB** - Has structure, needs algorithm
- `src/train/losses.py` - **STUB** - Needs PBC-aware losses

### Sampling
- `scripts/sample.py` - **STUB** - Needs reverse diffusion algorithm

---

## ⚠️ Common Pitfalls

### 1. PBC Edge Recomputation

**Problem**: Edges must be recomputed at each sampling step as coords change

**Solution**: Build lightweight graph builder that takes (F, L) and returns edges

### 2. Lattice Handling in Batches

**Problem**: Each structure has different lattice matrix

**Solution**: Index lattices per structure: `lattice[batch[i]]` for atom i

### 3. Fractional Coordinate Wrapping

**Problem**: Coords can drift outside [0,1) during sampling

**Solution**: Apply `F = F % 1.0` after every update

### 4. Memory with Large Structures

**Problem**: MOFs can have 500+ atoms, huge edge lists

**Solution**: Batch by total atoms (not structures), reduce k-NN to 16-24

---

## 🎯 Success Criteria

You're done when:

1. ✅ Preprocessing creates valid NPZ files from CIFs
2. ✅ Training runs without errors for 10+ epochs
3. ✅ Training loss decreases steadily
4. ✅ Sampling produces structures without NaNs
5. ✅ Exported CIFs open in VESTA/pymatgen
6. ✅ At least 50% of samples pass basic validity checks

---

## 📞 Getting Help

1. **Inline comments**: Every module has detailed layman explanations
2. **IMPLEMENTATION_GUIDE.md**: Detailed roadmap with references
3. **Unit tests**: Show how to use each module
4. **README.md**: Conceptual framework and theory

---

## 🎓 Recommended Reading Order

1. **Start**: README.md (understand the problem)
2. **Concepts**: Sections on PBC, equivariance, co-diffusion
3. **Code**: `src/data/utils_pbc.py` (complete reference implementation)
4. **Papers**: 
   - EGNN: https://arxiv.org/abs/2102.09844
   - DDPM: https://arxiv.org/abs/2006.11239
   - Crystal Diffusion: https://arxiv.org/abs/2110.06197

---

## ✨ Good Luck!

You have a solid foundation. The hard part (PBC utilities, CIF handling, project structure) is done. Now implement the core algorithms step by step.

**Estimated timeline**: 8-10 weeks for full implementation by one person.

**Remember**: Start simple, test often, iterate. Get EGNN + basic training working before adding complexity.
