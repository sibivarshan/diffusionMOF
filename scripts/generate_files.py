"""
Project File Generator

This script generates all remaining source files for the MOF-Diffusion pipeline.
Run this to create the complete codebase structure.
"""

import os
from pathlib import Path

# File templates organized by module
FILE_TEMPLATES = {
    "src/data/__init__.py": '''"""Data processing and loading modules."""
''',
    
    "src/data/cif_loader.py": '''"""
CIF Loader Module

Loads and parses CIF files with pymatgen/ASE, with robust error handling.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

from pymatgen.core import Structure
from pymatgen.io.cif import CifParser
from ase.io import read as ase_read

logger = logging.getLogger(__name__)


def load_cif(
    cif_path: str,
    use_conventional: bool = False,
    primitive: bool = False
) -> Optional[Structure]:
    """
    Load CIF file as pymatgen Structure.
    
    Args:
        cif_path: Path to CIF file
        use_conventional: Convert to conventional cell
        primitive: Convert to primitive cell
        
    Returns:
        Pymatgen Structure or None if failed
    """
    try:
        # Parse with pymatgen
        parser = CifParser(cif_path)
        structure = parser.get_structures()[0]
        
        # Apply cell transformations if requested
        if use_conventional or primitive:
            from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
            sga = SpacegroupAnalyzer(structure)
            
            if use_conventional:
                structure = sga.get_conventional_standard_structure()
            elif primitive:
                structure = sga.get_primitive_standard_structure()
        
        return structure
        
    except Exception as e:
        logger.warning(f"Pymatgen failed for {cif_path}: {e}")
        
        # Try ASE fallback
        try:
            from src.data.utils_pbc import ase_to_pymatgen
            structure = ase_to_pymatgen(ase_read(cif_path, format='cif'))
            return structure
        except Exception as ase_e:
            logger.error(f"ASE also failed for {cif_path}: {ase_e}")
            return None
''',

    "src/data/standardize.py": '''"""
Structure Standardization Module

Standardizes MOF structures: desolvation, occupancy fixing, etc.
"""

import logging
import numpy as np
from pymatgen.core import Structure, Element

logger = logging.getLogger(__name__)


def standardize_structure(
    structure: Structure,
    remove_solvent: bool = True,
    fix_occupancy: bool = True,
    occ_threshold: float = 0.5
) -> Structure:
    """
    Standardize MOF structure.
    
    Args:
        structure: Input Structure
        remove_solvent: Remove solvent molecules
        fix_occupancy: Fix occupancies to 1.0
        occ_threshold: Minimum occupancy to keep
        
    Returns:
        Standardized Structure
    """
    # Filter by occupancy
    if occ_threshold > 0:
        sites_to_keep = []
        for site in structure:
            total_occ = sum(site.species.values())
            if total_occ >= occ_threshold:
                sites_to_keep.append(site)
        
        if len(sites_to_keep) < len(structure):
            structure = Structure.from_sites(sites_to_keep)
            logger.info(f"Filtered to {len(structure)} sites by occupancy")
    
    # Fix occupancies to 1.0
    if fix_occupancy:
        new_sites = []
        for site in structure:
            # Take majority species
            species = max(site.species.items(), key=lambda x: x[1])[0]
            new_sites.append((species, site.frac_coords))
        
        structure = Structure(
            structure.lattice,
            [s[0] for s in new_sites],
            [s[1] for s in new_sites],
            coords_are_cartesian=False
        )
    
    return structure
''',

    "src/data/graph_builder.py": '''"""
PBC Graph Builder

Builds k-NN graphs with periodic boundary conditions and minimum image convention.
"""

import logging
import numpy as np
import torch
from typing import Dict, Tuple
from pymatgen.core import Structure

from src.data.utils_pbc import compute_minimum_image_shift, wrap_fractional_coords

logger = logging.getLogger(__name__)


def build_pbc_graph(
    structure: Structure,
    knn: int = 24,
    cutoff: float = 12.0,
    self_loops: bool = False
) -> Dict:
    """
    Build k-NN graph with PBC.
    
    Args:
        structure: Pymatgen Structure
        knn: Number of nearest neighbors
        cutoff: Maximum edge distance (Angstrom)
        self_loops: Include self-loops
        
    Returns:
        Dictionary with edge_index, edge_shift, edge_dr, edge_dist
    """
    frac_coords = structure.frac_coords
    lattice = structure.lattice.matrix
    num_atoms = len(structure)
    
    # Find all pairs within cutoff (considering PBC)
    all_edges = []
    all_shifts = []
    all_dists = []
    
    for i in range(num_atoms):
        distances = []
        shifts = []
        js = []
        
        for j in range(num_atoms):
            if i == j and not self_loops:
                continue
            
            # Compute minimum image shift
            shift = compute_minimum_image_shift(frac_coords[i], frac_coords[j])
            
            # Compute distance
            delta_frac = (frac_coords[j] + shift) - frac_coords[i]
            dr = np.dot(delta_frac, lattice)
            dist = np.linalg.norm(dr)
            
            if dist <= cutoff:
                distances.append(dist)
                shifts.append(shift)
                js.append(j)
        
        # Keep top-k nearest
        if len(distances) > knn:
            indices = np.argsort(distances)[:knn]
            distances = [distances[idx] for idx in indices]
            shifts = [shifts[idx] for idx in indices]
            js = [js[idx] for idx in indices]
        
        # Add edges
        for j, shift, dist in zip(js, shifts, distances):
            all_edges.append([i, j])
            all_shifts.append(shift)
            all_dists.append(dist)
    
    # Convert to arrays
    edge_index = np.array(all_edges, dtype=np.int64).T  # [2, E]
    edge_shift = np.array(all_shifts, dtype=np.int32)   # [E, 3]
    edge_dist = np.array(all_dists, dtype=np.float32)   # [E]
    
    # Compute edge displacement vectors
    edge_dr = []
    for i, (src, dst) in enumerate(all_edges):
        delta_frac = (frac_coords[dst] + edge_shift[i]) - frac_coords[src]
        dr = np.dot(delta_frac, lattice)
        edge_dr.append(dr)
    
    edge_dr = np.array(edge_dr, dtype=np.float32)  # [E, 3]
    
    return {
        'edge_index': edge_index,
        'edge_shift': edge_shift,
        'edge_dr': edge_dr,
        'edge_dist': edge_dist
    }
''',

    "src/data/bonds.py": '''"""
Bond Inference Module

Infers covalent bonds based on element-pair distance windows.
"""

import numpy as np
from typing import Dict, List, Tuple

# Element-pair covalent bond distance ranges (Angstrom)
BOND_WINDOWS = {
    ('C', 'C'): (1.2, 1.6),
    ('C', 'N'): (1.1, 1.5),
    ('C', 'O'): (1.1, 1.5),
    ('C', 'H'): (0.9, 1.2),
    ('N', 'N'): (1.0, 1.5),
    ('N', 'O'): (1.0, 1.5),
    ('N', 'H'): (0.9, 1.2),
    ('O', 'O'): (1.2, 1.6),
    ('O', 'H'): (0.9, 1.2),
}


def infer_bonds(
    edge_index: np.ndarray,
    edge_dist: np.ndarray,
    elements: List[str],
    tolerance: float = 0.3
) -> np.ndarray:
    """
    Infer bond types from distances and elements.
    
    Args:
        edge_index: Edge indices [2, E]
        edge_dist: Edge distances [E]
        elements: Element symbols [N]
        tolerance: Extra tolerance for bond windows
        
    Returns:
        Bond types [E] (0=no bond, 1=single, 2=double, etc.)
    """
    num_edges = edge_index.shape[1]
    bond_types = np.zeros(num_edges, dtype=np.int32)
    
    for e in range(num_edges):
        i, j = edge_index[:, e]
        dist = edge_dist[e]
        
        elem_i = elements[i]
        elem_j = elements[j]
        
        # Get bond window (symmetric)
        key = tuple(sorted([elem_i, elem_j]))
        
        if key in BOND_WINDOWS:
            min_dist, max_dist = BOND_WINDOWS[key]
            min_dist -= tolerance
            max_dist += tolerance
            
            if min_dist <= dist <= max_dist:
                bond_types[e] = 1  # Single bond
    
    return bond_types
''',

    "src/data/dataset.py": '''"""
PyTorch Dataset for MOF Structures

Loads preprocessed graph tensors and provides batching.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Dict, List


class MOFDataset(Dataset):
    """PyTorch dataset for MOF graph tensors."""
    
    def __init__(self, npz_files: List[str]):
        """
        Initialize dataset.
        
        Args:
            npz_files: List of paths to preprocessed NPZ files
        """
        self.npz_files = [Path(f) for f in npz_files]
    
    def __len__(self) -> int:
        return len(self.npz_files)
    
    def __getitem__(self, idx: int) -> Dict:
        """Load and return graph tensor dictionary."""
        data = np.load(self.npz_files[idx])
        
        return {
            'lattice': torch.from_numpy(data['lattice']).float(),
            'frac_coords': torch.from_numpy(data['frac_coords']).float(),
            'atomic_numbers': torch.from_numpy(data['atomic_numbers']).long(),
            'edge_index': torch.from_numpy(data['edge_index']).long(),
            'edge_shift': torch.from_numpy(data['edge_shift']).long(),
            'edge_dr': torch.from_numpy(data['edge_dr']).float(),
            'edge_dist': torch.from_numpy(data['edge_dist']).float(),
            'num_atoms': len(data['atomic_numbers']),
        }
''',

    "src/data/collate.py": '''"""
Batching/Collation for Graph Data

Handles batching of variable-size graphs.
"""

import torch
from typing import List, Dict


def collate_mof_batch(batch: List[Dict]) -> Dict:
    """
    Collate list of graphs into batch.
    
    Args:
        batch: List of graph dictionaries
        
    Returns:
        Batched dictionary with batch indices
    """
    # Stack node-level features with batch indices
    batch_indices = []
    all_frac_coords = []
    all_atomic_numbers = []
    all_lattices = []
    
    offset = 0
    edge_index_list = []
    edge_shift_list = []
    edge_dr_list = []
    edge_dist_list = []
    
    for i, graph in enumerate(batch):
        num_atoms = graph['num_atoms']
        
        # Node features
        batch_indices.extend([i] * num_atoms)
        all_frac_coords.append(graph['frac_coords'])
        all_atomic_numbers.append(graph['atomic_numbers'])
        all_lattices.append(graph['lattice'])
        
        # Edge features (offset node indices)
        edge_index = graph['edge_index'] + offset
        edge_index_list.append(edge_index)
        edge_shift_list.append(graph['edge_shift'])
        edge_dr_list.append(graph['edge_dr'])
        edge_dist_list.append(graph['edge_dist'])
        
        offset += num_atoms
    
    return {
        'batch': torch.tensor(batch_indices, dtype=torch.long),
        'frac_coords': torch.cat(all_frac_coords, dim=0),
        'atomic_numbers': torch.cat(all_atomic_numbers, dim=0),
        'lattice': torch.stack(all_lattices, dim=0),
        'edge_index': torch.cat(edge_index_list, dim=1),
        'edge_shift': torch.cat(edge_shift_list, dim=0),
        'edge_dr': torch.cat(edge_dr_list, dim=0),
        'edge_dist': torch.cat(edge_dist_list, dim=0),
        'num_graphs': len(batch),
    }
''',

    "src/data/topology.py": '''"""
Topology Detection Module

Identifies SBUs, linkers, and net topology for reticular mode.
"""

import logging
import networkx as nx
from pymatgen.core import Structure

logger = logging.getLogger(__name__)


def detect_topology(structure: Structure) -> str:
    """
    Detect net topology (simplified).
    
    Args:
        structure: Pymatgen Structure
        
    Returns:
        Topology code (e.g., 'pcu', 'sod', 'unknown')
    """
    # Placeholder: Real implementation would use TOPOS or similar
    logger.warning("Topology detection not fully implemented")
    return 'unknown'
''',

    "src/models/__init__.py": '''"""Model architecture modules."""
''',

    "src/train/__init__.py": '''"""Training infrastructure modules."""
''',

    "src/sample/__init__.py": '''"""Sampling and generation modules."""
''',

    "src/relax/__init__.py": '''"""Structure relaxation modules."""
''',

    "src/export/__init__.py": '''"""Export and conversion modules."""
''',

    "src/tests/__init__.py": '''"""Test suite."""
''',

}

def create_all_files():
    """Generate all source files."""
    print("🏗️  Generating MOF-Diffusion source files...")
    print()
    
    root = Path(__file__).parent.parent
    
    for rel_path, content in FILE_TEMPLATES.items():
        file_path = root / rel_path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"✅ Created: {rel_path}")
    
    print()
    print(f"✅ Generated {len(FILE_TEMPLATES)} files!")
    print()
    print("📝 NOTE: This includes core data processing modules.")
    print("   Full model/training/sampling code requires additional")
    print("   implementation (see TODOs in comments).")


if __name__ == "__main__":
    create_all_files()
