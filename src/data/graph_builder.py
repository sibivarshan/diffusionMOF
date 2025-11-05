"""
PBC Graph Builder

Builds k-NN graphs with periodic boundary conditions using pymatgen's
efficient neighbor search with minimum image convention.
"""

import logging
import numpy as np
import torch
from typing import Dict, Tuple, Optional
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
    Build k-NN graph with PBC using pymatgen's optimized neighbor search.
    
    This is the PRODUCTION implementation using pymatgen's get_all_neighbors
    which efficiently handles periodic boundary conditions.
    
    Args:
        structure: Pymatgen Structure
        knn: Number of nearest neighbors per atom
        cutoff: Maximum edge distance (Angstrom)
        self_loops: Include self-loops (default: False)
        
    Returns:
        Dictionary with:
            - edge_index: [2, E] source and target indices
            - edge_shift: [E, 3] cell shift vectors (integer)
            - edge_dr: [E, 3] displacement vectors in Cartesian coords
            - edge_dist: [E] distances in Angstrom
    """
    frac_coords = structure.frac_coords
    lattice = structure.lattice.matrix
    num_atoms = len(structure)
    
    # Use pymatgen's efficient PBC neighbor search
    # include_image=True returns the cell shift for each neighbor
    try:
        all_neighbors = structure.get_all_neighbors(r=cutoff, include_image=True)
    except (ValueError, TypeError) as e:
        # Fallback for Windows dtype issues
        logger.warning(f"pymatgen neighbor search failed ({e}), using fallback method")
        return _build_pbc_graph_fallback(structure, knn, cutoff, self_loops)
    
    all_edges = []
    all_shifts = []
    all_dists = []
    all_drs = []
    
    for i, neighbors in enumerate(all_neighbors):
        # Sort by distance and keep top-k
        neighbors = sorted(neighbors, key=lambda x: x.nn_distance)
        
        if not self_loops:
            # Filter out self-loops (distance ≈ 0)
            neighbors = [n for n in neighbors if n.nn_distance > 0.1]
        
        # Limit to k nearest neighbors
        neighbors = neighbors[:knn]
        
        for neigh in neighbors:
            j = neigh.index  # Target atom index
            dist = neigh.nn_distance  # Distance in Angstrom
            image = neigh.image  # Cell shift [a, b, c] as tuple
            
            # Convert image tuple to numpy array
            shift = np.array(image, dtype=np.int32)
            
            # Compute displacement vector in Cartesian coordinates
            # dr = (frac_j + shift - frac_i) @ lattice
            delta_frac = frac_coords[j] + shift - frac_coords[i]
            dr = np.dot(delta_frac, lattice)
            
            all_edges.append([i, j])
            all_shifts.append(shift)
            all_dists.append(dist)
            all_drs.append(dr)
    
    # Convert to arrays
    if len(all_edges) == 0:
        # Handle edge case: no neighbors found
        logger.warning(f"No neighbors found for structure with {num_atoms} atoms!")
        return {
            'edge_index': np.zeros((2, 0), dtype=np.int64),
            'edge_shift': np.zeros((0, 3), dtype=np.int32),
            'edge_dr': np.zeros((0, 3), dtype=np.float32),
            'edge_dist': np.zeros((0,), dtype=np.float32)
        }
    
    edge_index = np.array(all_edges, dtype=np.int64).T  # [2, E]
    edge_shift = np.array(all_shifts, dtype=np.int32)   # [E, 3]
    edge_dr = np.array(all_drs, dtype=np.float32)       # [E, 3]
    edge_dist = np.array(all_dists, dtype=np.float32)   # [E]
    
    return {
        'edge_index': edge_index,
        'edge_shift': edge_shift,
        'edge_dr': edge_dr,
        'edge_dist': edge_dist
    }


def _build_pbc_graph_fallback(
    structure: Structure,
    knn: int = 24,
    cutoff: float = 12.0,
    self_loops: bool = False
) -> Dict:
    """
    Fallback PBC graph builder using manual computation.
    
    Used when pymatgen's optimized neighbor search fails (e.g., Windows dtype issues).
    """
    frac_coords = structure.frac_coords
    lattice = structure.lattice.matrix
    num_atoms = len(structure)
    
    all_edges = []
    all_shifts = []
    all_dists = []
    all_drs = []
    
    # Iterate over all atom pairs
    for i in range(num_atoms):
        distances = []
        shifts = []
        drs = []
        js = []
        
        for j in range(num_atoms):
            if i == j and not self_loops:
                continue
            
            # Check all nearby cells
            for da in [-1, 0, 1]:
                for db in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if i == j and da == 0 and db == 0 and dc == 0 and not self_loops:
                            continue
                        
                        shift = np.array([da, db, dc], dtype=np.int32)
                        
                        # Compute distance
                        delta_frac = (frac_coords[j] + shift) - frac_coords[i]
                        dr = np.dot(delta_frac, lattice)
                        dist = np.linalg.norm(dr)
                        
                        if dist <= cutoff and dist > 0.01:
                            distances.append(dist)
                            shifts.append(shift)
                            drs.append(dr)
                            js.append(j)
        
        # Keep top-k nearest
        if len(distances) > knn:
            indices = np.argsort(distances)[:knn]
            for idx in indices:
                all_edges.append([i, js[idx]])
                all_shifts.append(shifts[idx])
                all_dists.append(distances[idx])
                all_drs.append(drs[idx])
        else:
            for j, shift, dist, dr in zip(js, shifts, distances, drs):
                all_edges.append([i, j])
                all_shifts.append(shift)
                all_dists.append(dist)
                all_drs.append(dr)
    
    # Convert to arrays
    if len(all_edges) == 0:
        return {
            'edge_index': np.zeros((2, 0), dtype=np.int64),
            'edge_shift': np.zeros((0, 3), dtype=np.int32),
            'edge_dr': np.zeros((0, 3), dtype=np.float32),
            'edge_dist': np.zeros((0,), dtype=np.float32)
        }
    
    edge_index = np.array(all_edges, dtype=np.int64).T
    edge_shift = np.array(all_shifts, dtype=np.int32)
    edge_dr = np.array(all_drs, dtype=np.float32)
    edge_dist = np.array(all_dists, dtype=np.float32)
    
    return {
        'edge_index': edge_index,
        'edge_shift': edge_shift,
        'edge_dr': edge_dr,
        'edge_dist': edge_dist
    }


def build_pbc_graph_from_tensors(
    frac_coords: torch.Tensor,
    lattice: torch.Tensor,
    atomic_numbers: torch.Tensor,
    knn: int = 24,
    cutoff: float = 12.0,
    self_loops: bool = False
) -> Dict:
    """
    Build PBC graph from tensor inputs (used during sampling).
    
    This converts tensors to a pymatgen Structure and calls build_pbc_graph.
    
    Args:
        frac_coords: [N, 3] fractional coordinates
        lattice: [3, 3] lattice matrix
        atomic_numbers: [N] atomic numbers
        knn: Number of nearest neighbors
        cutoff: Cutoff distance
        self_loops: Include self-loops
        
    Returns:
        Dictionary with graph data (as numpy arrays)
    """
    from pymatgen.core import Lattice, Element
    
    # Convert to numpy
    frac_coords_np = frac_coords.detach().cpu().numpy()
    lattice_np = lattice.detach().cpu().numpy()
    atomic_numbers_np = atomic_numbers.detach().cpu().numpy()
    
    # Wrap coordinates
    frac_coords_np = wrap_fractional_coords(frac_coords_np)
    
    # Create species list
    species = [Element.from_Z(int(z)) for z in atomic_numbers_np]
    
    # Create pymatgen Structure
    lattice_obj = Lattice(lattice_np)
    structure = Structure(lattice_obj, species, frac_coords_np, coords_are_cartesian=False)
    
    # Build graph
    return build_pbc_graph(structure, knn, cutoff, self_loops)
