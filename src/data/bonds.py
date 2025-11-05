"""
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
