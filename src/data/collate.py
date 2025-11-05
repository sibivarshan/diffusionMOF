"""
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
