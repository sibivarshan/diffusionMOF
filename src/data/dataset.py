"""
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
