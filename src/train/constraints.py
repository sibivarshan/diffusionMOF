"""
Chemistry Constraints

Hard and soft constraints for valid chemistry.
"""

import torch


class ChemistryConstraints:
    """Enforce chemistry constraints during sampling."""
    
    def __init__(self, element_mask=None, max_coordination=None):
        self.element_mask = element_mask
        self.max_coordination = max_coordination or {}
    
    def project_atomic_numbers(self, Z):
        """Project atomic numbers to allowed elements."""
        if self.element_mask:
            Z = torch.clamp(Z, min=min(self.element_mask), max=max(self.element_mask))
        return Z
    
    def check_distances(self, frac_coords, lattice, min_distance=0.5):
        """Check for atomic clashes."""
        # TODO: Implement PBC-aware distance checks
        pass
    
    def check_coordination(self, Z, edge_index):
        """Check metal coordination numbers."""
        # TODO: Implement coordination checks
        pass
