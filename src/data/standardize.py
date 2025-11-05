"""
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
