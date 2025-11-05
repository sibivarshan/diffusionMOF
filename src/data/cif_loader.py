"""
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
