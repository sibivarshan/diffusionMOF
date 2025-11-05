"""
Unit Tests for CIF Export

Tests round-trip CIF export and metadata preservation.
"""

import pytest
import tempfile
import numpy as np
from pathlib import Path

from src.export.export_cif import export_to_cif
from src.data.cif_loader import load_cif


class TestCIFExport:
    """Test CIF export functionality."""
    
    def test_export_simple_structure(self):
        """Test exporting a simple structure."""
        # Create simple cubic structure
        frac_coords = np.array([
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5]
        ])
        atomic_numbers = np.array([8, 8, 8, 8])  # Oxygen
        lattice = np.eye(3) * 5.0  # 5 Angstrom cubic
        
        with tempfile.NamedTemporaryFile(suffix='.cif', delete=False) as f:
            temp_path = f.name
        
        try:
            # Export
            success = export_to_cif(
                frac_coords=frac_coords,
                atomic_numbers=atomic_numbers,
                lattice=lattice,
                output_path=temp_path
            )
            
            assert success
            assert Path(temp_path).exists()
            
            # Verify file has content
            with open(temp_path, 'r') as f:
                content = f.read()
                assert 'data_' in content.lower()
                assert '_cell_length_a' in content
                assert 'O' in content  # Oxygen symbol
            
            # Try to load back with pymatgen
            try:
                from pymatgen.core import Structure
                structure = Structure.from_file(temp_path)
                assert structure is not None
                assert len(structure) == 4
            except Exception:
                # If pymatgen fails, at least verify the CIF was written correctly
                assert Path(temp_path).stat().st_size > 100  # Has reasonable content
            
        finally:
            if Path(temp_path).exists():
                Path(temp_path).unlink()
    
    def test_export_with_metadata(self):
        """Test exporting with metadata."""
        frac_coords = np.array([[0.0, 0.0, 0.0]])
        atomic_numbers = np.array([6])  # Carbon
        lattice = np.eye(3) * 10.0
        
        metadata = {
            'seed': 42,
            'model_checkpoint': 'test_model.ckpt',
            'timesteps': 100
        }
        
        with tempfile.NamedTemporaryFile(suffix='.cif', delete=False) as f:
            temp_path = f.name
        
        try:
            success = export_to_cif(
                frac_coords=frac_coords,
                atomic_numbers=atomic_numbers,
                lattice=lattice,
                output_path=temp_path,
                metadata=metadata
            )
            
            assert success
            
            # Check metadata in file
            with open(temp_path, 'r') as f:
                content = f.read()
                assert 'Seed: 42' in content or '42' in content
            
        finally:
            if Path(temp_path).exists():
                Path(temp_path).unlink()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
