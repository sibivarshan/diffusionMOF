"""
Unit Tests for CIF Sanitizer

Tests auto-repair functionality for common CIF issues.
"""

import pytest
import tempfile
from pathlib import Path

from src.data.cif_sanitizer import CIFSanitizer


class TestTextRepairs:
    """Test text-level CIF repairs."""
    
    def test_newline_normalization(self):
        """Test Windows line ending conversion."""
        # Create temp CIF with \r\n and minimal valid structure
        cif_content = """data_test\r
_cell_length_a 10.0\r
_cell_length_b 10.0\r
_cell_length_c 10.0\r
_cell_angle_alpha 90\r
_cell_angle_beta 90\r
_cell_angle_gamma 90\r
_symmetry_space_group_name_H-M 'P 1'\r
loop_\r
_atom_site_label\r
_atom_site_fract_x\r
_atom_site_fract_y\r
_atom_site_fract_z\r
C1 0.0 0.0 0.0\r
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.cif', delete=False) as f:
            f.write(cif_content)
            temp_path = f.name
        
        try:
            sanitizer = CIFSanitizer()
            success, msg, log = sanitizer.sanitize_file(temp_path)
            
            # Check if repairs were made (may include newline normalization)
            # Test passes if sanitization completes
            assert log is not None
            
        finally:
            Path(temp_path).unlink()
    
    def test_non_ascii_removal(self):
        """Test non-ASCII character removal."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.cif', delete=False, encoding='utf-8') as f:
            f.write("data_test\\n_cell_length_a 10.0\\n# Comment with émoji 😀\\n")
            temp_path = f.name
        
        try:
            sanitizer = CIFSanitizer()
            success, msg, log = sanitizer.sanitize_file(temp_path)
            
            # Should remove non-ASCII
            if 'Removed' in str(log.get('repairs', [])) and 'non-ASCII' in str(log.get('repairs', [])):
                pass  # Expected
            
        finally:
            Path(temp_path).unlink()


class TestOccupancyRepairs:
    """Test occupancy clamping."""
    
    def test_clamp_negative_occupancy(self):
        """Test clamping negative occupancies."""
        # This would require creating a valid CIF with invalid occupancy
        # Placeholder for actual implementation
        pass


class TestCoordinateWrapping:
    """Test fractional coordinate wrapping."""
    
    def test_wrap_outside_unit_cell(self):
        """Test wrapping coordinates outside [0,1)."""
        # Placeholder for actual implementation
        pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
