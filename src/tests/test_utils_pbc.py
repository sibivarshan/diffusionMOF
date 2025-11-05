"""
Unit Tests for PBC Utilities

Tests minimum image convention, fractional wrapping, and other PBC operations.
"""

import pytest
import numpy as np
import torch

from src.data.utils_pbc import (
    wrap_fractional_coords,
    compute_minimum_image_shift,
    compute_distance_pbc,
    lattice_params_to_matrix,
    lattice_matrix_to_params,
    compute_cell_volume
)


class TestFractionalWrapping:
    """Test fractional coordinate wrapping."""
    
    def test_wrap_positive(self):
        """Test wrapping positive coords > 1.0."""
        frac = np.array([[1.5, 0.5, 0.3]])
        wrapped = wrap_fractional_coords(frac)
        
        assert np.allclose(wrapped, [[0.5, 0.5, 0.3]])
    
    def test_wrap_negative(self):
        """Test wrapping negative coords."""
        frac = np.array([[-0.3, 0.5, 0.8]])
        wrapped = wrap_fractional_coords(frac)
        
        assert np.allclose(wrapped, [[0.7, 0.5, 0.8]])
    
    def test_wrap_multiple(self):
        """Test wrapping coords with multiple periods."""
        frac = np.array([[2.7, -1.3, 3.1]])
        wrapped = wrap_fractional_coords(frac)
        
        assert np.all(wrapped >= 0.0)
        assert np.all(wrapped < 1.0)
    
    def test_wrap_torch(self):
        """Test wrapping with PyTorch tensors."""
        frac = torch.tensor([[1.5, -0.3, 0.5]])
        wrapped = wrap_fractional_coords(frac)
        
        assert torch.allclose(wrapped, torch.tensor([[0.5, 0.7, 0.5]]))


class TestMinimumImage:
    """Test minimum image convention."""
    
    def test_same_cell(self):
        """Test atoms in same cell."""
        frac_i = np.array([0.2, 0.3, 0.4])
        frac_j = np.array([0.7, 0.5, 0.6])
        
        shift = compute_minimum_image_shift(frac_i, frac_j)
        
        assert np.allclose(shift, [0, 0, 0])
    
    def test_nearest_image(self):
        """Test nearest image across boundary."""
        frac_i = np.array([0.1, 0.5, 0.5])
        frac_j = np.array([0.9, 0.5, 0.5])
        
        shift = compute_minimum_image_shift(frac_i, frac_j)
        
        # j at 0.9 is closer to i at 0.1 via periodic boundary
        # Can be either -1 or +1 depending on implementation
        assert abs(shift[0]) == 1
        assert shift[1] == 0
        assert shift[2] == 0
    
    def test_distance_cubic(self):
        """Test distance calculation in cubic cell."""
        frac_i = np.array([0.0, 0.0, 0.0])
        frac_j = np.array([0.5, 0.5, 0.5])
        
        # Cubic lattice with a=10 Angstrom
        lattice = np.eye(3) * 10.0
        
        dist = compute_distance_pbc(frac_i, frac_j, lattice)
        
        # Distance should be sqrt(3) * 5 ≈ 8.66
        expected = np.sqrt(3) * 5.0
        assert np.isclose(dist, expected, atol=0.01)


class TestLatticeConversion:
    """Test lattice matrix <-> parameters conversion."""
    
    def test_cubic(self):
        """Test cubic lattice."""
        a, b, c = 10.0, 10.0, 10.0
        alpha, beta, gamma = 90.0, 90.0, 90.0
        
        matrix = lattice_params_to_matrix(a, b, c, alpha, beta, gamma)
        
        # Should be diagonal
        assert np.allclose(matrix, np.diag([a, b, c]))
        
        # Convert back
        params = lattice_matrix_to_params(matrix)
        assert np.isclose(params[0], a)
        assert np.isclose(params[1], b)
        assert np.isclose(params[2], c)
    
    def test_hexagonal(self):
        """Test hexagonal lattice."""
        a, b, c = 5.0, 5.0, 10.0
        alpha, beta, gamma = 90.0, 90.0, 120.0
        
        matrix = lattice_params_to_matrix(a, b, c, alpha, beta, gamma)
        
        # Check volume
        volume = compute_cell_volume(matrix)
        expected_volume = a * b * c * np.sin(np.deg2rad(gamma))
        
        assert np.isclose(volume, expected_volume, rtol=0.01)


class TestCellVolume:
    """Test cell volume calculations."""
    
    def test_cubic_volume(self):
        """Test cubic cell volume."""
        lattice = np.eye(3) * 10.0
        volume = compute_cell_volume(lattice)
        
        assert np.isclose(volume, 1000.0)
    
    def test_orthorhombic_volume(self):
        """Test orthorhombic cell volume."""
        lattice = np.diag([5.0, 8.0, 12.0])
        volume = compute_cell_volume(lattice)
        
        assert np.isclose(volume, 5.0 * 8.0 * 12.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
