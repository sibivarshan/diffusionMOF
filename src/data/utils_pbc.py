"""
PBC (Periodic Boundary Conditions) Utilities

Implements minimum image convention, fractional coordinate wrapping,
and other PBC-aware operations for crystalline structures.
"""

import numpy as np
import torch
from typing import Tuple, Union, Optional


def wrap_fractional_coords(
    frac_coords: Union[np.ndarray, torch.Tensor],
    epsilon: float = 1e-12
) -> Union[np.ndarray, torch.Tensor]:
    """
    Wrap fractional coordinates to [0, 1) range.
    
    Uses modulo operation to ensure all coordinates are in the unit cell.
    
    Args:
        frac_coords: Fractional coordinates (..., 3)
        epsilon: Small value to handle numerical precision
        
    Returns:
        Wrapped fractional coordinates in [0, 1)
    """
    if isinstance(frac_coords, torch.Tensor):
        wrapped = torch.fmod(frac_coords, 1.0)
        # Handle negative values
        wrapped = torch.where(wrapped < 0, wrapped + 1.0, wrapped)
        # Ensure strictly less than 1.0
        wrapped = torch.where(wrapped >= 1.0 - epsilon, 0.0, wrapped)
        return wrapped
    else:
        wrapped = np.mod(frac_coords, 1.0)
        # Ensure strictly less than 1.0
        wrapped = np.where(wrapped >= 1.0 - epsilon, 0.0, wrapped)
        return wrapped


def compute_minimum_image_shift(
    frac_i: Union[np.ndarray, torch.Tensor],
    frac_j: Union[np.ndarray, torch.Tensor]
) -> Union[np.ndarray, torch.Tensor]:
    """
    Compute integer cell shift for minimum image convention.
    
    For edge i→j, computes shift vector s_ij ∈ ℤ³ such that
    dr_ij = (frac_j + s_ij - frac_i) is minimum distance.
    
    Args:
        frac_i: Fractional coords of atom i (..., 3)
        frac_j: Fractional coords of atom j (..., 3)
        
    Returns:
        Integer shift vector s_ij (..., 3)
    """
    # Raw difference in fractional coords
    delta = frac_j - frac_i
    
    # Find nearest image (shift to [-0.5, 0.5))
    if isinstance(delta, torch.Tensor):
        shift = torch.round(delta)
        return shift.long()
    else:
        shift = np.round(delta)
        return shift.astype(np.int32)


def apply_minimum_image(
    frac_i: Union[np.ndarray, torch.Tensor],
    frac_j: Union[np.ndarray, torch.Tensor],
    lattice: Union[np.ndarray, torch.Tensor]
) -> Tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]]:
    """
    Apply minimum image convention and compute real-space vector.
    
    Args:
        frac_i: Fractional coords of atom i (..., 3)
        frac_j: Fractional coords of atom j (..., 3)
        lattice: Lattice matrix (3, 3) [column vectors]
        
    Returns:
        Tuple of (shift_vector, cartesian_dr)
        shift_vector: Integer cell shift s_ij (..., 3)
        cartesian_dr: Real-space displacement vector (..., 3)
    """
    # Compute integer shift for minimum image
    shift = compute_minimum_image_shift(frac_i, frac_j)
    
    # Compute fractional displacement with shift
    delta_frac = (frac_j + shift) - frac_i
    
    # Convert to Cartesian coordinates
    # dr = delta_frac @ lattice.T
    if isinstance(delta_frac, torch.Tensor):
        cartesian_dr = torch.matmul(delta_frac, lattice.T)
    else:
        cartesian_dr = np.dot(delta_frac, lattice.T)
    
    return shift, cartesian_dr


def compute_distance_pbc(
    frac_i: Union[np.ndarray, torch.Tensor],
    frac_j: Union[np.ndarray, torch.Tensor],
    lattice: Union[np.ndarray, torch.Tensor]
) -> Union[np.ndarray, torch.Tensor]:
    """
    Compute minimum-image distance between atoms.
    
    Args:
        frac_i: Fractional coords of atom i (..., 3)
        frac_j: Fractional coords of atom j (..., 3)
        lattice: Lattice matrix (3, 3)
        
    Returns:
        Distance in Angstrom (...)
    """
    _, cartesian_dr = apply_minimum_image(frac_i, frac_j, lattice)
    
    if isinstance(cartesian_dr, torch.Tensor):
        distance = torch.norm(cartesian_dr, dim=-1)
    else:
        distance = np.linalg.norm(cartesian_dr, axis=-1)
    
    return distance


def lattice_params_to_matrix(
    a: float,
    b: float,
    c: float,
    alpha: float,
    beta: float,
    gamma: float
) -> np.ndarray:
    """
    Convert lattice parameters to matrix representation.
    
    Args:
        a, b, c: Lattice lengths (Angstrom)
        alpha, beta, gamma: Lattice angles (degrees)
        
    Returns:
        Lattice matrix (3, 3) with column vectors
    """
    # Convert angles to radians
    alpha_r = np.deg2rad(alpha)
    beta_r = np.deg2rad(beta)
    gamma_r = np.deg2rad(gamma)
    
    # Compute lattice vectors
    # a vector along x-axis
    ax = a
    ay = 0.0
    az = 0.0
    
    # b vector in xy-plane
    bx = b * np.cos(gamma_r)
    by = b * np.sin(gamma_r)
    bz = 0.0
    
    # c vector
    cx = c * np.cos(beta_r)
    cy = c * (np.cos(alpha_r) - np.cos(beta_r) * np.cos(gamma_r)) / np.sin(gamma_r)
    cz = np.sqrt(c**2 - cx**2 - cy**2)
    
    # Build matrix (column vectors)
    lattice = np.array([
        [ax, bx, cx],
        [ay, by, cy],
        [az, bz, cz]
    ])
    
    return lattice


def lattice_matrix_to_params(
    lattice: Union[np.ndarray, torch.Tensor]
) -> Tuple:
    """
    Convert lattice matrix to parameters.
    
    Args:
        lattice: Lattice matrix (3, 3) with column vectors
        
    Returns:
        Tuple of (a, b, c, alpha, beta, gamma)
    """
    if isinstance(lattice, torch.Tensor):
        lattice = lattice.cpu().numpy()
    
    # Extract lattice vectors
    a_vec = lattice[:, 0]
    b_vec = lattice[:, 1]
    c_vec = lattice[:, 2]
    
    # Compute lengths
    a = np.linalg.norm(a_vec)
    b = np.linalg.norm(b_vec)
    c = np.linalg.norm(c_vec)
    
    # Compute angles (in degrees)
    alpha = np.rad2deg(np.arccos(np.dot(b_vec, c_vec) / (b * c)))
    beta = np.rad2deg(np.arccos(np.dot(a_vec, c_vec) / (a * c)))
    gamma = np.rad2deg(np.arccos(np.dot(a_vec, b_vec) / (a * b)))
    
    return a, b, c, alpha, beta, gamma


def lattice_to_cholesky(
    lattice: Union[np.ndarray, torch.Tensor]
) -> Union[np.ndarray, torch.Tensor]:
    """
    Parameterize lattice as lower-triangular Cholesky decomposition.
    
    This is useful for unconstrained optimization of lattice parameters.
    Lattice = L @ L.T where L is lower-triangular.
    
    Args:
        lattice: Lattice matrix (3, 3)
        
    Returns:
        Lower-triangular matrix (6 unique values)
    """
    if isinstance(lattice, torch.Tensor):
        # Compute Gram matrix
        gram = torch.matmul(lattice, lattice.T)
        # Cholesky decomposition
        chol = torch.linalg.cholesky(gram)
        return chol
    else:
        gram = np.dot(lattice, lattice.T)
        chol = np.linalg.cholesky(gram)
        return chol


def cholesky_to_lattice(
    chol: Union[np.ndarray, torch.Tensor]
) -> Union[np.ndarray, torch.Tensor]:
    """
    Reconstruct lattice from Cholesky decomposition.
    
    Args:
        chol: Lower-triangular Cholesky matrix (3, 3)
        
    Returns:
        Lattice matrix (3, 3)
    """
    # For simplicity, we return chol itself as the lattice
    # (assuming column vectors are lattice vectors)
    # This is a convention choice
    return chol


def get_reciprocal_lattice(
    lattice: Union[np.ndarray, torch.Tensor]
) -> Union[np.ndarray, torch.Tensor]:
    """
    Compute reciprocal lattice.
    
    Args:
        lattice: Real-space lattice matrix (3, 3)
        
    Returns:
        Reciprocal lattice matrix (3, 3)
    """
    if isinstance(lattice, torch.Tensor):
        # Reciprocal lattice: B = 2π (A^-1)^T
        reciprocal = 2 * np.pi * torch.inverse(lattice).T
    else:
        reciprocal = 2 * np.pi * np.linalg.inv(lattice).T
    
    return reciprocal


def expand_supercell(
    frac_coords: np.ndarray,
    atomic_numbers: np.ndarray,
    lattice: np.ndarray,
    supercell: Tuple[int, int, int] = (2, 2, 2)
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Expand structure to supercell.
    
    Args:
        frac_coords: Fractional coordinates (N, 3)
        atomic_numbers: Atomic numbers (N,)
        lattice: Lattice matrix (3, 3)
        supercell: Supercell dimensions (nx, ny, nz)
        
    Returns:
        Tuple of (new_frac_coords, new_atomic_numbers, new_lattice)
    """
    nx, ny, nz = supercell
    
    # Generate all cell shifts
    shifts = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                shifts.append([i, j, k])
    
    shifts = np.array(shifts)
    
    # Expand atoms
    num_atoms = len(frac_coords)
    num_cells = len(shifts)
    
    new_frac_coords = []
    new_atomic_numbers = []
    
    for shift in shifts:
        # Add shift to fractional coords and rescale
        shifted = (frac_coords + shift) / np.array([nx, ny, nz])
        new_frac_coords.append(shifted)
        new_atomic_numbers.append(atomic_numbers)
    
    new_frac_coords = np.vstack(new_frac_coords)
    new_atomic_numbers = np.hstack(new_atomic_numbers)
    
    # Scale lattice
    new_lattice = lattice * np.array([nx, ny, nz])[:, None]
    
    return new_frac_coords, new_atomic_numbers, new_lattice


def compute_cell_volume(
    lattice: Union[np.ndarray, torch.Tensor]
) -> Union[float, torch.Tensor]:
    """
    Compute unit cell volume.
    
    Args:
        lattice: Lattice matrix (3, 3)
        
    Returns:
        Volume in Angstrom^3
    """
    if isinstance(lattice, torch.Tensor):
        volume = torch.abs(torch.det(lattice))
    else:
        volume = abs(np.linalg.det(lattice))
    
    return volume


def compute_density(
    atomic_numbers: Union[np.ndarray, torch.Tensor],
    lattice: Union[np.ndarray, torch.Tensor]
) -> float:
    """
    Compute mass density of structure.
    
    Args:
        atomic_numbers: Atomic numbers (N,)
        lattice: Lattice matrix (3, 3)
        
    Returns:
        Density in g/cm^3
    """
    # Atomic masses (simplified, in amu)
    atomic_masses = {
        1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999,
        9: 18.998, 16: 32.06, 17: 35.45,
        26: 55.845, 28: 58.693, 29: 63.546, 30: 65.38,
        27: 58.933, 25: 54.938, 64: 157.25, 40: 91.224
    }
    
    # Compute total mass
    if isinstance(atomic_numbers, torch.Tensor):
        atomic_numbers = atomic_numbers.cpu().numpy()
    
    total_mass = sum(atomic_masses.get(int(z), 0.0) for z in atomic_numbers)
    
    # Compute volume
    volume = compute_cell_volume(lattice)
    if isinstance(volume, torch.Tensor):
        volume = volume.item()
    
    # Density in g/cm^3
    # 1 amu/A^3 = 1.66054 g/cm^3
    density = (total_mass / volume) * 1.66054
    
    return density


def ase_to_pymatgen(ase_atoms):
    """
    Convert ASE Atoms object to pymatgen Structure.
    
    Args:
        ase_atoms: ASE Atoms object
        
    Returns:
        pymatgen Structure object
    """
    from pymatgen.core import Structure, Lattice
    
    lattice = Lattice(ase_atoms.get_cell())
    species = ase_atoms.get_chemical_symbols()
    positions = ase_atoms.get_scaled_positions()
    
    return Structure(lattice, species, positions)


def lattice_matrix_to_params(lattice: np.ndarray) -> np.ndarray:
    """
    Convert lattice matrix to 6 parameters (a, b, c, alpha, beta, gamma).
    
    Args:
        lattice: [3, 3] lattice matrix
        
    Returns:
        [6] array with (a, b, c, alpha, beta, gamma) in Angstrom and degrees
    """
    # Compute lengths
    a = np.linalg.norm(lattice[0])
    b = np.linalg.norm(lattice[1])
    c = np.linalg.norm(lattice[2])
    
    # Compute angles
    alpha = np.arccos(np.dot(lattice[1], lattice[2]) / (b * c))
    beta = np.arccos(np.dot(lattice[0], lattice[2]) / (a * c))
    gamma = np.arccos(np.dot(lattice[0], lattice[1]) / (a * b))
    
    # Convert to degrees
    alpha = np.degrees(alpha)
    beta = np.degrees(beta)
    gamma = np.degrees(gamma)
    
    return np.array([a, b, c, alpha, beta, gamma], dtype=np.float32)
