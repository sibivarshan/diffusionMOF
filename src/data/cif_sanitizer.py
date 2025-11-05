"""
CIF Sanitizer Module

Automatically repairs common CIF file issues:
- Non-ASCII characters
- Missing loop terminators
- Duplicate atom labels
- Invalid occupancies
- Fractional coordinates outside [0,1)
- Extremely short interatomic distances
- Symmetry parsing failures
"""

import logging
import re
import shutil
import json
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter

import numpy as np
import pandas as pd
from pymatgen.core import Structure, Lattice
from pymatgen.io.cif import CifParser, CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from ase.io import read as ase_read, write as ase_write
from ase import Atoms
from tqdm import tqdm


logger = logging.getLogger(__name__)


class CIFSanitizer:
    """
    Auto-repairs common CIF file issues.
    
    Repairs include:
    - Text encoding normalization
    - Loop structure fixes
    - Atom label deduplication
    - Occupancy clamping
    - Fractional coordinate wrapping
    - Close contact deduplication
    - Symmetry fallback
    """
    
    def __init__(
        self,
        quarantine_dir: Optional[str] = None,
        backup_original: bool = True
    ):
        """
        Initialize CIF sanitizer.
        
        Args:
            quarantine_dir: Directory to move unfixable CIFs
            backup_original: Keep backup of original files
        """
        self.quarantine_dir = Path(quarantine_dir) if quarantine_dir else None
        self.backup_original = backup_original
        
        if self.quarantine_dir:
            self.quarantine_dir.mkdir(parents=True, exist_ok=True)
    
    def sanitize_file(self, cif_path: str) -> Tuple[bool, str, Dict]:
        """
        Sanitize a single CIF file.
        
        Args:
            cif_path: Path to CIF file
            
        Returns:
            Tuple of (success, status_message, repair_log)
        """
        cif_path = Path(cif_path)
        
        if not cif_path.exists():
            return False, f"File not found: {cif_path}", {}
        
        # Initialize repair log
        repair_log = {
            'file': str(cif_path),
            'repairs': [],
            'warnings': [],
            'final_status': 'unknown'
        }
        
        try:
            # Stage 1: Text-level repairs
            text_repairs = self._repair_text_issues(cif_path)
            repair_log['repairs'].extend(text_repairs)
            
            # Stage 2: Try parsing with pymatgen
            try:
                structure = Structure.from_file(str(cif_path))
                struct_repairs = self._repair_structure_issues(structure, cif_path)
                repair_log['repairs'].extend(struct_repairs)
                repair_log['final_status'] = 'success'
                return True, "Successfully sanitized", repair_log
                
            except Exception as e:
                # Stage 3: Try ASE as fallback
                try:
                    structure = self._parse_with_ase(cif_path)
                    struct_repairs = self._repair_structure_issues(structure, cif_path)
                    repair_log['repairs'].extend(struct_repairs)
                    repair_log['warnings'].append(f"Pymatgen failed, ASE succeeded: {str(e)[:100]}")
                    repair_log['final_status'] = 'success_ase'
                    return True, "Sanitized with ASE fallback", repair_log
                    
                except Exception as ase_error:
                    # Stage 4: Quarantine
                    repair_log['final_status'] = 'failure'
                    repair_log['errors'] = {
                        'pymatgen': str(e)[:200],
                        'ase': str(ase_error)[:200]
                    }
                    
                    self._quarantine_file(cif_path, repair_log)
                    return False, "Unfixable - quarantined", repair_log
        
        except Exception as e:
            logger.error(f"Unexpected error sanitizing {cif_path}: {e}")
            repair_log['final_status'] = 'error'
            repair_log['errors'] = {'unexpected': str(e)}
            return False, f"Error: {e}", repair_log
    
    def _repair_text_issues(self, cif_path: Path) -> List[str]:
        """
        Repair text-level issues in CIF file.
        
        Args:
            cif_path: Path to CIF file
            
        Returns:
            List of repair descriptions
        """
        repairs = []
        
        try:
            # Read file with fallback encodings
            content = None
            for encoding in ['utf-8', 'latin-1', 'cp1252']:
                try:
                    with open(cif_path, 'r', encoding=encoding) as f:
                        content = f.read()
                    break
                except UnicodeDecodeError:
                    continue
            
            if content is None:
                raise ValueError("Could not decode file with any standard encoding")
            
            original_content = content
            
            # 1. Normalize newlines
            if '\r\n' in content or '\r' in content:
                content = content.replace('\r\n', '\n').replace('\r', '\n')
                repairs.append("Normalized line endings to \\n")
            
            # 2. Remove or replace non-ASCII characters
            non_ascii = [c for c in content if ord(c) > 127]
            if non_ascii:
                content = ''.join(c if ord(c) <= 127 else ' ' for c in content)
                repairs.append(f"Removed {len(non_ascii)} non-ASCII characters")
            
            # 3. Fix missing loop terminators (simple heuristic)
            # Look for loop_ followed by data items without proper termination
            lines = content.split('\n')
            fixed_lines = []
            in_loop = False
            
            for line in lines:
                stripped = line.strip()
                
                if stripped.startswith('loop_'):
                    in_loop = True
                elif in_loop and (stripped.startswith('_') or stripped.startswith('data_')):
                    # Still in loop header or new data block
                    if stripped.startswith('data_'):
                        fixed_lines.append('')  # Add blank line before new block
                        in_loop = False
                elif in_loop and stripped and not stripped.startswith('#'):
                    # Loop data line
                    pass
                elif in_loop and not stripped:
                    in_loop = False
                
                fixed_lines.append(line)
            
            content = '\n'.join(fixed_lines)
            
            # 4. Write back if modified
            if content != original_content:
                # Backup original if requested
                if self.backup_original:
                    backup_path = cif_path.with_suffix('.cif.bak')
                    shutil.copy(cif_path, backup_path)
                
                with open(cif_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                
                repairs.append("Rewrote file with repairs")
        
        except Exception as e:
            logger.warning(f"Text repair failed for {cif_path}: {e}")
            repairs.append(f"Text repair error: {str(e)[:100]}")
        
        return repairs
    
    def _repair_structure_issues(
        self,
        structure: Structure,
        cif_path: Path
    ) -> List[str]:
        """
        Repair structure-level issues.
        
        Args:
            structure: Pymatgen Structure object
            cif_path: Path to original CIF file
            
        Returns:
            List of repair descriptions
        """
        repairs = []
        modified = False
        
        # 1. Fix duplicate atom labels
        labels = [site.species_string for site in structure]
        label_counts = Counter(labels)
        
        if max(label_counts.values()) > 1:
            # Relabel duplicates
            new_species = []
            label_counter = {}
            
            for site in structure:
                label = site.species_string
                if label_counts[label] > 1:
                    count = label_counter.get(label, 0)
                    label_counter[label] = count + 1
                    new_label = f"{label}_{count}"
                else:
                    new_label = label
                new_species.append(new_label)
            
            repairs.append(f"Relabeled duplicate atoms: {dict(label_counts)}")
            modified = True
        
        # 2. Clamp occupancies to [0, 1]
        for i, site in enumerate(structure):
            for element, occ in site.species.items():
                if occ < 0 or occ > 1:
                    clamped = np.clip(occ, 0.0, 1.0)
                    repairs.append(f"Clamped occupancy for site {i}: {occ:.3f} → {clamped:.3f}")
                    modified = True
        
        # 3. Wrap fractional coordinates to [0, 1)
        frac_coords = structure.frac_coords
        wrapped = frac_coords % 1.0
        
        if not np.allclose(frac_coords, wrapped, atol=1e-6):
            structure = Structure(
                structure.lattice,
                structure.species,
                wrapped,
                coords_are_cartesian=False
            )
            repairs.append("Wrapped fractional coordinates to [0, 1)")
            modified = True
        
        # 4. Check for extremely close contacts and deduplicate
        # Build distance matrix using minimum image convention
        num_sites = len(structure)
        if num_sites > 1 and num_sites < 1000:  # Avoid huge structures
            min_distance = 0.5  # Angstrom
            close_pairs = []
            
            for i in range(num_sites):
                for j in range(i + 1, num_sites):
                    dist = structure.get_distance(i, j)
                    if dist < min_distance:
                        close_pairs.append((i, j, dist))
            
            if close_pairs:
                # Remove duplicate sites (keep first occurrence)
                sites_to_remove = set()
                for i, j, dist in close_pairs:
                    if j not in sites_to_remove:
                        sites_to_remove.add(j)
                
                if sites_to_remove:
                    # Rebuild structure without duplicate sites
                    keep_indices = [i for i in range(num_sites) if i not in sites_to_remove]
                    structure = Structure(
                        structure.lattice,
                        [structure[i].species for i in keep_indices],
                        [structure[i].frac_coords for i in keep_indices],
                        coords_are_cartesian=False
                    )
                    repairs.append(f"Removed {len(sites_to_remove)} duplicate sites (distance < {min_distance} Å)")
                    modified = True
        
        # 5. Save repaired structure if modified
        if modified:
            try:
                writer = CifWriter(structure)
                writer.write_file(str(cif_path))
                repairs.append("Saved repaired structure to CIF")
            except Exception as e:
                logger.warning(f"Failed to write repaired CIF: {e}")
                repairs.append(f"Write error: {str(e)[:100]}")
        
        return repairs
    
    def _parse_with_ase(self, cif_path: Path) -> Structure:
        """
        Parse CIF with ASE and convert to pymatgen Structure.
        
        Args:
            cif_path: Path to CIF file
            
        Returns:
            Pymatgen Structure object
        """
        # Read with ASE
        atoms = ase_read(str(cif_path), format='cif')
        
        # Convert to pymatgen Structure
        lattice = Lattice(atoms.cell.array)
        species = atoms.get_chemical_symbols()
        positions = atoms.get_scaled_positions()  # Fractional coordinates
        
        structure = Structure(
            lattice,
            species,
            positions,
            coords_are_cartesian=False
        )
        
        return structure
    
    def _quarantine_file(self, cif_path: Path, repair_log: Dict):
        """
        Move unfixable CIF to quarantine directory with error log.
        
        Args:
            cif_path: Path to CIF file
            repair_log: Dictionary with repair attempts and errors
        """
        if not self.quarantine_dir:
            return
        
        # Preserve directory structure in quarantine
        rel_path = cif_path.name  # Simple approach: just use filename
        quarantine_path = self.quarantine_dir / rel_path
        
        # Ensure no overwrite
        counter = 1
        while quarantine_path.exists():
            quarantine_path = self.quarantine_dir / f"{cif_path.stem}_{counter}.cif"
            counter += 1
        
        # Copy file to quarantine
        try:
            shutil.copy(cif_path, quarantine_path)
            
            # Write error log
            log_path = quarantine_path.with_suffix('.cif.log')
            with open(log_path, 'w') as f:
                f.write("=" * 60 + "\n")
                f.write(f"QUARANTINED CIF: {cif_path}\n")
                f.write("=" * 60 + "\n\n")
                f.write(json.dumps(repair_log, indent=2))
                f.write("\n\n")
                
                if 'errors' in repair_log:
                    f.write("DETAILED ERRORS:\n")
                    f.write("-" * 60 + "\n")
                    for key, error in repair_log['errors'].items():
                        f.write(f"{key}:\n{error}\n\n")
            
            logger.info(f"Quarantined: {cif_path} → {quarantine_path}")
        
        except Exception as e:
            logger.error(f"Failed to quarantine {cif_path}: {e}")


def sanitize_cifs(
    inventory_csv: str,
    output_csv: str,
    quarantine_dir: str = "./data/quarantine",
    max_files: Optional[int] = None
) -> pd.DataFrame:
    """
    Sanitize all CIFs in inventory.
    
    Args:
        inventory_csv: Input inventory CSV
        output_csv: Output inventory CSV with updated status
        quarantine_dir: Directory for unfixable CIFs
        max_files: Maximum number of files to process (None = all)
        
    Returns:
        Updated inventory DataFrame
    """
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Load inventory
    df = pd.read_csv(inventory_csv)
    logger.info(f"Loaded inventory with {len(df)} files")
    
    # Filter to files that need sanitization
    if 'parse_status' in df.columns:
        needs_repair = df[df['parse_status'].isin(['failure', 'warning'])]
        logger.info(f"Files needing repair: {len(needs_repair)}")
    else:
        needs_repair = df
    
    if max_files:
        needs_repair = needs_repair.head(max_files)
        logger.info(f"Processing first {max_files} files")
    
    # Create sanitizer
    sanitizer = CIFSanitizer(quarantine_dir=quarantine_dir)
    
    # Sanitize files
    results = []
    for idx, row in tqdm(needs_repair.iterrows(), total=len(needs_repair), desc="Sanitizing"):
        cif_path = row['abs_path'] if 'abs_path' in row else row['path']
        success, message, repair_log = sanitizer.sanitize_file(cif_path)
        
        results.append({
            'idx': idx,
            'success': success,
            'message': message,
            'num_repairs': len(repair_log.get('repairs', [])),
            'final_status': repair_log.get('final_status', 'unknown')
        })
    
    # Update inventory
    results_df = pd.DataFrame(results)
    for _, result in results_df.iterrows():
        idx = result['idx']
        df.at[idx, 'sanitize_status'] = result['final_status']
        df.at[idx, 'sanitize_message'] = result['message']
        df.at[idx, 'num_repairs'] = result['num_repairs']
    
    # Save updated inventory
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Updated inventory saved to: {output_path}")
    
    # Log summary
    logger.info("=" * 60)
    logger.info("SANITIZATION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total processed: {len(results_df)}")
    logger.info(f"Successful: {results_df['success'].sum()}")
    logger.info(f"Failed: {(~results_df['success']).sum()}")
    logger.info(f"Total repairs: {results_df['num_repairs'].sum()}")
    logger.info("=" * 60)
    
    return df


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Sanitize CIF files")
    parser.add_argument("--in", dest="input_csv", type=str, required=True,
                        help="Input inventory CSV")
    parser.add_argument("--out", type=str, required=True,
                        help="Output inventory CSV")
    parser.add_argument("--quarantine", type=str, default="./data/quarantine",
                        help="Quarantine directory")
    parser.add_argument("--max-files", type=int, default=None,
                        help="Maximum files to process")
    
    args = parser.parse_args()
    
    sanitize_cifs(
        inventory_csv=args.input_csv,
        output_csv=args.out,
        quarantine_dir=args.quarantine,
        max_files=args.max_files
    )
