"""
CIF Inventory Module

Recursively scans directories for CIF files, performs quick sanity checks,
and generates a comprehensive inventory CSV with metadata and parse status.
"""

import hashlib
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import csv
from datetime import datetime

import pandas as pd
from pymatgen.core import Structure
from ase.io import read as ase_read
from tqdm import tqdm


logger = logging.getLogger(__name__)


class CIFInventory:
    """
    Scans and inventories CIF files with metadata and parse status.
    
    Attributes:
        root_dir: Root directory to scan for CIF files
        recursive: Whether to scan subdirectories recursively
        quick_parse: Perform quick parse test with pymatgen/ASE
    """
    
    def __init__(
        self,
        root_dir: str,
        recursive: bool = True,
        quick_parse: bool = True
    ):
        """
        Initialize CIF inventory scanner.
        
        Args:
            root_dir: Root directory containing CIF files
            recursive: Scan subdirectories recursively
            quick_parse: Test parsing with pymatgen/ASE
        """
        self.root_dir = Path(root_dir)
        self.recursive = recursive
        self.quick_parse = quick_parse
        
        if not self.root_dir.exists():
            raise ValueError(f"Root directory does not exist: {root_dir}")
    
    def scan(self) -> pd.DataFrame:
        """
        Scan directory and create inventory.
        
        Returns:
            DataFrame with columns: path, size_bytes, mtime, group, subset,
            sha1, parse_status, error_message
        """
        logger.info(f"Scanning CIF files in: {self.root_dir}")
        
        # Find all CIF files
        if self.recursive:
            cif_files = list(self.root_dir.rglob("*.cif"))
        else:
            cif_files = list(self.root_dir.glob("*.cif"))
        
        logger.info(f"Found {len(cif_files)} CIF files")
        
        # Process each file
        records = []
        for cif_path in tqdm(cif_files, desc="Inventorying CIFs"):
            record = self._process_file(cif_path)
            records.append(record)
        
        # Create DataFrame
        df = pd.DataFrame(records)
        
        # Add summary statistics
        self._log_summary(df)
        
        return df
    
    def _process_file(self, cif_path: Path) -> Dict:
        """
        Process single CIF file and extract metadata.
        
        Args:
            cif_path: Path to CIF file
            
        Returns:
            Dictionary with file metadata and parse status
        """
        # Get basic file metadata
        stat = cif_path.stat()
        rel_path = cif_path.relative_to(self.root_dir)
        
        record = {
            'path': str(rel_path),
            'abs_path': str(cif_path),
            'size_bytes': stat.st_size,
            'mtime': datetime.fromtimestamp(stat.st_mtime).isoformat(),
            'group': self._determine_group(rel_path),
            'subset': self._determine_subset(rel_path),
            'sha1': self._compute_sha1(cif_path),
            'parse_status': 'unknown',
            'error_message': ''
        }
        
        # Quick parse test if enabled
        if self.quick_parse:
            parse_status, error_msg = self._test_parse(cif_path)
            record['parse_status'] = parse_status
            record['error_message'] = error_msg
        
        return record
    
    def _determine_group(self, rel_path: Path) -> str:
        """
        Determine structure group (CR, NCR, etc.) from path.
        
        Args:
            rel_path: Relative path to CIF file
            
        Returns:
            Group name ('CR', 'NCR', 'Unknown')
        """
        parts = rel_path.parts
        
        if 'CR' in parts:
            return 'CR'
        elif 'NCR' in parts:
            return 'NCR'
        else:
            return 'Unknown'
    
    def _determine_subset(self, rel_path: Path) -> str:
        """
        Determine structure subset (ASR, FSR, Ion, NCR) from path.
        
        Args:
            rel_path: Relative path to CIF file
            
        Returns:
            Subset name or 'Unknown'
        """
        parts = rel_path.parts
        
        # Check for known subsets
        subsets = ['ASR', 'FSR', 'Ion', 'NCR']
        for subset in subsets:
            if subset in parts:
                return subset
        
        return 'Unknown'
    
    def _compute_sha1(self, file_path: Path) -> str:
        """
        Compute SHA-1 hash of file for deduplication.
        
        Args:
            file_path: Path to file
            
        Returns:
            SHA-1 hash as hex string
        """
        sha1 = hashlib.sha1()
        
        try:
            with open(file_path, 'rb') as f:
                # Read in chunks to handle large files
                while chunk := f.read(8192):
                    sha1.update(chunk)
            return sha1.hexdigest()
        except Exception as e:
            logger.warning(f"Failed to compute SHA-1 for {file_path}: {e}")
            return ''
    
    def _test_parse(self, cif_path: Path) -> Tuple[str, str]:
        """
        Test parsing CIF with pymatgen and ASE.
        
        Args:
            cif_path: Path to CIF file
            
        Returns:
            Tuple of (status, error_message)
            Status is 'success', 'warning', or 'failure'
        """
        # Try pymatgen first
        try:
            structure = Structure.from_file(str(cif_path))
            
            # Basic sanity checks
            if len(structure) == 0:
                return 'warning', 'Empty structure (0 atoms)'
            
            if len(structure) > 10000:
                return 'warning', f'Very large structure ({len(structure)} atoms)'
            
            # Check for reasonable lattice parameters
            lattice = structure.lattice
            if any(l < 1.0 or l > 500.0 for l in [lattice.a, lattice.b, lattice.c]):
                return 'warning', f'Unusual lattice parameters: a={lattice.a:.2f}, b={lattice.b:.2f}, c={lattice.c:.2f}'
            
            return 'success', ''
            
        except Exception as e:
            pymatgen_error = str(e)
            
            # Try ASE as fallback
            try:
                atoms = ase_read(str(cif_path), format='cif')
                
                if len(atoms) == 0:
                    return 'warning', 'ASE: Empty structure (0 atoms)'
                
                return 'warning', f'Pymatgen failed but ASE succeeded: {pymatgen_error[:100]}'
                
            except Exception as ase_error:
                return 'failure', f'Pymatgen: {pymatgen_error[:100]} | ASE: {str(ase_error)[:100]}'
    
    def _log_summary(self, df: pd.DataFrame):
        """
        Log summary statistics of inventory.
        
        Args:
            df: Inventory DataFrame
        """
        logger.info("=" * 60)
        logger.info("INVENTORY SUMMARY")
        logger.info("=" * 60)
        
        # Overall stats
        logger.info(f"Total files: {len(df)}")
        logger.info(f"Total size: {df['size_bytes'].sum() / 1e6:.2f} MB")
        logger.info(f"Average size: {df['size_bytes'].mean() / 1e3:.2f} KB")
        
        # By group
        logger.info("\nBy Group:")
        for group, count in df['group'].value_counts().items():
            logger.info(f"  {group}: {count}")
        
        # By subset
        logger.info("\nBy Subset:")
        for subset, count in df['subset'].value_counts().items():
            logger.info(f"  {subset}: {count}")
        
        # Parse status
        if 'parse_status' in df.columns:
            logger.info("\nParse Status:")
            for status, count in df['parse_status'].value_counts().items():
                pct = 100 * count / len(df)
                logger.info(f"  {status}: {count} ({pct:.1f}%)")
            
            # Show some failure examples
            failures = df[df['parse_status'] == 'failure']
            if len(failures) > 0:
                logger.info(f"\nFirst 5 parse failures:")
                for idx, row in failures.head(5).iterrows():
                    logger.info(f"  {row['path']}: {row['error_message'][:80]}")
        
        logger.info("=" * 60)


def create_inventory(
    root_dir: str,
    output_csv: str,
    recursive: bool = True,
    quick_parse: bool = True
) -> pd.DataFrame:
    """
    Create CIF inventory and save to CSV.
    
    Args:
        root_dir: Root directory containing CIF files
        output_csv: Output CSV file path
        recursive: Scan subdirectories recursively
        quick_parse: Test parsing with pymatgen/ASE
        
    Returns:
        DataFrame with inventory
    """
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create inventory
    inventory = CIFInventory(root_dir, recursive, quick_parse)
    df = inventory.scan()
    
    # Save to CSV
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Inventory saved to: {output_path}")
    
    return df


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Create CIF inventory")
    parser.add_argument("--root", type=str, required=True, help="Root directory with CIF files")
    parser.add_argument("--out", type=str, required=True, help="Output CSV file")
    parser.add_argument("--no-recursive", action="store_true", help="Don't scan subdirectories")
    parser.add_argument("--no-parse", action="store_true", help="Skip parse testing")
    
    args = parser.parse_args()
    
    create_inventory(
        root_dir=args.root,
        output_csv=args.out,
        recursive=not args.no_recursive,
        quick_parse=not args.no_parse
    )
