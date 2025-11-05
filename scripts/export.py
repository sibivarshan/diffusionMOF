"""
CLI Script: Export Structures to CIF

Convert generated NPZ structures to standard CIF files.
"""

import sys
import logging
from pathlib import Path
import yaml
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def export_structures(input_dir: str, output_dir: str):
    """
    Export NPZ structures to CIF files.
    
    Args:
        input_dir: Directory with NPZ files
        output_dir: Output directory for CIF files
    """
    from src.export.export_cif import export_to_cif
    import json
    
    logger = logging.getLogger(__name__)
    
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all NPZ files
    npz_files = list(input_dir.glob("*.npz"))
    logger.info(f"Found {len(npz_files)} NPZ files to export")
    
    num_success = 0
    num_failed = 0
    
    for npz_path in npz_files:
        try:
            # Load structure
            data = np.load(npz_path)
            
            # Load metadata if available
            metadata_path = npz_path.with_suffix('.json')
            metadata = None
            if metadata_path.exists():
                with open(metadata_path) as f:
                    metadata = json.load(f)
            
            # Export to CIF
            cif_path = output_dir / npz_path.with_suffix('.cif').name
            
            success = export_to_cif(
                frac_coords=data['frac_coords'],
                atomic_numbers=data['atomic_numbers'],
                lattice=data['lattice'],
                output_path=str(cif_path),
                metadata=metadata
            )
            
            if success:
                num_success += 1
            else:
                num_failed += 1
                
        except Exception as e:
            logger.error(f"Failed to export {npz_path}: {e}")
            num_failed += 1
    
    logger.info(f"Export complete: {num_success} success, {num_failed} failed")


def main():
    """Main entry point for export CLI."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Export structures to CIF format",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input directory with NPZ files"
    )
    
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output directory for CIF files"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print(f"📤 Exporting structures to CIF...")
    print(f"📁 Input: {args.input}")
    print(f"📂 Output: {args.out}")
    print()
    
    export_structures(args.input, args.out)
    
    print()
    print(f"✅ Export complete!")


if __name__ == "__main__":
    main()
