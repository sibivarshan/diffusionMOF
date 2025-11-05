"""
CLI Script: Create CIF Inventory

Scans local CIF directories and creates comprehensive inventory with metadata.
"""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.cif_inventory import create_inventory


def main():
    """Main entry point for inventory CLI."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Create comprehensive CIF inventory",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--root",
        type=str,
        required=True,
        help="Root directory containing CIF files"
    )
    
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output CSV file path"
    )
    
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Don't scan subdirectories recursively"
    )
    
    parser.add_argument(
        "--no-parse",
        action="store_true",
        help="Skip parse testing (faster but less informative)"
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
    
    # Create inventory
    print(f"🔍 Scanning CIF files in: {args.root}")
    print(f"📝 Output will be saved to: {args.out}")
    print()
    
    df = create_inventory(
        root_dir=args.root,
        output_csv=args.out,
        recursive=not args.no_recursive,
        quick_parse=not args.no_parse
    )
    
    print()
    print(f"✅ Inventory complete! Found {len(df)} CIF files.")
    print(f"📊 Results saved to: {args.out}")


if __name__ == "__main__":
    main()
