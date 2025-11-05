"""
CLI Script: Sanitize CIF Files

Auto-repairs common CIF issues and quarantines unfixable files.
"""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.cif_sanitizer import sanitize_cifs


def main():
    """Main entry point for sanitization CLI."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Auto-repair CIF file issues",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--in",
        dest="input_csv",
        type=str,
        required=True,
        help="Input inventory CSV from inventory.py"
    )
    
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output CSV with sanitization results"
    )
    
    parser.add_argument(
        "--quarantine",
        type=str,
        default="./data/quarantine",
        help="Directory for unfixable CIF files"
    )
    
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Maximum number of files to process (for testing)"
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
    
    # Sanitize CIFs
    print(f"🔧 Sanitizing CIF files from inventory: {args.input_csv}")
    print(f"📂 Quarantine directory: {args.quarantine}")
    print()
    
    df = sanitize_cifs(
        inventory_csv=args.input_csv,
        output_csv=args.out,
        quarantine_dir=args.quarantine,
        max_files=args.max_files
    )
    
    print()
    print(f"✅ Sanitization complete!")
    print(f"📊 Updated inventory saved to: {args.out}")


if __name__ == "__main__":
    main()
