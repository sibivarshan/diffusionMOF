"""
CLI Script: Evaluate Generated Structures

Compute validity, uniqueness, novelty, and other metrics (stub).
"""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    """Main entry point for evaluation CLI."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Evaluate generated MOF structures",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input directory with CIF files"
    )
    
    parser.add_argument(
        "--report",
        type=str,
        required=True,
        help="Output report JSON path"
    )
    
    args = parser.parse_args()
    
    print("⚠️  Evaluation module is a STUB.")
    print("Full implementation requires:")
    print("  - Validity checks (valence, coordination, distances)")
    print("  - Uniqueness via StructureMatcher")
    print("  - Novelty vs training set")
    print("  - Connectivity analysis")
    print("  - Density/volume realism")
    print("  - Metal geometry scoring")
    print()
    print(f"Would evaluate: {args.input}")
    print(f"Report would be saved to: {args.report}")


if __name__ == "__main__":
    main()
