"""
CLI Script: Preprocess CIFs to Graph Tensors

Converts sanitized CIF files to preprocessed NPZ/HDF5 graph tensors.
"""

import sys
import logging
from pathlib import Path
import yaml
import warnings

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Suppress specific loggers
logging.getLogger('src.data.cif_loader').setLevel(logging.ERROR)
logging.getLogger('src.data.graph_builder').setLevel(logging.ERROR)


def preprocess_cifs(config: dict, paths_config: dict):
    """
    Preprocess CIF files to graph tensors.
    
    Args:
        config: Preprocessing configuration
        paths_config: Path configuration
    """
    from src.data.cif_loader import load_cif
    from src.data.standardize import standardize_structure
    from src.data.graph_builder import build_pbc_graph
    import numpy as np
    from tqdm import tqdm
    
    # Get paths
    cache_dir = Path(paths_config['cache_dir'])
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # TODO: Load file list from splits
    # For now, scan directories
    cif_dirs = [
        Path(paths_config['cr_asr']),
        Path(paths_config['cr_fsr']),
        Path(paths_config['cr_ion']),
        Path(paths_config['ncr']),
    ]
    
    all_cifs = []
    for cif_dir in cif_dirs:
        if cif_dir.exists():
            all_cifs.extend(list(cif_dir.glob('**/*.cif')))
    
    logger = logging.getLogger(__name__)
    logger.info(f"Found {len(all_cifs)} CIF files to preprocess")
    
    # Process each CIF
    num_success = 0
    num_failed = 0
    
    for i, cif_path in enumerate(tqdm(all_cifs, desc="Preprocessing")):
        try:
            # Load structure
            structure = load_cif(
                str(cif_path),
                use_conventional=config['standardization']['use_conventional']
            )
            
            if structure is None:
                num_failed += 1
                continue
            
            # Standardize
            structure = standardize_structure(
                structure,
                remove_solvent=config['parse']['remove_solvent'],
                fix_occupancy=config['parse']['set_full_occupancy'],
                occ_threshold=config['parse']['occupancy_threshold']
            )
            
            # Build graph
            graph_data = build_pbc_graph(
                structure,
                knn=config['graph']['knn'],
                cutoff=config['graph']['cutoff'],
                self_loops=config['graph']['self_loops']
            )
            
            # Add structure data
            graph_data['lattice'] = structure.lattice.matrix.astype(np.float32)
            graph_data['frac_coords'] = structure.frac_coords.astype(np.float32)
            graph_data['atomic_numbers'] = np.array(
                [site.specie.Z for site in structure],
                dtype=np.int32
            )
            
            # Save to NPZ
            output_path = cache_dir / f"structure_{i:06d}.npz"
            np.savez_compressed(output_path, **graph_data)
            
            num_success += 1
            
        except Exception as e:
            logger.error(f"Failed to preprocess {cif_path}: {e}")
            num_failed += 1
    
    logger.info(f"Preprocessing complete: {num_success} success, {num_failed} failed")
    
    # TODO: Create train/val/test splits
    # TODO: Compute dataset statistics


def main():
    """Main entry point for preprocessing CLI."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Preprocess CIF files to graph tensors",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Preprocessing config YAML"
    )
    
    parser.add_argument(
        "--paths",
        type=str,
        required=True,
        help="Paths config YAML"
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
    
    # Load configs
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    with open(args.paths) as f:
        paths_config = yaml.safe_load(f)
    
    print(f"⚙️  Preprocessing CIF files...")
    print(f"📋 Config: {args.config}")
    print(f"📂 Paths: {args.paths}")
    print()
    
    preprocess_cifs(config, paths_config)
    
    print()
    print(f"✅ Preprocessing complete!")


if __name__ == "__main__":
    main()
