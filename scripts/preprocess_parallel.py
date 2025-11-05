"""
FASTER Parallel Preprocessing Script

Processes CIF files using multiple CPU cores to speed up preprocessing.
Uses 50% of available cores by default.
"""

import sys
import logging
from pathlib import Path
import yaml
import argparse
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import warnings

# Suppress pymatgen warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# Suppress logging warnings
logging.getLogger('src.data.cif_loader').setLevel(logging.ERROR)
logging.getLogger('src.data.graph_builder').setLevel(logging.ERROR)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.cif_loader import load_cif
from src.data.graph_builder import build_pbc_graph
import torch
import numpy as np


def process_single_cif(args):
    """Process a single CIF file (worker function)."""
    cif_path, config, cache_dir = args
    
    try:
        # Suppress warnings in worker process
        warnings.filterwarnings('ignore')
        
        # Load structure
        structure = load_cif(cif_path)
        if structure is None:
            return {'status': 'failed', 'reason': 'invalid_cif'}
        
        # Build graph
        graph_data = build_pbc_graph(
            structure,
            knn=config.get('knn', 12),
            cutoff=config.get('cutoff', 10.0),
            self_loops=config.get('self_loops', False)
        )
        
        if graph_data is None:
            return {'status': 'failed', 'reason': 'graph_build_failed'}
        
        # Save to cache
        output_file = cache_dir / f"{Path(cif_path).stem}.npz"
        
        # Convert to numpy for saving
        save_data = {
            'atom_types': graph_data['atom_types'].cpu().numpy(),
            'coords': graph_data['coords'].cpu().numpy(),
            'edge_index': graph_data['edge_index'].cpu().numpy(),
            'lattice_matrix': graph_data['lattice_matrix'].cpu().numpy(),
            'lattice_params': graph_data['lattice_params'].cpu().numpy(),
            'num_atoms': graph_data['num_atoms']
        }
        
        if 'edge_shifts' in graph_data:
            save_data['edge_shifts'] = graph_data['edge_shifts'].cpu().numpy()
        
        np.savez_compressed(output_file, **save_data)
        
        return {'status': 'success', 'file': str(cif_path)}
        
    except KeyboardInterrupt:
        raise
    except Exception as e:
        # Silently skip errors
        return {'status': 'failed', 'reason': str(type(e).__name__)}


def preprocess_parallel(config_path: str, paths_path: str, num_workers: int = None):
    """
    Parallel preprocessing of CIF files.
    
    Args:
        config_path: Path to preprocessing config
        paths_path: Path to paths config
        num_workers: Number of parallel workers (default: 50% of CPUs)
    """
    
    # Load configs
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    with open(paths_path) as f:
        paths_config = yaml.safe_load(f)
    
    # Setup paths
    cif_dir = Path(paths_config.get('data_root', paths_config.get('cif_dir', './cifs')))
    cache_dir = Path(paths_config.get('cache_dir', './data/cache'))
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all CIF files
    cif_files = list(cif_dir.glob('*.cif'))
    print(f"✅ Found {len(cif_files)} CIF files")
    
    # Already processed files
    existing_npz = set(f.stem for f in cache_dir.glob('*.npz'))
    cif_files = [f for f in cif_files if f.stem not in existing_npz]
    
    if not cif_files:
        print("✅ All files already preprocessed!")
        return
    
    print(f"📦 Need to process: {len(cif_files)} files")
    print(f"⏭️  Skipping: {len(existing_npz)} already done")
    
    # Determine number of workers
    if num_workers is None:
        num_workers = max(1, mp.cpu_count() // 2)  # Use 50% of cores
    
    print(f"🚀 Using {num_workers} parallel workers")
    print(f"⏱️  Estimated time: ~{len(cif_files) * 3 / num_workers / 60:.1f} minutes\n")
    
    # Prepare arguments
    args_list = [(str(f), config, cache_dir) for f in cif_files]
    
    # Process in parallel
    success_count = 0
    failed_count = 0
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Submit all tasks
        futures = {executor.submit(process_single_cif, args): args[0] 
                   for args in args_list}
        
        # Progress bar
        with tqdm(total=len(cif_files), desc="Preprocessing", unit="file") as pbar:
            for future in as_completed(futures):
                result = future.result()
                if result and result['status'] == 'success':
                    success_count += 1
                else:
                    failed_count += 1
                pbar.update(1)
                pbar.set_postfix({'✓': success_count, '✗': failed_count}, refresh=False)
    
    print(f"\n✅ Preprocessing complete!")
    print(f"   Success: {success_count}")
    print(f"   Failed: {failed_count}")
    print(f"   Total: {success_count + failed_count}")
    print(f"   Output: {cache_dir}")


def main():
    parser = argparse.ArgumentParser(description='Fast parallel CIF preprocessing')
    parser.add_argument('--config', type=str, default='configs/preprocess.yaml',
                        help='Path to preprocessing config')
    parser.add_argument('--paths', type=str, default='configs/paths.local.yaml',
                        help='Path to paths config')
    parser.add_argument('--workers', type=int, default=None,
                        help='Number of parallel workers (default: 50%% of CPUs)')
    
    args = parser.parse_args()
    
    print("⚡ FAST PARALLEL PREPROCESSING ⚡")
    print("=" * 50)
    
    preprocess_parallel(args.config, args.paths, args.workers)


if __name__ == '__main__':
    main()
