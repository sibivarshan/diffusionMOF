"""
Reticular Mode Modules

Coarse-grained representation with SBUs and linkers.
"""

import torch.nn as nn


class SBUEncoder(nn.Module):
    """Encode Secondary Building Units."""
    
    def __init__(self, num_sbu_types, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_sbu_types, embedding_dim)


class LinkerEncoder(nn.Module):
    """Encode organic linker molecules."""
    
    def __init__(self, num_linker_types, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_linker_types, embedding_dim)
