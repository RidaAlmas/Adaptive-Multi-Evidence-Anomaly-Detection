"""
FAISS Memory Bank Search Module
Stage 2A: Cosine Similarity Nearest-Neighbor Retrieval for Normal Features

Uses FAISS IndexFlatIP on L2-normalized DINOv2 feature vectors to retrieve
the top-k nearest normal reference prototypes and their cosine similarities.
"""

import os
import json
import logging
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np

logger = logging.getLogger("FAISSMemory")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[INFO] %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("faiss not installed. Falling back to NumPy cosine search.")


class FAISSMemory:
    """
    FAISS-based Cosine Similarity Memory Bank.
    
    Uses faiss.IndexFlatIP on L2-normalized embeddings so that inner product
    directly computes the exact cosine similarity between query and memory features.
    """

    def __init__(self, dimension: Optional[int] = None):
        self.dimension = dimension
        self.index = None
        self.features: Optional[np.ndarray] = None
        self.metadata: Optional[List[Dict[str, Any]]] = None

    def build_index(self, features: np.ndarray, metadata: Optional[List[Dict[str, Any]]] = None):
        """
        Builds FAISS IndexFlatIP from an array of normal feature vectors.
        
        Args:
            features: np.ndarray of shape (N, D).
            metadata: Optional list of N metadata dictionaries.
        """
        if not isinstance(features, np.ndarray):
            features = np.array(features, dtype=np.float32)
        else:
            features = features.astype(np.float32)

        if len(features.shape) == 1:
            features = features.reshape(1, -1)

        n_samples, dim = features.shape
        self.dimension = dim

        # Verify / enforce L2 normalization for exact cosine similarity
        norms = np.linalg.norm(features, axis=-1, keepdims=True)
        norms[norms < 1e-12] = 1e-12
        features = features / norms

        self.features = features
        self.metadata = metadata

        if FAISS_AVAILABLE:
            # Inner Product index on L2-normalized vectors == Cosine Similarity
            self.index = faiss.IndexFlatIP(self.dimension)
            self.index.add(self.features)
            logger.info(f"Built FAISS IndexFlatIP with {self.index.ntotal} vectors of dimension {self.dimension}.")
        else:
            logger.info(f"NumPy memory bank initialized with {n_samples} vectors of dimension {self.dimension}.")

    def save_index(self, path: str):
        """Saves the FAISS index to the specified disk path."""
        if not FAISS_AVAILABLE or self.index is None:
            raise RuntimeError("Cannot save FAISS index: FAISS is unavailable or index is not built.")

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        faiss.write_index(self.index, path)
        logger.info(f"FAISS index successfully saved to: {path}")

    def load_index(self, path: str, metadata_path: Optional[str] = None):
        """
        Loads an existing FAISS index from disk.
        Optionally loads corresponding metadata JSON.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"FAISS index file not found: {path}")

        if not FAISS_AVAILABLE:
            raise RuntimeError("FAISS is not available in the current environment.")

        self.index = faiss.read_index(path)
        self.dimension = self.index.d
        logger.info(f"Loaded FAISS index from {path} (total vectors: {self.index.ntotal}, dim: {self.dimension}).")

        if metadata_path and os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            logger.info(f"Loaded {len(self.metadata)} metadata records from {metadata_path}.")

    def search(
        self,
        query_feature: np.ndarray,
        k: int = 5
    ) -> Tuple[np.ndarray, np.ndarray, List[Optional[Dict[str, Any]]]]:
        """
        Queries the memory bank for the top-k nearest normal features.
        
        Args:
            query_feature: Query vector of shape (D,) or (1, D) or (B, D).
            k: Number of nearest neighbors to retrieve.
            
        Returns:
            similarities: Array of cosine similarity scores (top-k).
            indices: Array of memory bank indices (top-k).
            matched_metadata: List of metadata dicts corresponding to retrieved indices.
        """
        if not isinstance(query_feature, np.ndarray):
            query_feature = np.array(query_feature, dtype=np.float32)
        else:
            query_feature = query_feature.astype(np.float32)

        is_single = len(query_feature.shape) == 1
        if is_single:
            query_feature = query_feature.reshape(1, -1)

        # L2-normalize query
        norms = np.linalg.norm(query_feature, axis=-1, keepdims=True)
        norms[norms < 1e-12] = 1e-12
        query_feature = query_feature / norms

        total_available = self.index.ntotal if (FAISS_AVAILABLE and self.index is not None) else (len(self.features) if self.features is not None else 0)
        eff_k = min(k, total_available)

        if FAISS_AVAILABLE and self.index is not None:
            similarities, indices = self.index.search(query_feature, eff_k)
        elif self.features is not None:
            # Fallback pure NumPy cosine similarity
            sim_matrix = np.dot(query_feature, self.features.T)
            indices = np.argsort(-sim_matrix, axis=1)[:, :eff_k]
            similarities = np.take_along_axis(sim_matrix, indices, axis=1)
        else:
            raise RuntimeError("Memory bank index is not built or loaded.")

        # Map metadata
        matched_meta: List[Optional[Dict[str, Any]]] = []
        if self.metadata is not None:
            if is_single:
                matched_meta = [self.metadata[idx] if 0 <= idx < len(self.metadata) else None for idx in indices[0]]
            else:
                matched_meta = [
                    [self.metadata[idx] if 0 <= idx < len(self.metadata) else None for idx in row]
                    for row in indices
                ]

        if is_single:
            return similarities[0], indices[0], matched_meta
        return similarities, indices, matched_meta
