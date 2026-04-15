from __future__ import annotations

import pickle
import numpy as np
import faiss
from pathlib import Path
from typing import List, Dict, Any

from src.utils.config import FAISS_INDEX_PATH, FAQ_CHUNKS_PATH, FAISS_TOP_K, SIMILARITY_THRESHOLD
from src.utils.logger import get_logger

logger = get_logger(__name__)


class FAISSRetriever:
    def __init__(
        self,
        index_path: Path = FAISS_INDEX_PATH,
        chunks_path: Path = FAQ_CHUNKS_PATH,
    ):
        index_path = Path(index_path)
        chunks_path = Path(chunks_path)

        if not index_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found at {index_path}. "
                "Run the training notebook and download the artifacts."
            )
        if not chunks_path.exists():
            raise FileNotFoundError(
                f"FAQ chunks not found at {chunks_path}. "
                "Run the training notebook and download the artifacts."
            )

        self.index = faiss.read_index(str(index_path))

        with open(chunks_path, "rb") as f:
            self.chunks: List[Dict[str, Any]] = pickle.load(f)

        logger.info(f"FAISSRetriever loaded: {self.index.ntotal} vectors, {len(self.chunks)} chunks")

    def retrieve(self, query_embedding: np.ndarray, top_k: int = FAISS_TOP_K) -> List[Dict[str, Any]]:
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        query_embedding = query_embedding.astype(np.float32)
        distances, indices = self.index.search(query_embedding, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            similarity = float(dist)
            if similarity < SIMILARITY_THRESHOLD:
                logger.debug(f"Chunk {idx} below similarity threshold ({similarity:.3f}), skipping")
                continue
            chunk = dict(self.chunks[idx])
            chunk["similarity"] = similarity
            results.append(chunk)

        logger.info(f"Retrieved {len(results)} chunks above threshold for query")
        return results
