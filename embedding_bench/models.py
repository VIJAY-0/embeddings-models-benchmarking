"""The embedding model: loading, encoding on CPU, and measuring its serialized size."""

from __future__ import annotations

import io

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from .config import BenchmarkConfig
from .precision import Precision


class EmbeddingModel:
    """A sentence-transformer loaded on CPU at a given precision."""

    def __init__(self, network: torch.nn.Module, batch_size: int) -> None:
        self._network = network
        self._batch_size = batch_size

    @classmethod
    def load(cls, name: str, precision: Precision, config: BenchmarkConfig) -> EmbeddingModel:
        network = SentenceTransformer(name, cache_folder=str(config.cache_dir), device="cpu")
        network.max_seq_length = min(config.max_seq_length, network.max_seq_length)
        network = precision.apply(network)
        network.eval()
        return cls(network, config.batch_size)

    def encode(self, texts: list[str]) -> np.ndarray:
        """L2-normalised float32 embeddings, one row per text."""
        with torch.inference_mode():
            embeddings = self._network.encode(
                texts,
                batch_size=self._batch_size,
                convert_to_tensor=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return embeddings.float().cpu().numpy()

    def size_mb(self) -> float:
        """Size of the serialized state_dict in megabytes (10^6 bytes)."""
        buffer = io.BytesIO()
        torch.save(self._network.state_dict(), buffer)
        return buffer.getbuffer().nbytes / 1e6
