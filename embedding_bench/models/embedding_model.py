"""An embedding model loaded at one precision on one device: encoding and serialized size.

Weights are loaded directly in the target dtype and, on CUDA, directly onto the GPU, so an 8B model in
bf16 never needs a 30 GB fp32 copy in memory. int8 is PyTorch dynamic quantization, CPU only.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from ..config import Config
from ..system.device import bf16_is_native
from .catalog import ModelSpec, find_spec
from .hub import model_source

LOAD_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16, "int8": torch.float32}


class EmbeddingModel:
    """Encodes queries and documents with the model's own "query" / "document" prompts when it defines
    them (the Qwen3 and Nemotron models do), as their model cards prescribe for retrieval."""

    def __init__(self, network: SentenceTransformer, batch_size: int) -> None:
        self._network = network
        self._batch_size = batch_size

    @classmethod
    def load(cls, name: str, precision: str, config: Config) -> EmbeddingModel:
        device = config.device
        if precision == "int8" and device != "cpu":  # fail before a long load
            raise RuntimeError("int8 uses PyTorch dynamic quantization, which only runs on CPU; "
                               "run with --device cpu to benchmark int8")
        if precision == "bf16" and not bf16_is_native(device):
            print("  note: this GPU has no native bf16 (needs Ampere or newer); bf16 runs emulated and slow")

        spec = find_spec(name)
        source = model_source(name, config.cache_dir)
        model_kwargs: dict[str, Any] = {**(spec.model_kwargs if spec else {}), "dtype": LOAD_DTYPES[precision]}
        if device.startswith("cuda"):
            model_kwargs["device_map"] = device  # straight onto the GPU, not staged in CPU memory

        network = SentenceTransformer(source, device=device, cache_folder=str(config.cache_dir),
                                      model_kwargs=model_kwargs, **_spec_arguments(spec, source))
        if spec is not None and spec.fix_bidirectional_attention:
            from .bidirectional import make_bidirectional

            make_bidirectional(network[0].auto_model)
        network.max_seq_length = min(config.max_seq_length, network.max_seq_length)
        if precision == "int8":
            # In place: a copy would double peak memory (10 GB for a 1.2B model, 60 GB for an 8B one).
            torch.ao.quantization.quantize_dynamic(network, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
        network.eval()
        return cls(network, config.batch_size)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(self._network.encode_query, texts)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(self._network.encode_document, texts)

    def _encode(self, encode: Callable[..., torch.Tensor], texts: list[str]) -> np.ndarray:
        """L2-normalised float32 embeddings, one row per text. The final copy to the CPU waits for the
        GPU to finish, so timing an encode call measures all of its GPU work."""
        with torch.inference_mode():
            embeddings = encode(texts, batch_size=self._batch_size, convert_to_tensor=True,
                                normalize_embeddings=True, show_progress_bar=False)
        return embeddings.float().cpu().numpy()

    def count_tokens(self, texts: list[str]) -> int:
        """Total tokens in `texts` after truncation to max_seq_length, as the model's tokenizer counts them."""
        encoded = self._network.tokenizer(
            texts, add_special_tokens=True, truncation=True,
            max_length=self._network.max_seq_length, padding=False,
        )
        return sum(len(ids) for ids in encoded["input_ids"])

    def size_mb(self) -> float:
        """Size of the serialized state_dict in MB (10^6 bytes). The bytes are counted as torch.save
        writes them rather than kept, so an 8B model needs no extra 30 GB just to be measured."""
        counter = _ByteCounter()
        torch.save(self._network.state_dict(), counter)
        return counter.count / 1e6


def _spec_arguments(spec: ModelSpec | None, source: str) -> dict[str, Any]:
    """SentenceTransformer arguments a catalog model needs; none for other models."""
    if spec is None:
        return {}
    arguments: dict[str, Any] = {"trust_remote_code": spec.trust_remote_code}
    if spec.tokenizer_kwargs:
        arguments["tokenizer_kwargs"] = dict(spec.tokenizer_kwargs)
    if spec.revision is not None and source == spec.hf_id:  # a revision only applies to downloads
        arguments["revision"] = spec.revision
    return arguments


class _ByteCounter:
    """A write-only file object that counts the bytes written to it."""

    def __init__(self) -> None:
        self.count = 0

    def write(self, data) -> int:
        size = memoryview(data).nbytes
        self.count += size
        return size

    def flush(self) -> None:
        pass
