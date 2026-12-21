"""The models this benchmark knows how to load correctly, with the settings each one needs.

Any other Hugging Face id or local folder still works; it is loaded with default settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class ModelSpec:
    hf_id: str
    alias: str
    params_billion: float
    # Commit to download. Every catalog model is pinned, so a later upload cannot change what is
    # benchmarked (repo code also runs from this commit for trust_remote_code models).
    revision: str | None = None
    trust_remote_code: bool = False
    model_kwargs: Mapping[str, Any] = field(default_factory=dict)  # for transformers' from_pretrained
    tokenizer_kwargs: Mapping[str, Any] = field(default_factory=dict)
    # Replace the model's forward with one that really attends bidirectionally (see bidirectional.py).
    fix_bidirectional_attention: bool = False

    @property
    def repo_name(self) -> str:
        return self.hf_id.split("/")[-1]


CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec("Qwen/Qwen3-Embedding-0.6B", "qwen3-0.6b", 0.6,
              revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
    ModelSpec("Qwen/Qwen3-Embedding-4B", "qwen3-4b", 4.0,
              revision="5cf2132abc99cad020ac570b19d031efec650f2b"),
    ModelSpec("Qwen/Qwen3-Embedding-8B", "qwen3-8b", 7.6,
              revision="1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"),
    ModelSpec(
        "nvidia/llama-nemotron-embed-1b-v2", "nemotron-1b", 1.2,
        revision="113abe4acafa848e77ead9c0623205e511932348",
        trust_remote_code=True,
    ),
    ModelSpec(
        "nvidia/llama-embed-nemotron-8b", "nemotron-8b", 7.5,
        revision="b565a1ea0ffa50fb489d6954a9e74b0a7d463326",
        trust_remote_code=True,
        # Its own code supports only eager and flash-attention. With the forward replaced, SDPA works
        # and is faster than eager without needing the flash-attn package.
        model_kwargs={"attn_implementation": "sdpa"},
        tokenizer_kwargs={"padding_side": "left"},  # as in the model card
        # Its code overrides LlamaModel._update_causal_mask, which transformers removed in 4.53,
        # so with the pinned transformers it would silently run with causal attention.
        fix_bidirectional_attention=True,
    ),
)


def find_spec(model: str) -> ModelSpec | None:
    """The catalog entry for an alias, a Hugging Face id, or an existing local folder named after the repo.

    Only a real folder is matched by its name: a Hub id from another organisation (unsloth/Qwen3-Embedding-0.6B)
    is a different model, and must not get the catalog model's pinned revision and loading settings."""
    key = model.strip().rstrip("/\\")
    folder_name = key.replace("\\", "/").rsplit("/", 1)[-1].lower() if Path(key).is_dir() else None
    for spec in CATALOG:
        if key.lower() in (spec.alias, spec.hf_id.lower()) or folder_name == spec.repo_name.lower():
            return spec
    return None


def expand_models(requested: list[str]) -> tuple[str, ...]:
    """Replace 'all' with every catalog model and aliases with Hugging Face ids; keep order, drop repeats."""
    expanded: list[str] = []
    for item in requested:
        if item.lower() == "all":
            names = [spec.hf_id for spec in CATALOG]
        else:
            spec = find_spec(item)
            names = [spec.hf_id if spec is not None and item.lower() == spec.alias else item]
        expanded.extend(name for name in names if name not in expanded)
    return tuple(expanded)
