"""Bidirectional attention for Llama-based embedding models whose own code no longer achieves it.

nvidia/llama-embed-nemotron-8b makes LlamaModel bidirectional by overriding `_update_causal_mask`.
transformers 4.53 removed that hook (masks moved to masking_utils), so with newer transformers the
override is never called and the model silently attends causally, which gives wrong embeddings.

`make_bidirectional` swaps in a forward pass that builds a padding-only (non-causal) mask. It is adapted
from the version-independent forward in nvidia/llama-nemotron-embed-1b-v2 (Apache-2.0), without the
key/value cache, which embedding never uses.
"""

from __future__ import annotations

import types

import torch


def make_bidirectional(model: torch.nn.Module) -> None:
    """Make a transformers LlamaModel (or subclass) attend to all non-padding tokens in both directions."""
    for layer in model.layers:
        layer.self_attn.is_causal = False
    model.forward = types.MethodType(_bidirectional_forward, model)


def _bidirectional_forward(
    self: torch.nn.Module,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    inputs_embeds: torch.FloatTensor | None = None,
    **_: object,
):
    from transformers.modeling_outputs import BaseModelOutputWithPast

    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)
    if position_ids is None:
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)

    mask = _padding_mask(self.config, inputs_embeds, attention_mask)
    hidden_states = inputs_embeds
    position_embeddings = self.rotary_emb(hidden_states, position_ids)
    for layer in self.layers[: self.config.num_hidden_layers]:
        output = layer(
            hidden_states,
            attention_mask=mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
        )
        hidden_states = output[0] if isinstance(output, tuple) else output  # tuple before transformers 4.54

    return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden_states))


def _padding_mask(config, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor | None:
    """A mask that hides padding only, in the form the configured attention implementation expects."""
    if attention_mask is None:
        return None
    if getattr(config, "_attn_implementation", None) == "flash_attention_2":
        # Flash attention takes the 2D mask directly, and is fastest with none when nothing is padded.
        return attention_mask if (attention_mask == 0).any() else None
    try:  # transformers 5.0 and later
        from transformers.masking_utils import create_bidirectional_mask
    except ImportError:
        from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask

        return _prepare_4d_attention_mask(attention_mask, inputs_embeds.dtype)
    return create_bidirectional_mask(config, inputs_embeds, attention_mask=attention_mask)
