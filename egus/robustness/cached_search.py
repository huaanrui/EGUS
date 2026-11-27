"""Batched, causal last-token steering search using a frozen prompt prefix.

Candidate predictions are accelerated with a prefix attention cache. The
final edit is always evaluated with the ordinary full-prompt forward path.
"""

import copy
import time

import numpy as np
import torch

from egus.policies import render


def selected_cache(cache, indices, edit_layer):
    """Clone the suffix cache's per-example tensors, preserving the prefix."""
    out = copy.copy(cache)
    out.layers = list(cache.layers)
    for i, old in enumerate(cache.layers):
        if i <= edit_layer:
            continue
        layer = copy.copy(old)
        for name in ("keys", "values"):
            value = getattr(old, name, None)
            if isinstance(value, torch.Tensor):
                setattr(layer, name, value.index_select(0, indices))
        for name in ("conv_states", "recurrent_states"):
            old_states = getattr(old, name, None)
            if old_states is not None:
                setattr(
                    layer,
                    name,
                    {
                        k: value.index_select(0, indices)
                        if isinstance(value, torch.Tensor)
                        else value
                        for k, value in old_states.items()
                    },
                )
        for name in (
            "is_conv_states_initialized",
            "is_recurrent_states_initialized",
            "has_previous_state",
            "conv_kernel_size",
        ):
            value = getattr(old, name, None)
            if isinstance(value, dict):
                setattr(layer, name, dict(value))
        out.layers[i] = layer
    return out


class PrefixBatch:
    """Cache a validation batch's tokens prior to the final prompt token."""

    def __init__(self, engine, rows, features=None):
        self.engine = engine
        self.rows = rows
        if features is None:
            self.base, self.features = engine.forward(rows, capture=True)
        else:
            self.features = features
        enc = engine.tokenizer([render(r) for r in rows], padding=True, return_tensors="pt")
        self.tokens = enc.input_ids.to("cuda")
        self.attention = enc.attention_mask.to("cuda")
        self.position = (self.attention.cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            result = engine.model(
                input_ids=self.tokens[:, :-1],
                attention_mask=self.attention[:, :-1],
                position_ids=self.position[:, :-1],
                use_cache=True,
                logits_to_keep=1,
            )
        self.cache = result.past_key_values

    @torch.inference_mode()
    def predict(self, layer, indices, delta):
        engine = self.engine
        ids = torch.as_tensor(indices, device="cuda", dtype=torch.long)
        if not len(ids):
            return np.empty((0, 4), dtype=np.float32)
        states = torch.as_tensor(
            np.asarray(self.features[layer, indices], dtype=np.float64) + delta,
            device="cuda",
            dtype=torch.float16,
        ).unsqueeze(1)
        cache = selected_cache(self.cache, ids, layer)
        # Earlier tokens are causally unaffected by a last-position edit;
        # the frozen last-token state is the exact starting point.
        originals = [module.forward for module in engine.layers[: layer + 1]]

        def passthrough(hidden_states, *args, **kwargs):
            return hidden_states

        def intervention(hidden_states, *args, **kwargs):
            return states

        try:
            for block in engine.layers[:layer]:
                block.forward = passthrough
            engine.layers[layer].forward = intervention
            result = engine.model(
                input_ids=self.tokens[ids, -1:],
                attention_mask=self.attention[ids],
                position_ids=self.position[ids, -1:],
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            scores = result.logits[:, -1, engine.ids].float().cpu().numpy()
            scores[:, 3] = -1e9
            assert np.isfinite(scores).all()
            return scores
        finally:
            for block, forward in zip(engine.layers[: layer + 1], originals):
                block.forward = forward


def check(engine, rows, directions, layers, alphas):
    """Compare cached candidates with complete forward passes on the same rows."""
    base, features = engine.forward(rows, capture=True)
    prefix = PrefixBatch(engine, rows, features)
    indices = np.arange(len(rows))
    results = []
    for layer in layers:
        for alpha in alphas:
            vector = directions[layer]
            delta = np.repeat((alpha * vector)[None, :], len(indices), axis=0)
            exact = engine.forward(rows, layer, alpha, vector)[0]
            start = time.monotonic()
            accelerated = prefix.predict(layer, indices, delta)
            results.append(
                {
                    "layer": layer,
                    "alpha": alpha,
                    "mismatches": int(np.sum(exact.argmax(1) != accelerated.argmax(1))),
                    "max_logit_delta": float(np.abs(exact[:, :3] - accelerated[:, :3]).max()),
                    "seconds": time.monotonic() - start,
                }
            )
    return results
