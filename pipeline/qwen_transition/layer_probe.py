"""CPU-only diagnostic: compare the same visual and answer positions across 40 layers."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .example import TOKENS_PER_IMAGE


def positions(ids, scored):
    values, counts = np.unique(ids, return_counts=True)
    candidates = values[counts == 4 * TOKENS_PER_IMAGE]
    if len(candidates) != 1:
        raise ValueError("Expected exactly one four-view placeholder ID")
    vision = np.flatnonzero(ids == candidates[0]).reshape(4, TOKENS_PER_IMAGE)
    if not np.all(np.diff(vision, axis=1) == 1):
        raise ValueError("Expected one contiguous patch sequence per view")
    return np.unique(np.r_[0, vision[:, 0], vision[:, -1], scored])


class Trace:
    def __init__(self, path, probes):
        self.path = Path(path)
        self.probes = np.array(probes)
        self.rows = []

    def capture(self, before, after):
        self.rows.append((np.array(before, np.float32), np.array(after, np.float32)))

    def save(self):
        if len(self.rows) != 40:
            raise ValueError(
                f"Expected one complete 40-layer trace, got {len(self.rows)} calls"
            )
        before, after = map(np.stack, zip(*self.rows, strict=True))
        if before.shape != (40, len(self.probes), 2048) or after.shape != before.shape:
            raise ValueError("Unexpected decoder trace shape")
        # Reject a reordered or duplicate callback; compare adjacent residual streams.
        np.testing.assert_array_equal(after[:-1], before[1:])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.path, positions=self.probes, before=before, after=after
        )


@contextmanager
def hf_layers(model, trace):
    def hook(module, args, kwargs, output):
        inp = args[0] if args else kwargs["hidden_states"]
        val = output[0] if isinstance(output, tuple) else output
        trace.capture(
            inp[0, trace.probes].float().numpy(), val[0, trace.probes].float().numpy()
        )

    handles = [
        block.register_forward_hook(hook, with_kwargs=True)
        for block in model.model.language_model.layers
    ]
    try:
        yield
    finally:
        for h in handles:
            h.remove()
    trace.save()


@contextmanager
def jax_layers(trace):
    import jax
    from maxtext.models.qwen3_5 import Qwen3_5DecoderLayer

    if jax.default_backend() != "cpu" or jax.device_count() != 1:
        raise ValueError(
            "Activation tracing is a single-CPU diagnostic, not a production or TPU option"
        )
    original = Qwen3_5DecoderLayer.__call__

    def call(layer, inputs, *args, **kwargs):
        hidden = inputs[0] if isinstance(inputs, tuple) else inputs
        out = original(layer, inputs, *args, **kwargs)
        jax.debug.callback(
            trace.capture,
            hidden[0, trace.probes],
            out[0][0, trace.probes],
            ordered=True,
        )
        return out

    Qwen3_5DecoderLayer.__call__ = call
    try:
        yield
    finally:
        Qwen3_5DecoderLayer.__call__ = original
        jax.effects_barrier()
        if trace.rows:
            trace.save()
