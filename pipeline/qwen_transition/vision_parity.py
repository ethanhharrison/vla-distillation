"""Match the released HF vision merger and positional dtype in the Qwen3.5 tower."""

from contextlib import ExitStack, contextmanager

RELEASED_PROFILE = "merger-position"
COMPUTE_PROBE = "merger-position-config-dtype"
PROFILES = ("native", "merger", "position", RELEASED_PROFILE, COMPUTE_PROBE)


def profile_id(name):
    if name not in PROFILES:
        raise ValueError(f"Unknown Qwen vision profile: {name}")
    return f"q36-{name}-v1"


@contextmanager
def _local_method(cls, name, impl):
    inherited = name not in vars(cls)
    original = getattr(cls, name)
    setattr(cls, name, impl)
    try:
        yield
    finally:
        if inherited:
            delattr(cls, name)
        else:
            setattr(cls, name, original)


def merged_patches(merger, x):
    from jax.nn import gelu

    b, n, d = x.shape
    group = merger.config.spatial_merge_size_for_vit**2
    if d != merger.config.hidden_size_for_vit or n % group:
        raise ValueError("Invalid vision group for released patch merger")
    shape = (b, n // group, group * d)
    if merger.use_postshuffle_norm:
        h = merger.ln_q(x.reshape(shape))
    else:
        h = merger.ln_q(x).reshape(shape)
    # HF uses exact GELU here, unlike the tanh GELU in each ViT block.
    return merger.mlp_2(gelu(merger.mlp_0(h), approximate=False))


@contextmanager
def vision_profile(name):
    profile_id(name)
    if name == "native":
        yield
        return

    from maxtext.models.qwen3_5_vision import (
        Qwen3_5MoeVisionEncoder,
        Qwen3_5MoeVisionProjector,
    )

    native_init = Qwen3_5MoeVisionEncoder.__init__
    native_projector_init = Qwen3_5MoeVisionProjector.__init__

    def configure_position(self, config, **kwargs):
        native_init(self, config, **kwargs)
        # Match HF's cast to the vision compute dtype after interpolation.
        self.pos_embed_interpolate.fprop_dtype = config.dtype_mm
        if name == COMPUTE_PROBE:
            if self.deep_idx:
                raise ValueError("The pinned Qwen model has no deepstack mergers")
            self.patch_embed.proj.dtype = config.dtype_mm
            for index in range(self.depth):
                block = getattr(self, f"blocks_{index}")
                for module in (block.ln1, block.ln2, block.mlp, block.mlp_out):
                    module.dtype = config.dtype_mm

    def configure_projector(self, config, **kwargs):
        native_projector_init(self, config, **kwargs)
        for module in (self.merger.ln_q, self.merger.mlp_0, self.merger.mlp_2):
            module.dtype = config.dtype_mm

    def project(self, hidden_states):
        return merged_patches(self.merger, hidden_states)

    with ExitStack() as stack:
        if "position" in name:
            stack.enter_context(
                _local_method(Qwen3_5MoeVisionEncoder, "__init__", configure_position)
            )
        if "merger" in name:
            stack.enter_context(
                _local_method(Qwen3_5MoeVisionProjector, "__call__", project)
            )
        if name == COMPUTE_PROBE:
            stack.enter_context(
                _local_method(
                    Qwen3_5MoeVisionProjector, "__init__", configure_projector
                )
            )
        yield
