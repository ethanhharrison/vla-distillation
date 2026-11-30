"""Verify that Adam first moments are nonzero in every component of the SFT model."""


def groups(path):
    k = path.lower()
    if "vision" in k:
        if "projector" in k or "merger" in k:
            return "vision_projector"
        if "patch_embed" in k:
            return "vision_patch"
        if "att" in k:
            return "vision_transformer"
        return None
    if "logits_dense" in k or "lm_head" in k:
        return "language_head"
    if "token_embedder" in k:
        return "language_embedding"
    if "routed_experts" in k:
        return "expert_router" if "/gate/" in k or "/router/" in k else "routed_experts"
    if "shared_expert" in k:
        return "shared_expert"
    if "local_layers" in k and "attention" in k:
        return "linear_attention"
    if "attention" in k and ("global_layer" in k or "global_attention" in k):
        return "full_attention"
    return None


def adam_groups(state):
    import jax
    import jax.numpy as jnp
    from flax import nnx

    state = state if isinstance(state, nnx.State) else nnx.state(state)
    leaves = jax.tree_util.tree_flatten_with_path(state.to_pure_dict())[0]
    chosen = {}
    for path, arr in leaves:
        names = "/".join(
            str(getattr(k, "key", getattr(k, "name", getattr(k, "idx", k))))
            for k in path
        )
        if (
            "/mu/" not in names
            or not hasattr(arr, "addressable_shards")
            or arr.ndim < 2
        ):
            continue
        g = groups(names)
        if g and g not in chosen:
            chosen[g] = (names, arr)
    answer = {}
    for g, (name, arr) in chosen.items():
        local = arr.addressable_shards[0].data
        loc = jax.jit(
            lambda x: jnp.max(
                jnp.abs(
                    x.reshape(-1)[
                        jnp.linspace(0, x.size - 1, min(x.size, 32768), dtype=jnp.int32)
                    ]
                )
            )
        )
        answer[g] = {"path": name, "local_sample_max": float(loc(local))}
    expect = {
        "vision_projector",
        "vision_patch",
        "vision_transformer",
        "language_head",
        "language_embedding",
        "expert_router",
        "routed_experts",
        "shared_expert",
        "linear_attention",
        "full_attention",
    }
    if chosen.keys() != expect:
        # Print paths, never weights, if upstream changed how optimizer state is named.
        paths = [str(k) for k, _ in leaves if "mu" in str(k)][:20]
        raise ValueError(
            f"Could not identify optimizer groups {expect - chosen.keys()}; examples: {paths}"
        )
    return answer
