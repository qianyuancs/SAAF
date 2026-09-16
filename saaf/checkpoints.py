"""Load released or original experiment checkpoints without changing state keys."""
from pathlib import Path
import inspect
import torch
from .models import TCLNameConditionedPseudoStudent, CaptionBlindStudent


def load_checkpoint(path):
    # Historical checkpoints contain configuration metadata, not only tensor weights.
    options = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = False
    return torch.load(Path(path), **options)


def state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must contain a state dictionary")
    return checkpoint.get("model", checkpoint.get("state_dict", checkpoint))


def load_detector(path, variant, device="cpu", class_map=None):
    if variant not in {"conditioned", "plain"}:
        raise ValueError("Explicit variant must be conditioned or plain")
    checkpoint = load_checkpoint(path)
    state = state_dict(checkpoint)
    features = state["source_emb.text_features"].float()
    known_variant = checkpoint.get("saaf_variant")
    if known_variant and known_variant != variant:
        raise ValueError(f"Checkpoint variant={known_variant}; requested {variant}")
    if class_map is not None:
        from .data import validate_class_map
        if validate_class_map(class_map) != features.shape[0]:
            raise ValueError("Class count does not match checkpoint")
        original_map = checkpoint.get("class_map", {}).get("class_to_id")
        if original_map is not None and original_map != class_map["class_to_id"]:
            raise ValueError("Class-name/ID mapping differs from checkpoint")
    base = state["enc1.net.0.weight"].shape[0]
    in_ch = state["enc1.net.0.weight"].shape[1]
    cond_dim = state["source_emb.projection.weight"].shape[0]
    if in_ch != 9:
        raise ValueError(f"Expected paper's nine-channel detector, got {in_ch}")
    cls = CaptionBlindStudent if variant == "plain" else TCLNameConditionedPseudoStudent
    model = cls(features, features.shape[0], in_ch=in_ch, base=base, cond_dim=cond_dim)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), checkpoint
