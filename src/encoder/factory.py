"""Construct the backbone recorded in a checkpoint's resolved configuration."""

from src.encoder.reference_baselines import (
    AVCNN,
    CNNLSTMTransformer,
    CrossModalTransformer,
)
from src.encoder.sync_encoder import SyncEncoder

BACKBONES = {
    "synctrace": SyncEncoder,
    "av_cnn": AVCNN,
    "cnn_lstm_transformer": CNNLSTMTransformer,
    "cross_modal_transformer": CrossModalTransformer,
}


def build_encoder(model_config):
    name = model_config.get("backbone", "synctrace")
    if name not in BACKBONES:
        raise ValueError(f"unknown backbone {name!r}; expected one of {tuple(BACKBONES)}")
    options = {
        "embed_dim": model_config.get("embed_dim", 256),
        "stem_embed": model_config.get("stem_embed", 128),
        "num_mamba_blocks": model_config.get("num_mamba_blocks", 2),
        "d_state": model_config.get("d_state", 16),
        "keep_ratio": model_config.get("keep_ratio", 0.5),
        "frame_size": model_config.get("frame_size", 112),
    }
    if name != "synctrace":
        if options["stem_embed"] % 4:
            raise ValueError("baseline stem_embed must be divisible by four")
        options["num_frames"] = model_config.get("num_frames", 16)
    return BACKBONES[name](**options)
