"""Explicit architecture versions; never silently reinterpret an old checkpoint."""

from .brainnetcnn import BrainNetCNN
from .cnn import ConnectivityCNN, count_parameters


MODEL_SPECS = {
    "ConnectivityCNN_v1": {"constructor": ConnectivityCNN, "parameter_count": 16434,
                           "config_version": "cnn_v1"},
    "BrainNetCNN_small_v1": {"constructor": BrainNetCNN, "parameter_count": 24202,
                             "config_version": "brainnetcnn_small_v1"},
}


def build_model(name, model_config):
    if name not in MODEL_SPECS:
        raise ValueError(f"Unsupported model architecture: {name!r}")
    if not isinstance(model_config, dict) or set(model_config) != {"dropout"}:
        raise ValueError("Versioned model_config requires exactly dropout")
    spec = MODEL_SPECS[name]
    model = spec["constructor"](**model_config)
    if count_parameters(model) != spec["parameter_count"]:
        raise ValueError(f"Frozen {name} must have {spec['parameter_count']:,} trainable parameters")
    return model
