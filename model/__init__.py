"""AAI B2 Task 2: the version-1 connectivity CNN and training prototype."""

from .cnn import ConnectivityCNN, count_parameters
from .brainnetcnn import BrainNetCNN, EdgeToEdge
from .registry import build_model

__all__ = ["ConnectivityCNN", "BrainNetCNN", "EdgeToEdge", "build_model", "count_parameters"]
