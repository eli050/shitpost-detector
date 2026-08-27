"""Public API for the shitpost detector library."""

from .detector import ShitpostDetector
from .exceptions import (
    InvalidModelScoreError,
    ModelNotAvailableError,
    UnsupportedLanguageError,
)
from .model import ShitpostModel
from .prediction import Prediction

__all__ = [
    "InvalidModelScoreError",
    "ModelNotAvailableError",
    "Prediction",
    "ShitpostDetector",
    "ShitpostModel",
    "UnsupportedLanguageError",
]
