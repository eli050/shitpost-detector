"""Prediction result types."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Prediction:
    """Immutable result of scoring and classifying one text."""

    score: float
    is_shitpost: bool
    threshold: float
