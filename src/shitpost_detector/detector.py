"""User-facing shitpost detection API."""

from collections.abc import Iterable
from math import isfinite
from numbers import Real
from typing import Protocol

from .exceptions import InvalidModelScoreError
from .model import ShitpostModel
from .prediction import Prediction


class ScoreModel(Protocol):
    """Structural contract required by :class:`ShitpostDetector`."""

    def predict_score(self, text: str) -> float:
        """Return a shitpost score for text."""


class ShitpostDetector:
    """Validate text and turn model scores into shitpost predictions.

    When no custom model is supplied, the detector loads the built-in model
    for Hebrew, or for the explicitly selected language.
    """

    DEFAULT_LANGUAGE = "he"
    DEFAULT_THRESHOLD = 0.7

    def __init__(
        self,
        model: ScoreModel | None = None,
        *,
        language: str | None = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        """Create a detector using a built-in or custom scoring model.

        Args:
            model: A custom object exposing ``predict_score(text)``.
            language: Built-in model language. Defaults to Hebrew (``"he"``).
            threshold: Inclusive classification threshold from 0.0 to 1.0.

        Raises:
            ValueError: If language is combined with a custom model, or the
                threshold falls outside the accepted range.
            TypeError: If the threshold is not a real number.
        """
        self.threshold = self._validate_threshold(threshold)

        if model is None:
            self.model: ScoreModel = ShitpostModel(
                language=language or self.DEFAULT_LANGUAGE
            )
        else:
            if language is not None:
                raise ValueError(
                    "language cannot be specified when a custom model is provided"
                )
            self.model = model

    def predict(self, text: str) -> Prediction:
        """Return the score and threshold classification for one text."""
        validated_text = self._validate_text(text)
        score = self._validate_score(self.model.predict_score(validated_text))
        return Prediction(
            score=score,
            is_shitpost=score >= self.threshold,
            threshold=self.threshold,
        )

    def score(self, text: str) -> float:
        """Return only the shitpost score for one text."""
        return self.predict(text).score

    def is_shitpost(self, text: str) -> bool:
        """Return whether one text meets the configured threshold."""
        return self.predict(text).is_shitpost

    def predict_many(self, texts: Iterable[str]) -> list[Prediction]:
        """Return predictions for each text in iteration order."""
        return [self.predict(text) for text in texts]

    @staticmethod
    def _validate_text(text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text.strip():
            raise ValueError("text must not be empty or whitespace-only")
        return text

    @staticmethod
    def _validate_threshold(threshold: float) -> float:
        if isinstance(threshold, bool) or not isinstance(threshold, Real):
            raise TypeError("threshold must be a real number")
        validated_threshold = float(threshold)
        if not isfinite(validated_threshold) or not 0.0 <= validated_threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")
        return validated_threshold

    @staticmethod
    def _validate_score(score: float) -> float:
        if isinstance(score, bool) or not isinstance(score, Real):
            raise InvalidModelScoreError("model score must be a real number")
        validated_score = float(score)
        if not isfinite(validated_score) or not 0.0 <= validated_score <= 1.0:
            raise InvalidModelScoreError(
                "model score must be between 0.0 and 1.0"
            )
        return validated_score
