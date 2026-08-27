"""Built-in model loading boundary."""

from typing import Protocol

from .exceptions import ModelNotAvailableError, UnsupportedLanguageError


class _LoadedModel(Protocol):
    def predict_score(self, text: str) -> float: ...


class ShitpostModel:
    """Load and reuse a built-in shitpost scoring model.

    Phase 1 defines the loading boundary but intentionally ships no trained
    model artifacts.
    """

    SUPPORTED_LANGUAGES = frozenset({"he"})

    def __init__(self, language: str = "he") -> None:
        """Load the built-in model associated with ``language``.

        Raises:
            UnsupportedLanguageError: If the language has no built-in model.
            ModelNotAvailableError: If its artifact is not packaged yet.
        """
        if language not in self.SUPPORTED_LANGUAGES:
            raise UnsupportedLanguageError(
                f"No built-in model is available for language {language!r}"
            )
        self.language = language
        self.model = self._load_model(language)

    def _load_model(self, language: str) -> _LoadedModel:
        raise ModelNotAvailableError(
            f"The built-in model for language {language!r} is not available yet"
        )

    def predict_score(self, text: str) -> float:
        """Return the built-in model's shitpost score for ``text``.

        The inference implementation will be added with a trained model in a
        later project phase.
        """
        return self.model.predict_score(text)
