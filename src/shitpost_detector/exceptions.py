"""Library-specific exceptions."""


class ModelNotAvailableError(RuntimeError):
    """Raised when a known built-in model has no packaged artifact yet."""


class UnsupportedLanguageError(ValueError):
    """Raised when no built-in model is defined for a language."""


class InvalidModelScoreError(ValueError):
    """Raised when a model returns a score outside the model contract."""
