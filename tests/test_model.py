import pytest

from shitpost_detector import (
    ModelNotAvailableError,
    ShitpostDetector,
    ShitpostModel,
    UnsupportedLanguageError,
)


class LoadedFakeModel:
    def __init__(self) -> None:
        self.received_texts: list[str] = []

    def predict_score(self, text: str) -> float:
        self.received_texts.append(text)
        return 0.6


class StubShitpostModel(ShitpostModel):
    load_count = 0
    loaded_model = LoadedFakeModel()

    def _load_model(self, language: str) -> LoadedFakeModel:
        self.load_count += 1
        return self.loaded_model


def test_default_detector_selects_hebrew(monkeypatch: pytest.MonkeyPatch) -> None:
    selected_languages: list[str] = []

    def unavailable_model(*, language: str) -> None:
        selected_languages.append(language)
        raise ModelNotAvailableError("not packaged")

    monkeypatch.setattr("shitpost_detector.detector.ShitpostModel", unavailable_model)

    with pytest.raises(ModelNotAvailableError):
        ShitpostDetector()

    assert selected_languages == ["he"]


def test_explicit_language_is_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    selected_languages: list[str] = []

    def unavailable_model(*, language: str) -> None:
        selected_languages.append(language)
        raise UnsupportedLanguageError(language)

    monkeypatch.setattr("shitpost_detector.detector.ShitpostModel", unavailable_model)

    with pytest.raises(UnsupportedLanguageError):
        ShitpostDetector(language="en")

    assert selected_languages == ["en"]


def test_default_builtin_model_is_not_available_in_phase_one() -> None:
    with pytest.raises(ModelNotAvailableError, match="not available yet"):
        ShitpostModel()


def test_unsupported_language_has_clear_error() -> None:
    with pytest.raises(
        UnsupportedLanguageError,
        match="No built-in model is available for language 'xx'",
    ):
        ShitpostModel(language="xx")


def test_loaded_model_is_reused_for_predictions() -> None:
    model = StubShitpostModel()

    first_score = model.predict_score("one")
    second_score = model.predict_score("two")

    assert model.load_count == 1
    assert first_score == second_score == 0.6
    assert model.loaded_model.received_texts[-2:] == ["one", "two"]
