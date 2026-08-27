from math import nan

import pytest

from shitpost_detector import InvalidModelScoreError, ShitpostDetector


class FakeModel:
    def __init__(self, score: float) -> None:
        self.score = score
        self.received_texts: list[str] = []

    def predict_score(self, text: str) -> float:
        self.received_texts.append(text)
        return self.score


def test_score_above_default_threshold_is_shitpost() -> None:
    result = ShitpostDetector(model=FakeModel(0.91)).predict("anything")

    assert result.score == 0.91
    assert result.is_shitpost is True
    assert result.threshold == 0.7


def test_score_below_threshold_is_not_shitpost() -> None:
    result = ShitpostDetector(model=FakeModel(0.69)).predict("anything")

    assert result.is_shitpost is False


def test_score_equal_to_threshold_is_shitpost() -> None:
    result = ShitpostDetector(model=FakeModel(0.7)).predict("anything")

    assert result.is_shitpost is True


def test_custom_threshold_is_used() -> None:
    result = ShitpostDetector(model=FakeModel(0.75), threshold=0.8).predict("text")

    assert result.is_shitpost is False
    assert result.threshold == 0.8


def test_custom_model_receives_original_text() -> None:
    model = FakeModel(0.5)

    ShitpostDetector(model=model).predict("  keep spacing  ")

    assert model.received_texts == ["  keep spacing  "]


def test_custom_model_and_language_are_ambiguous() -> None:
    with pytest.raises(
        ValueError,
        match="language cannot be specified when a custom model is provided",
    ):
        ShitpostDetector(model=FakeModel(0.5), language="en")


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_or_whitespace_text_is_rejected(text: str) -> None:
    detector = ShitpostDetector(model=FakeModel(0.5))

    with pytest.raises(ValueError, match="text must not be empty"):
        detector.predict(text)


@pytest.mark.parametrize("text", [None, 123, True])
def test_non_string_text_is_rejected(text: object) -> None:
    detector = ShitpostDetector(model=FakeModel(0.5))

    with pytest.raises(TypeError, match="text must be a string"):
        detector.predict(text)  # type: ignore[arg-type]


@pytest.mark.parametrize("threshold", [-0.01, 1.01, nan])
def test_out_of_range_threshold_is_rejected(threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold must be between"):
        ShitpostDetector(model=FakeModel(0.5), threshold=threshold)


@pytest.mark.parametrize("threshold", [None, "0.7", True])
def test_non_numeric_threshold_is_rejected(threshold: object) -> None:
    with pytest.raises(TypeError, match="threshold must be a real number"):
        ShitpostDetector(  # type: ignore[arg-type]
            model=FakeModel(0.5),
            threshold=threshold,
        )


@pytest.mark.parametrize("score", [-0.01, 1.01, nan])
def test_invalid_numeric_model_score_is_rejected(score: float) -> None:
    detector = ShitpostDetector(model=FakeModel(score))

    with pytest.raises(InvalidModelScoreError, match="model score must be between"):
        detector.predict("text")


@pytest.mark.parametrize("score", [None, "0.5", True])
def test_non_numeric_model_score_is_rejected(score: object) -> None:
    detector = ShitpostDetector(model=FakeModel(score))  # type: ignore[arg-type]

    with pytest.raises(InvalidModelScoreError, match="model score must be a real"):
        detector.predict("text")


def test_score_returns_only_score() -> None:
    assert ShitpostDetector(model=FakeModel(0.42)).score("text") == 0.42


def test_is_shitpost_returns_only_classification() -> None:
    assert ShitpostDetector(model=FakeModel(0.9)).is_shitpost("text") is True


def test_predict_many_preserves_order() -> None:
    model = FakeModel(0.8)
    detector = ShitpostDetector(model=model)

    results = detector.predict_many(["one", "two", "three"])

    assert [result.score for result in results] == [0.8, 0.8, 0.8]
    assert model.received_texts == ["one", "two", "three"]


def test_predict_many_accepts_an_iterable() -> None:
    detector = ShitpostDetector(model=FakeModel(0.2))

    results = detector.predict_many(text for text in ["one", "two"])

    assert len(results) == 2
