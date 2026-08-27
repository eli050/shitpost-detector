from dataclasses import FrozenInstanceError

import pytest

from shitpost_detector import Prediction


def test_prediction_exposes_result_fields() -> None:
    prediction = Prediction(score=0.91, is_shitpost=True, threshold=0.7)

    assert prediction.score == 0.91
    assert prediction.is_shitpost is True
    assert prediction.threshold == 0.7


def test_prediction_is_immutable() -> None:
    prediction = Prediction(score=0.2, is_shitpost=False, threshold=0.7)

    with pytest.raises(FrozenInstanceError):
        prediction.score = 0.9  # type: ignore[misc]
