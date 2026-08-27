def test_primary_types_are_publicly_importable() -> None:
    from shitpost_detector import Prediction, ShitpostDetector, ShitpostModel

    assert Prediction.__name__ == "Prediction"
    assert ShitpostDetector.__name__ == "ShitpostDetector"
    assert ShitpostModel.__name__ == "ShitpostModel"
