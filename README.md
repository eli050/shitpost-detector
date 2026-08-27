# shitpost-detector

`shitpost-detector` is a Python library for assigning text a **shitpost score**
from `0.0` to `1.0` and classifying it with a configurable threshold.

The project is currently in Phase 1. Its public API and model boundary are
implemented, but no trained built-in model is packaged yet. Creating a default
detector therefore raises `ModelNotAvailableError` until a real Hebrew model is
integrated.

## Development

Requirements:

- Python 3.12 or newer
- [`uv`](https://docs.astral.sh/uv/)

Install the project and run its tests:

```bash
uv sync
uv run pytest
```

No model downloads, network calls, GPU, or machine-learning dependencies are
required.

## Usage

The intended default API is:

```python
from shitpost_detector import ShitpostDetector

detector = ShitpostDetector()
result = detector.predict("Due to budget cuts, Tuesday has been discontinued.")

print(result.score)
print(result.is_shitpost)
```

This will become operational after a trained Hebrew model is integrated. In
Phase 1, use a custom model that follows the small `predict_score` contract:

```python
from shitpost_detector import ShitpostDetector


class MyModel:
    def predict_score(self, text: str) -> float:
        return 0.91


detector = ShitpostDetector(model=MyModel(), threshold=0.7)

prediction = detector.predict("anything")
score = detector.score("anything")
classification = detector.is_shitpost("anything")
predictions = detector.predict_many(["one", "two"])
```

A model score must be finite and between `0.0` and `1.0`. Scores equal to the
threshold count as shitposts. The score is not described as a calibrated
probability.

## Public API

The package exports:

- `ShitpostDetector`: validates input, obtains scores, and classifies text
- `ShitpostModel`: owns future built-in model loading and inference
- `Prediction`: an immutable prediction result
- `ModelNotAvailableError`, `UnsupportedLanguageError`, and
  `InvalidModelScoreError`: library-specific failures

Hebrew (`he`) is the default built-in language. Additional languages can be
registered when their real model artifacts become available.
