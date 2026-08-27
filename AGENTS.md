# AGENTS.md

## Project

This repository contains `shitpost-detector`, a Python library for detecting how likely a piece of text is to be a shitpost.

The project is being developed in phases.

The current phase is **Phase 1: build the library architecture as if a trained model already exists**.

A real trained model does not exist yet.

Do not train, download, select, or integrate a real machine learning model during this phase.

The purpose of Phase 1 is to build the public Python library, its API, model-loading structure, prediction flow, validation, and tests so that a real trained model can be added later without redesigning the library.

---

## Main Design

The library has two main responsibilities:

```text
ShitpostModel
    ↓
ShitpostDetector
```

### `ShitpostModel`

`ShitpostModel` is responsible for:

* loading a built-in trained model
* keeping the loaded model in memory
* running raw model inference
* returning a shitpost score

It represents the model layer.

The actual ML implementation will be added later.

### `ShitpostDetector`

`ShitpostDetector` is the main user-facing class.

It is responsible for:

* choosing the built-in model when no custom model is provided
* accepting a custom model
* validating user input
* calling the model
* applying the shitpost threshold
* creating prediction results
* exposing convenience methods such as `score()`, `is_shitpost()`, and `predict_many()`

`ShitpostDetector` must not care how the model was trained, stored, or implemented.

From its perspective, a usable model already exists.

---

## Intended User Experience

The normal user should not need to manually load a model.

The simplest usage should be:

```python
from shitpost_detector import ShitpostDetector

detector = ShitpostDetector()

result = detector.predict(
    "Due to budget cuts, Tuesday has been discontinued."
)

print(result.score)
print(result.is_shitpost)
```

By default:

```python
ShitpostDetector()
```

should use the built-in Hebrew model.

Conceptually:

```text
ShitpostDetector()
        ↓
ShitpostModel(language="he")
        ↓
built-in Hebrew model
```

---

## Language Selection

The default language is Hebrew.

A user should be able to explicitly select another built-in language:

```python
detector = ShitpostDetector(language="en")
```

This should load the built-in English model when such a model becomes available.

Conceptually:

```text
ShitpostDetector(language="en")
        ↓
ShitpostModel(language="en")
        ↓
built-in English model
```

During Phase 1, real model files do not exist yet.

Do not create fake built-in model behavior.

The architecture should simply prepare for this behavior.

---

## Custom Models

Advanced users should be able to provide their own model:

```python
detector = ShitpostDetector(model=my_model)
```

When a custom model is provided:

* do not load a built-in model
* do not use the `language` argument
* assume the custom model is responsible for supporting whatever language it needs

This should be invalid:

```python
ShitpostDetector(
    model=my_model,
    language="en",
)
```

because specifying a language together with a custom model is ambiguous.

Raise a clear exception.

The constructor should conceptually behave like:

```python
class ShitpostDetector:
    def __init__(
        self,
        model=None,
        *,
        language=None,
        threshold=0.7,
    ):
        if model is None:
            selected_language = language or "he"
            self.model = ShitpostModel(language=selected_language)
        else:
            if language is not None:
                raise ValueError(
                    "language cannot be specified when a custom model is provided"
                )

            self.model = model
```

The exact implementation may differ if there is a cleaner design.

---

## Model Contract

Any model used by `ShitpostDetector` must expose:

```python
predict_score(text: str) -> float
```

Example:

```python
score = model.predict_score(text)
```

The returned score must be between:

```text
0.0 and 1.0
```

`ShitpostDetector` must not depend on a specific ML library.

It should only depend on the model's ability to return a score.

---

## `ShitpostModel`

The built-in model class should conceptually look like:

```python
class ShitpostModel:
    def __init__(self, language: str = "he"):
        self.language = language
        self.model = self._load_model(language)

    def _load_model(self, language: str):
        ...

    def predict_score(self, text: str) -> float:
        ...
```

The real `_load_model()` and `predict_score()` implementation will be added later.

Do not implement fake detection logic.

If no real model artifact is available during Phase 1, attempting to load the built-in model may raise a clear library-specific exception such as:

```python
ModelNotAvailableError
```

The model must eventually be loaded once and reused.

Do not design the library to reload the model on every prediction.

---

## Public API

The primary public class is:

```python
ShitpostDetector
```

The main method is:

```python
detector.predict(text)
```

Additional convenience methods should be supported:

```python
detector.score(text)

detector.is_shitpost(text)

detector.predict_many(texts)
```

### `predict`

Example:

```python
result = detector.predict(text)
```

Returns a `Prediction` object.

### `score`

Example:

```python
score = detector.score(text)
```

Returns only the model score.

### `is_shitpost`

Example:

```python
is_shitpost = detector.is_shitpost(text)
```

Returns a boolean based on the configured threshold.

### `predict_many`

Example:

```python
results = detector.predict_many([
    "Post one",
    "Post two",
    "Post three",
])
```

Returns predictions for multiple texts.

For Phase 1, this may internally call `predict()` repeatedly.

Do not prematurely implement batching optimizations.

---

## Prediction Result

Predictions should use a typed immutable object.

Prefer a frozen dataclass.

Example:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class Prediction:
    score: float
    is_shitpost: bool
    threshold: float
```

A prediction should contain at least:

* `score`
* `is_shitpost`
* `threshold`

Example representation:

```python
Prediction(
    score=0.91,
    is_shitpost=True,
    threshold=0.70,
)
```

---

## Score Meaning

The model returns a score between:

```text
0.0 and 1.0
```

For example:

```text
0.05 → very unlikely to be a shitpost
0.50 → uncertain
0.95 → very likely to be a shitpost
```

Do not describe the score as a statistically calibrated probability unless calibration is actually evaluated later.

For now, call it a:

```text
shitpost score
```

---

## Threshold

The detector should use a configurable threshold.

Default:

```python
threshold = 0.7
```

Example:

```python
detector = ShitpostDetector(threshold=0.8)
```

Classification rule:

```python
is_shitpost = score >= threshold
```

A score exactly equal to the threshold counts as a shitpost.

The threshold must be between:

```text
0.0 and 1.0
```

Invalid values must raise a clear exception.

---

## Input Validation

Text input must:

* be a string
* not be empty
* not contain only whitespace

Reject invalid inputs clearly.

Examples that should fail:

```python
detector.predict("")
detector.predict("   ")
detector.predict(None)
detector.predict(123)
```

Do not introduce an arbitrary maximum text length during Phase 1.

---

## Model Score Validation

The model is expected to return:

```text
0.0 <= score <= 1.0
```

If a model returns an invalid score such as:

```text
-0.2
1.5
NaN
```

the detector must fail clearly.

Do not silently clamp invalid scores.

---

## Unsupported Languages

When built-in models exist, requesting an unsupported language should raise a library-specific exception.

Example:

```python
ShitpostDetector(language="xx")
```

Conceptual error:

```text
UnsupportedLanguageError:
No built-in model is available for language 'xx'
```

Do not hard-code assumptions about the final number of supported languages.

---

## Suggested Project Structure

Use approximately:

```text
shitpost-detector/
├── AGENTS.md
├── README.md
├── pyproject.toml
├── src/
│   └── shitpost_detector/
│       ├── __init__.py
│       ├── detector.py
│       ├── model.py
│       ├── prediction.py
│       ├── exceptions.py
│       └── models/
└── tests/
    ├── test_detector.py
    ├── test_prediction.py
    └── test_model.py
```

The `models/` directory is reserved for future built-in model artifacts.

Do not add real model files during Phase 1.

---

## Module Responsibilities

### `detector.py`

Contains:

```python
ShitpostDetector
```

Responsibilities:

* constructor behavior
* default language behavior
* custom model handling
* input validation
* threshold validation
* score validation
* prediction creation
* convenience methods

It must not contain model-loading implementation details.

---

### `model.py`

Contains:

```python
ShitpostModel
```

Responsibilities:

* represent built-in models
* choose the model associated with a language
* load the model
* keep it loaded
* expose `predict_score()`

The real ML implementation will be added later.

---

### `prediction.py`

Contains:

```python
Prediction
```

Prefer:

```python
@dataclass(frozen=True)
```

---

### `exceptions.py`

Contains only useful library-specific exceptions.

Possible exceptions include:

```python
ModelNotAvailableError
UnsupportedLanguageError
InvalidModelScoreError
```

Do not create an unnecessarily large exception hierarchy.

---

### `__init__.py`

Expose the main public API.

Users should be able to write:

```python
from shitpost_detector import (
    Prediction,
    ShitpostDetector,
    ShitpostModel,
)
```

Users should not normally need imports such as:

```python
from shitpost_detector.detector import ShitpostDetector
```

---

## Testing Phase 1

Phase 1 tests should verify library behavior, not machine learning quality.

Since no real model exists yet, tests should use a very small deterministic fake model.

Example:

```python
class FakeModel:
    def __init__(self, score: float):
        self.score = score

    def predict_score(self, text: str) -> float:
        return self.score
```

Then:

```python
model = FakeModel(score=0.91)

detector = ShitpostDetector(model=model)

result = detector.predict("anything")

assert result.score == 0.91
assert result.is_shitpost is True
```

The fake model belongs in tests only.

Do not add fake prediction logic to production code.

---

## Required Tests

Tests should cover at least:

* score above threshold
* score below threshold
* score equal to threshold
* custom threshold
* default threshold
* custom model usage
* custom model together with language should fail
* empty text
* whitespace-only text
* non-string input
* invalid threshold below zero
* invalid threshold above one
* model returning score below zero
* model returning score above one
* model returning NaN
* `score()`
* `is_shitpost()`
* `predict_many()`
* public imports
* behavior when the default built-in model is not available yet

Tests must not:

* access the network
* download models
* call external APIs
* require GPU
* train models

---

## Tech Stack

Use:

* Python 3.12+
* `uv`
* `pytest`
* `src` layout
* standard library where possible

Do not add ML dependencies during Phase 1.

Specifically, do not add yet:

* PyTorch
* TensorFlow
* transformers
* sentence-transformers
* scikit-learn
* ONNX Runtime

Those decisions belong to the model-training phase.

---

## Packaging

Use:

```text
pyproject.toml
```

Distribution name:

```text
shitpost-detector
```

Python package name:

```text
shitpost_detector
```

The project should work with:

```bash
uv sync
```

Tests should run with:

```bash
uv run pytest
```

Do not publish to PyPI unless explicitly requested.

---

## Coding Style

Prefer simple Python.

Rules:

* use type hints for public APIs
* use docstrings for public classes and methods
* prefer dataclasses for simple data objects
* avoid unnecessary inheritance
* avoid unnecessary abstraction
* avoid async code unless needed
* avoid global mutable state
* avoid dependency injection frameworks
* avoid configuration frameworks
* avoid Pydantic unless a future requirement clearly justifies it
* keep methods focused
* keep public behavior easy to understand

Do not over-engineer for hypothetical future requirements.

---

## Model Independence

The most important architectural rule is:

`ShitpostDetector` must not care how the model works internally.

The future model may be:

```text
embeddings + logistic regression
```

or:

```text
fine-tuned transformer
```

or:

```text
ONNX model
```

or another approach.

That decision must not require redesigning the detector API.

The model layer should absorb ML implementation details.

---

## Future Model Storage

The library should be designed for built-in models to eventually be organized by language.

Conceptually:

```text
src/shitpost_detector/models/
├── he/
│   └── ...
├── en/
│   └── ...
└── ...
```

Do not decide the final model artifact format during Phase 1.

Do not create placeholder binary model files.

---

## Phase Plan

### Phase 1 — Current

Build the Python library architecture.

Includes:

* project structure
* public API
* `ShitpostDetector`
* `ShitpostModel`
* `Prediction`
* default language handling
* custom model support
* threshold handling
* validation
* tests
* minimal README

No real ML model.

---

### Phase 2 — Dataset Design

Later we will define:

* what counts as a shitpost
* what does not count as a shitpost
* ambiguous examples
* labeling rules
* dataset format
* train/validation/test split

Do not implement this during Phase 1.

---

### Phase 3 — Model Experiments

Later we will compare different approaches.

Possible examples:

```text
sentence embeddings + classifier
```

```text
fine-tuned text classifier
```

Other approaches may also be tested.

Do not choose one yet.

---

### Phase 4 — Model Integration

Once a model is selected:

* implement real `ShitpostModel` loading
* implement real `predict_score()`
* package or download model artifacts
* benchmark inference speed
* evaluate memory usage
* test model loading
* add supported languages

The public `ShitpostDetector` API should require little or no change.

---

## Phase 1 Definition of Done

Phase 1 is complete when:

1. The project installs using `uv`.
2. The package uses a `src` layout.
3. `ShitpostDetector` exists.
4. `ShitpostModel` exists.
5. `Prediction` exists.
6. A custom model can be injected.
7. The default language behavior is defined.
8. Threshold behavior works.
9. Input validation works.
10. Model score validation works.
11. Convenience methods work.
12. Tests use fake models rather than real ML.
13. No ML dependency is installed.
14. No network access is needed.
15. All tests pass with:

```bash
uv run pytest
```

---

## Codex Instructions

Before modifying the repository:

1. Read this entire `AGENTS.md`.
2. Inspect the existing repository.
3. Do not assume the repository is empty.
4. Preserve useful existing configuration.
5. Keep the change focused on the requested task.

After making changes:

1. Run relevant tests.
2. Run:

```bash
uv run pytest
```

when possible.

3. Summarize what changed.
4. Report which tests or commands were run.
5. Mention unresolved issues or assumptions.

Do not silently expand the scope.

During Phase 1, if a task appears to require:

* choosing an ML framework
* downloading a model
* training a model
* creating a dataset
* integrating Bluesky
* calling an external LLM

do not implement that part unless explicitly requested.

Keep the library architecture ready for those future phases instead.
