"""Light classifier: early impulsive signature to eventual class bucket.

Maps features available early in a rising event (hard rise rate, early hard mean
level, and early band hardness where a second hard band is available) to the
eventual B/C/M/X bucket. This is the "warn early whether a rising event is
heading for M or X" path.

Honesty note: a single archival day yields very few labelled events, so on this
data the classifier is a demonstrator, not a validated model. It exposes a clean
fit/predict interface, persists, and falls back to a transparent rule when there
are too few classes to fit. With more days it becomes a real model. scikit-learn
is used (CPU); torch is not available on this machine and is not needed here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_BUCKETS = ["B", "C", "M", "X"]
_BUCKET_ORDER = {b: i for i, b in enumerate(_BUCKETS)}


@dataclass
class EarlyClassifier:
    feature_names: list[str] = field(
        default_factory=lambda: ["early_hard_rise_rate", "early_hard_mean", "soft_amplitude"]
    )
    _model: object | None = None
    _fallback_threshold: float | None = None
    _classes: list[str] = field(default_factory=list)
    backend: str = "uninitialised"

    def fit(self, X: np.ndarray, y: list[str]) -> "EarlyClassifier":
        """Fit on a feature matrix X (n, d) and bucket labels y.

        Falls back to a monotone rule on the strongest feature if there are
        fewer than two distinct classes, which is the expected case on one day.
        """
        X = np.asarray(X, dtype=float)
        classes = sorted(set(y), key=lambda b: _BUCKET_ORDER.get(b, 99))
        self._classes = classes
        if len(classes) < 2 or X.shape[0] < 4:
            # not enough to train; use a transparent threshold on rise rate.
            self.backend = "rule"
            rise = X[:, 0] if X.size else np.array([0.0])
            self._fallback_threshold = float(np.median(rise)) if rise.size else 0.0
            return self
        try:
            from sklearn.ensemble import GradientBoostingClassifier

            model = GradientBoostingClassifier(random_state=0)
            model.fit(X, y)
            self._model = model
            self.backend = "gradient_boost"
        except Exception:
            from sklearn.linear_model import LogisticRegression

            model = LogisticRegression(max_iter=1000, multi_class="auto")
            model.fit(X, y)
            self._model = model
            self.backend = "logistic"
        return self

    def predict_bucket(self, x: np.ndarray) -> str:
        x = np.asarray(x, dtype=float).reshape(1, -1)
        if self._model is not None:
            return str(self._model.predict(x)[0])
        # fallback rule: higher early rise rate => higher bucket, coarse.
        rise = float(x[0, 0])
        if self._fallback_threshold is None:
            return "C"
        if rise >= 4 * self._fallback_threshold:
            return "M"
        if rise >= self._fallback_threshold:
            return "C"
        return "B"

    def predict_proba(self, x: np.ndarray) -> dict[str, float]:
        x = np.asarray(x, dtype=float).reshape(1, -1)
        if self._model is not None and hasattr(self._model, "predict_proba"):
            probs = self._model.predict_proba(x)[0]
            return {c: float(p) for c, p in zip(self._model.classes_, probs)}
        return {self.predict_bucket(x): 1.0}
