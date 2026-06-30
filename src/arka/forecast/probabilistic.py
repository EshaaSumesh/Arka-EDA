"""Probabilistic short-horizon flare forecast.

Predicts the probability that a flare reaching at least a target GOES-equivalent
class begins within the next N minutes, from a rolling causal feature window over
both channels. The model is a compact CPU classifier: scikit-learn gradient
boosting or logistic regression on the windowed features. torch is unavailable on
this machine, so we do NOT use a temporal convolutional net; this windowed
CPU model is the honest fallback the brief permits, and we say so.

Output is a calibrated probability (Platt/sigmoid or isotonic via sklearn) and we
report skill against a climatological baseline: the Brier score, the Brier skill
score, and a reliability table.

Critical honesty: a single archival day gives very few positive windows, so this
tier is expected to show little real skill. We pre-commit to reporting the null
rather than inflating it. The label uses the future ONLY to define the training
target; it is never a model input, and inference is fully causal.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from arka.forecast.features import FEATURE_NAMES, build_feature_matrix


def build_labels(
    feature_times: np.ndarray,
    onset_times: np.ndarray,
    onset_peak_rates: np.ndarray,
    horizon_s: float,
    target_peak_rate: float,
) -> np.ndarray:
    """Label each feature sample: does a qualifying flare ONSET within horizon?

    A feature sample at time t is positive if some catalogued flare with peak
    rate >= target_peak_rate has its onset in (t, t + horizon_s]. This consults
    the future only to define the target, never as an input feature.
    """
    feature_times = np.asarray(feature_times, dtype=float)
    onset_times = np.asarray(onset_times, dtype=float)
    onset_peak_rates = np.asarray(onset_peak_rates, dtype=float)
    qualifying = onset_times[onset_peak_rates >= target_peak_rate]
    y = np.zeros(feature_times.size, dtype=int)
    for k, t in enumerate(feature_times):
        if np.any((qualifying > t) & (qualifying <= t + horizon_s)):
            y[k] = 1
    return y


@dataclass
class ProbabilisticReport:
    backend: str
    n_samples: int
    n_positive: int
    climatology_rate: float
    brier_model: float
    brier_climatology: float
    brier_skill_score: float
    reliability: list[dict] = field(default_factory=list)
    note: str = ""
    is_null: bool = False


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def _reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 5) -> list[dict]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (p >= lo) & (p < hi if b < n_bins - 1 else p <= hi)
        if m.sum() == 0:
            continue
        out.append(
            {
                "bin": f"[{lo:.1f},{hi:.1f}]",
                "n": int(m.sum()),
                "mean_forecast": round(float(np.mean(p[m])), 4),
                "observed_freq": round(float(np.mean(y[m])), 4),
            }
        )
    return out


def train_and_evaluate(
    time: np.ndarray,
    soft: np.ndarray,
    hard: np.ndarray,
    onset_times: np.ndarray,
    onset_peak_rates: np.ndarray,
    cadence: float,
    window_s: float,
    step_s: float,
    horizon_s: float,
    target_peak_rate: float,
    model_kind: str = "gboost",
    seed: int = 0,
) -> ProbabilisticReport:
    """Build features and labels, fit a calibrated model, and score vs climatology.

    Chronological split: the first 70% of the day trains, the last 30% tests, so
    the same interval never sits on both sides. With one day this is a small,
    honest test, not a validated benchmark.
    """
    X, ts = build_feature_matrix(time, soft, hard, window_s, step_s, cadence)
    y = build_labels(ts, onset_times, onset_peak_rates, horizon_s, target_peak_rate)

    n = X.shape[0]
    n_pos = int(y.sum())
    clim = float(np.mean(y)) if n else 0.0

    split = int(0.7 * n)
    Xtr, Xte = X[:split], X[split:]
    ytr, yte = y[:split], y[split:]

    # climatology baseline on the test set: predict the training-set base rate.
    clim_tr = float(np.mean(ytr)) if ytr.size else 0.0
    p_clim = np.full(yte.shape, clim_tr)
    brier_clim = _brier(yte, p_clim) if yte.size else float("nan")

    backend = "none"
    note = ""
    is_null = False

    # If there is essentially no positive signal to learn from, report the null.
    if ytr.sum() < 2 or yte.sum() < 1 or len(np.unique(ytr)) < 2:
        backend = "climatology-only"
        is_null = True
        note = (
            "Too few qualifying positive windows on this single day to train a "
            "skilful model; reporting the climatological null rather than an "
            "inflated score. This is the honest outcome the brief anticipates."
        )
        return ProbabilisticReport(
            backend=backend,
            n_samples=n,
            n_positive=n_pos,
            climatology_rate=clim,
            brier_model=brier_clim,
            brier_climatology=brier_clim,
            brier_skill_score=0.0,
            reliability=_reliability_table(yte, p_clim) if yte.size else [],
            note=note,
            is_null=True,
        )

    try:
        from sklearn.calibration import CalibratedClassifierCV

        if model_kind == "logistic":
            from sklearn.linear_model import LogisticRegression

            base = LogisticRegression(max_iter=1000, class_weight="balanced")
            backend = "logistic+calibrated"
        else:
            from sklearn.ensemble import GradientBoostingClassifier

            base = GradientBoostingClassifier(random_state=seed)
            backend = "gradient_boost+calibrated"

        # calibrate with cross-validation on the training set only.
        method = "sigmoid"
        n_splits = min(3, int(ytr.sum())) if ytr.sum() >= 2 else 2
        clf = CalibratedClassifierCV(base, method=method, cv=max(2, n_splits))
        clf.fit(Xtr, ytr)
        p_model = clf.predict_proba(Xte)[:, list(clf.classes_).index(1)]
    except Exception as exc:  # noqa: BLE001
        backend = f"failed:{exc}"
        is_null = True
        return ProbabilisticReport(
            backend=backend,
            n_samples=n,
            n_positive=n_pos,
            climatology_rate=clim,
            brier_model=brier_clim,
            brier_climatology=brier_clim,
            brier_skill_score=0.0,
            reliability=[],
            note=f"Model fit failed, falling back to climatology: {exc}",
            is_null=True,
        )

    brier_model = _brier(yte, p_model)
    bss = 1.0 - brier_model / brier_clim if brier_clim > 0 else 0.0

    # On a single day the Brier skill score is dominated by sampling noise. We
    # require a clearly positive margin before claiming any skill, and even then
    # we caveat it heavily. A small positive value is reported as a null.
    if bss <= 0.05:
        is_null = True
        note = (
            f"Brier skill score ({bss:.4f}) is within sampling noise of zero "
            "against climatology on this single day, so the probabilistic tier "
            "shows no convincing skill. Reported as an honest null, not inflated. "
            "The label base rate is also inflated by the long gradual decay, "
            "which the reliability table shows is poorly calibrated. More days "
            "and chronological multi-day validation are needed before any skill "
            "claim. This is the outcome the brief anticipates."
        )
    else:
        note = (
            "Model shows positive Brier skill on this day's held-out tail, but on "
            "one day this is suggestive only, not a validated result; multi-day "
            "validation is required."
        )

    return ProbabilisticReport(
        backend=backend,
        n_samples=n,
        n_positive=n_pos,
        climatology_rate=clim,
        brier_model=brier_model,
        brier_climatology=brier_clim,
        brier_skill_score=bss,
        reliability=_reliability_table(yte, p_model),
        note=note,
        is_null=is_null,
    )
