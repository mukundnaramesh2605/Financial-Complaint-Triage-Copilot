"""Relief models: definitions, time-based validation, cutoff and saving."""

import json
import time
from collections.abc import Iterator

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import (
    MODEL_CARD_FILE, MODEL_FILE, RANDOM_STATE, REVIEW_CAPACITY,
)
from src.features import make_preprocessor

# Ordered from simplest to most complex. choose_model relies on this order.
MODEL_OPTIONS = {
    "LogReg, text only": {"text_only": True},
    "LogReg, no company": {"include_company": False},
    "LogReg, all features": {},
    "LightGBM, no company": {"include_company": False, "svd_components": 100},
    "LightGBM, all features": {"svd_components": 100},
}


def make_model(name: str) -> Pipeline:
    """Return an unfitted pipeline: preprocessor, then classifier.

    No class weights are used, so scores stay close to real probabilities.
    The cutoff handles the imbalance instead.
    """
    if name.startswith("LogReg"):
        classifier = LogisticRegression(
            max_iter=2000, random_state=RANDOM_STATE
        )
    else:
        # Imported here so the API never loads LightGBM unless it is used.
        from lightgbm import LGBMClassifier

        classifier = LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            min_child_samples=50, colsample_bytree=0.5,
            random_state=RANDOM_STATE, verbose=-1,
        )
    preprocessor = make_preprocessor(**MODEL_OPTIONS[name])
    return Pipeline([("prep", preprocessor), ("clf", classifier)])


def time_folds(
    dates: pd.Series, n_folds: int = 4, months: int = 4
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train, validation) row positions with an expanding window.

    Each fold trains on everything before its validation block. Blocks are
    whole calendar months and the last one ends with the latest month.
    """
    month = dates.dt.to_period("M")
    end = month.max() + 1
    for fold in range(n_folds, 0, -1):
        start = end - fold * months
        stop = start + months
        train = np.flatnonzero(month < start)
        valid = np.flatnonzero((month >= start) & (month < stop))
        yield train, valid


def top_share(
    scores: np.ndarray, share: float = REVIEW_CAPACITY
) -> np.ndarray:
    """Mark the highest-scoring share of rows, as reviewers would."""
    size = int(np.ceil(len(scores) * share))
    chosen = np.zeros(len(scores), dtype=bool)
    chosen[np.argsort(-scores, kind="stable")[:size]] = True
    return chosen


def score_flags(relief: np.ndarray, flagged: np.ndarray) -> dict:
    """Return precision, recall and F1 of the relief class."""
    found = int((relief[flagged] == 1).sum())
    precision = found / max(int(flagged.sum()), 1)
    recall = found / max(int(relief.sum()), 1)
    total = precision + recall
    f1 = 2 * precision * recall / total if total else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate(relief: np.ndarray, scores: np.ndarray) -> dict:
    """Return ranking metrics plus results for the top 20 percent."""
    relief = np.asarray(relief)
    flags = score_flags(relief, top_share(scores))
    return {
        "relief_rate": relief.mean(),
        "pr_auc": average_precision_score(relief, scores),
        "roc_auc": roc_auc_score(relief, scores),
        "f1_top20": flags["f1"],
        "recall_top20": flags["recall"],
        "precision_top20": flags["precision"],
    }


def cross_validate(
    name: str, features: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray]:
    """Validate one model over time.

    Returns one row of metrics per fold, and the scores of the last fold,
    which are used to set the cutoff.
    """
    rows = []
    folds = time_folds(features["date_received"])
    for fold, (train, valid) in enumerate(folds, start=1):
        fit_rows, check_rows = features.iloc[train], features.iloc[valid]
        started = time.perf_counter()
        model = make_model(name).fit(fit_rows, fit_rows["relief"])
        seconds = time.perf_counter() - started
        scores = model.predict_proba(check_rows)[:, 1]
        metrics = evaluate(check_rows["relief"].to_numpy(), scores)
        rows.append({
            "model": name, "fold": fold,
            "valid_from": f"{check_rows['date_received'].min():%Y-%m}",
            "valid_to": f"{check_rows['date_received'].max():%Y-%m}",
            "train_rows": len(fit_rows), "valid_rows": len(check_rows),
            **metrics, "fit_seconds": seconds,
        })
        print(f"{name} | fold {fold} | PR-AUC {metrics['pr_auc']:.3f} "
              f"| {seconds:.0f}s", flush=True)
    return pd.DataFrame(rows), scores


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Average every metric over folds, in simple-to-complex order."""
    metrics = [
        "relief_rate", "pr_auc", "roc_auc", "f1_top20", "recall_top20",
        "precision_top20", "fit_seconds",
    ]
    grouped = results.groupby("model")
    table = grouped[metrics].mean()
    table.insert(2, "pr_auc_std", grouped["pr_auc"].std())
    order = [name for name in MODEL_OPTIONS if name in table.index]
    return table.loc[order]


def choose_model(summary: pd.DataFrame, tolerance: float = 0.01) -> str:
    """Pick the simplest model within tolerance of the best PR-AUC."""
    good = summary["pr_auc"] >= summary["pr_auc"].max() - tolerance
    return summary.index[good][0]


def capacity_cutoff(scores: np.ndarray) -> float:
    """Return the score that the top 20 percent of complaints exceed."""
    return float(np.quantile(scores, 1 - REVIEW_CAPACITY))


def top_signals(model: Pipeline, size: int = 15) -> pd.DataFrame:
    """List the inputs that move the score most.

    Logistic Regression gives signed weights. LightGBM gives total gain,
    which has no direction.
    """
    names = model["prep"].get_feature_names_out()
    classifier = model["clf"]
    if isinstance(classifier, LogisticRegression):
        weights = pd.Series(classifier.coef_[0], index=names).sort_values()
        table = pd.concat([weights.tail(size)[::-1], weights.head(size)])
        return table.to_frame("weight")
    gain = classifier.booster_.feature_importance("gain")
    table = pd.Series(gain / gain.sum(), index=names)
    return table.nlargest(size).to_frame("share_of_gain")


def save_model(
    model: Pipeline, name: str, cutoff: float,
    features: pd.DataFrame, summary: pd.DataFrame,
) -> dict:
    """Save the pipeline and a readable card with its cutoff."""
    card = {
        "model": name,
        "target": "relief outcome, not complaint validity",
        "cutoff": cutoff,
        "review_capacity": REVIEW_CAPACITY,
        "train_rows": len(features),
        "train_from": f"{features['date_received'].min():%Y-%m-%d}",
        "train_to": f"{features['date_received'].max():%Y-%m-%d}",
        "cv_metrics": summary.loc[name].round(4).to_dict(),
        "scikit_learn": sklearn.__version__,
    }
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE, compress=3)
    MODEL_CARD_FILE.write_text(json.dumps(card, indent=2))
    return card


def load_model() -> tuple[Pipeline, dict]:
    """Load the saved pipeline and its card."""
    card = json.loads(MODEL_CARD_FILE.read_text())
    return joblib.load(MODEL_FILE), card
