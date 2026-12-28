"""Checks for time folds, metrics, model choice, cutoff and saving."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import model as m
from src.config import PROJECT_ROOT
from src.features import build_features


def make_training_data(rows: int = 900) -> pd.DataFrame:
    """Build made-up complaints where fee disputes often win relief."""
    rng = np.random.default_rng(42)
    fee = rng.random(rows) < 0.4
    texts = np.where(
        fee, "they charged a late fee on my card and refused",
        "my mortgage payment was lost by the servicer",
    )
    noise = rng.integers(0, 30, rows)
    complaints = pd.DataFrame({
        "narrative": [
            f"{t} case word{chr(97 + n % 26)}"
            for t, n in zip(texts, noise, strict=True)
        ],
        "date_received": pd.date_range("2022-11-01", "2025-08-31", rows),
        "product": np.where(fee, "Credit card", "Mortgage"),
        "issue": np.where(fee, "Fees or interest", "Payment"),
        "company": [f"Company {n}" for n in noise],
        "tags": "None",
    })
    features = build_features(complaints)
    features["date_received"] = complaints["date_received"].dt.normalize()
    chance = np.where(fee, 0.6, 0.1)
    features["relief"] = (rng.random(rows) < chance).astype(int)
    return features


def test_folds_never_train_on_the_future():
    dates = make_training_data()["date_received"]
    folds = list(m.time_folds(dates))
    assert len(folds) == 4
    sizes = [len(train) for train, _ in folds]
    assert sizes == sorted(sizes) and sizes[0] < sizes[-1]
    for train, valid in folds:
        assert dates.iloc[train].max() < dates.iloc[valid].min()
    assert dates.iloc[folds[-1][1]].max() == dates.max()


def test_top_share_and_flag_scores():
    scores = np.array([0.9, 0.1, 0.8, 0.2, 0.3])
    relief = np.array([1, 0, 1, 0, 0])
    flagged = m.top_share(scores, 0.4)
    assert flagged.tolist() == [True, False, True, False, False]
    assert m.score_flags(relief, flagged) == {
        "precision": 1.0, "recall": 1.0, "f1": 1.0,
    }


def test_cutoff_leaves_twenty_percent_above():
    scores = np.linspace(0, 1, 101)
    cutoff = m.capacity_cutoff(scores)
    assert cutoff == pytest.approx(0.8)


def test_simpler_model_wins_a_near_tie():
    names = list(m.MODEL_OPTIONS)
    near = pd.DataFrame({"pr_auc": [0.2, 0.3, 0.395, 0.39, 0.40]}, names)
    clear = pd.DataFrame({"pr_auc": [0.2, 0.3, 0.35, 0.36, 0.40]}, names)
    assert m.choose_model(near) == "LogReg, all features"
    assert m.choose_model(clear) == "LightGBM, all features"


def check_train_save_and_load(name, tmp_path, monkeypatch):
    """Validate, fit, save and reload one model."""
    monkeypatch.setattr(m, "MODEL_FILE", tmp_path / "model.joblib")
    monkeypatch.setattr(m, "MODEL_CARD_FILE", tmp_path / "card.json")
    monkeypatch.setitem(
        m.MODEL_OPTIONS, "LightGBM, all features", {"svd_components": 5}
    )
    data = make_training_data()
    results, last_scores = m.cross_validate(name, data)
    summary = m.summarise(results)
    assert summary.loc[name, "pr_auc"] > summary.loc[name, "relief_rate"]

    fitted = m.make_model(name).fit(data, data["relief"])
    m.save_model(
        fitted, name, m.capacity_cutoff(last_scores), data, summary
    )
    loaded, card = m.load_model()
    np.testing.assert_allclose(
        loaded.predict_proba(data.head(5)), fitted.predict_proba(data.head(5))
    )
    assert 0 < card["cutoff"] < 1
    assert len(m.top_signals(fitted)) > 0


def test_logistic_regression(tmp_path, monkeypatch):
    check_train_save_and_load("LogReg, all features", tmp_path, monkeypatch)


def test_lightgbm_in_its_own_process():
    """LightGBM crashes on a Mac if FAISS is already loaded, so split it."""
    script = Path(__file__).with_name("lightgbm_isolated.py")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(script)],
        capture_output=True, text=True, timeout=120, check=False,
        cwd=PROJECT_ROOT,
    )
    assert result.returncode == 0, result.stdout + result.stderr
