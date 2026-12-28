"""Started by test_model.py in a separate process. Must not load FAISS."""

import sys

from tests.test_model import check_train_save_and_load


def test_lightgbm(tmp_path, monkeypatch):
    assert "faiss" not in sys.modules
    check_train_save_and_load("LightGBM, all features", tmp_path, monkeypatch)
