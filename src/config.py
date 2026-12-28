"""Shared paths and constants, so every notebook and service agrees."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# An absolute DATA_PATH (as in Docker) replaces the project root here.
DATA_DIR = PROJECT_ROOT / os.getenv("DATA_PATH", "data")
MODEL_DIR = PROJECT_ROOT / os.getenv("MODEL_PATH", "models")

RAW_FILE = DATA_DIR / "complaints_recent.csv"
CLEAN_FILE = DATA_DIR / "complaints_clean.parquet"

RANDOM_STATE = 42
HOLDOUT_FRACTION = 0.20   # latest 20 percent of time
REVIEW_CAPACITY = 0.20    # reviewers can examine the top 20 percent
MAX_PRODUCT_SHARE = 0.30
MIN_WORDS = 5
