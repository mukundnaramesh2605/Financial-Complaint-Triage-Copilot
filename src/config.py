"""Shared paths and constants, so every notebook and service agrees."""

import os
import platform
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# An absolute DATA_PATH (as in Docker) replaces the project root here.
DATA_DIR = PROJECT_ROOT / os.getenv("DATA_PATH", "data")
MODEL_DIR = PROJECT_ROOT / os.getenv("MODEL_PATH", "models")

RAW_FILE = DATA_DIR / "complaints_recent.csv"
CLEAN_FILE = DATA_DIR / "complaints_clean.parquet"
FEATURE_FILE = DATA_DIR / "complaints_features.parquet"

RANDOM_STATE = 42
HOLDOUT_FRACTION = 0.20   # latest 20 percent of time
REVIEW_CAPACITY = 0.20    # reviewers can examine the top 20 percent
MAX_PRODUCT_SHARE = 0.30
MIN_WORDS = 5

REPORT_DIR = PROJECT_ROOT / "reports"
CV_RESULTS_FILE = REPORT_DIR / "cv_results.csv"
MODEL_FILE = MODEL_DIR / "relief_model.joblib"
MODEL_CARD_FILE = MODEL_DIR / "model_card.json"
HOLDOUT_RESULTS_FILE = REPORT_DIR / "holdout_metrics.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_WORDS = 180
CHUNK_OVERLAP = 30
TOP_K = 3
MIN_SIMILARITY = 0.50     # provisional, reviewed after judging results
INDEX_FILE = MODEL_DIR / "cases.faiss"
CASES_FILE = MODEL_DIR / "cases.parquet"
INDEX_CARD_FILE = MODEL_DIR / "index_card.json"
POOL_FILE = DATA_DIR / "retrieval_pool.parquet"
JUDGMENTS_FILE = REPORT_DIR / "judgments.csv"
RETRIEVAL_RESULTS_FILE = REPORT_DIR / "retrieval_metrics.json"
FAILURES_FILE = REPORT_DIR / "retrieval_failures.csv"


def use_one_thread_on_mac() -> None:
    """Stop torch and FAISS locking each other up. Call before importing."""
    if platform.system() == "Darwin":
        os.environ["OMP_NUM_THREADS"] = "1"
