"""Embed past complaints and build the FAISS index.

Only complaints from before the hold-out are indexed, so every hold-out
query is newer than every case it can find.

Usage: python scripts/build_index.py [--limit 30000]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import (  # noqa: E402
    CHUNK_OVERLAP, CHUNK_WORDS, CLEAN_FILE, EMBEDDING_MODEL,
)
from src.data import split_by_time  # noqa: E402
from src.retrieval import (  # noqa: E402
    CASE_COLUMNS, SimilarCases, build_index, embed, load_encoder,
)

BATCH = 2000


def main() -> None:
    """Embed in batches, print progress, then save the index."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit", type=int, help="index this many cases, spread over time"
    )
    limit = parser.parse_args().limit

    past, _ = split_by_time(pd.read_parquet(CLEAN_FILE))
    if limit and limit < len(past):
        past = past.iloc[np.linspace(0, len(past) - 1, limit).astype(int)]
    cases = past[CASE_COLUMNS].reset_index(drop=True)
    texts = cases["narrative"].tolist()

    encoder = load_encoder()
    print(f"Embedding {len(texts):,} complaints on {encoder.device}")
    started = time.perf_counter()
    parts = []
    for start in range(0, len(texts), BATCH):
        parts.append(embed(encoder, texts[start:start + BATCH]))
        done = min(start + BATCH, len(texts))
        spent = time.perf_counter() - started
        left = spent / done * (len(texts) - done) / 60
        print(f"  {done:,} done, about {left:.0f} min left", flush=True)
    minutes = (time.perf_counter() - started) / 60

    search = SimilarCases(build_index(np.vstack(parts)), cases, encoder)
    search.save({
        "embedding_model": EMBEDDING_MODEL,
        "cases": len(cases),
        "cases_from": f"{cases['date_received'].min():%Y-%m-%d}",
        "cases_to": f"{cases['date_received'].max():%Y-%m-%d}",
        "chunk_words": CHUNK_WORDS,
        "chunk_overlap": CHUNK_OVERLAP,
        "embedding_minutes": round(minutes, 1),
    })
    print(f"Saved an index of {len(cases):,} cases in {minutes:.1f} min")


if __name__ == "__main__":
    main()
