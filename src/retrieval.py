"""Similar-case search: chunk, embed, index and look up past complaints."""

import json
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (
    CASES_FILE, CHUNK_OVERLAP, CHUNK_WORDS, EMBEDDER_DIR, EMBEDDING_MODEL,
    INDEX_CARD_FILE, INDEX_FILE, MIN_SIMILARITY, RANDOM_STATE, TOP_K,
    use_one_thread_on_mac,
)
from src.features import STOP_WORDS, clean_text

use_one_thread_on_mac()

import faiss  # noqa: E402  (must load after the thread setting)

CASE_COLUMNS = [
    "complaint_id", "date_received", "product", "issue", "sub_issue",
    "company", "relief", "narrative",
]


def strip_masks(text: str) -> str:
    """Remove XXXX masks but keep normal sentences for the embedder."""
    text = re.sub(r"X{2,}(?:/X{2,})*(?:/\d{2,4})?", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def split_chunks(
    text: str, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """Split text into overlapping word windows. Always returns one."""
    words = text.split()
    step = size - overlap
    last_start = max(len(words) - overlap, 1)
    return [
        " ".join(words[start:start + size])
        for start in range(0, last_start, step)
    ]


def load_encoder():
    """Load the embedder from models/, or download it once and keep it.

    A local copy lets the Docker containers run without internet.
    """
    from sentence_transformers import SentenceTransformer

    if EMBEDDER_DIR.exists():
        return SentenceTransformer(str(EMBEDDER_DIR))
    encoder = SentenceTransformer(EMBEDDING_MODEL)
    try:
        encoder.save(str(EMBEDDER_DIR))
    except OSError:
        pass  # Read-only folder: carry on with the downloaded copy.
    return encoder


def embed(encoder, texts: list[str]) -> np.ndarray:
    """Return one unit-length vector per text, averaged over its chunks."""
    chunks, owners = [], []
    for owner, text in enumerate(texts):
        pieces = split_chunks(strip_masks(text))
        chunks += pieces
        owners += [owner] * len(pieces)
    chunk_vectors = encoder.encode(
        chunks, batch_size=64, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )
    vectors = np.zeros((len(texts), chunk_vectors.shape[1]), dtype="float32")
    np.add.at(vectors, owners, chunk_vectors)
    faiss.normalize_L2(vectors)
    return vectors


def build_index(vectors: np.ndarray) -> faiss.Index:
    """Exact inner-product search. On unit vectors this is cosine."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def make_excerpt(text: str, words: int = 60) -> str:
    """Return the start of a narrative for display."""
    parts = re.sub(r"<?/?year>", " ", strip_masks(text)).split()
    return " ".join(parts[:words]) + (" ..." if len(parts) > words else "")


class SimilarCases:
    """Search past complaints by meaning."""

    def __init__(self, index: faiss.Index, cases: pd.DataFrame, encoder):
        if index.ntotal != len(cases):
            raise ValueError("Index and case table have different sizes")
        self.index = index
        self.cases = cases.reset_index(drop=True)
        self.encoder = encoder

    @classmethod
    def load(cls, encoder=None) -> "SimilarCases":
        """Load the saved index, case table and encoder."""
        return cls(
            faiss.read_index(str(INDEX_FILE)),
            pd.read_parquet(CASES_FILE),
            encoder or load_encoder(),
        )

    def save(self, card: dict) -> None:
        """Save the index, the case table and a short description."""
        INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(INDEX_FILE))
        self.cases.to_parquet(CASES_FILE, index=False)
        INDEX_CARD_FILE.write_text(json.dumps(card, indent=2))

    def nearest(
        self, texts: list[str], k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return similarities and row positions for each text."""
        return self.index.search(embed(self.encoder, texts), k)

    def search(
        self, text: str, k: int = TOP_K,
        min_similarity: float = MIN_SIMILARITY,
    ) -> list[dict]:
        """Return up to k similar cases, leaving out weak matches."""
        similarities, positions = self.nearest([text], k)
        results = []
        pairs = zip(similarities[0], positions[0], strict=True)
        for similarity, position in pairs:
            if position < 0 or similarity < min_similarity:
                continue
            case = self.cases.iloc[position]
            results.append({
                "ref": f"C{len(results) + 1}",
                "complaint_id": case["complaint_id"],
                "date_received": f"{case['date_received']:%Y-%m-%d}",
                "product": case["product"],
                "issue": case["issue"],
                "outcome": "Relief" if case["relief"] else "No relief",
                "similarity": round(float(similarity), 3),
                "excerpt": make_excerpt(case["narrative"]),
            })
        return results


class TfidfSearch:
    """Keyword search, used only to compare against embeddings."""

    def __init__(self, texts: pd.Series):
        self.vectorizer = TfidfVectorizer(
            stop_words=STOP_WORDS, ngram_range=(1, 2), min_df=5,
            max_features=100_000, sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform(texts.map(clean_text))

    def nearest(self, texts: list[str], k: int) -> np.ndarray:
        """Return the row positions of the k best matches per text."""
        queries = self.vectorizer.transform([clean_text(t) for t in texts])
        scores = (queries @ self.matrix.T).toarray()
        return np.argsort(-scores, axis=1, kind="stable")[:, :k]


def pick_queries(
    holdout: pd.DataFrame, size: int = 30, max_words: int = 200
) -> pd.DataFrame:
    """Pick hold-out queries spread evenly over product groups.

    Very short and very long complaints are left out so that every pair
    can be read in full. This limit must be stated in the report.
    """
    words = holdout["narrative"].str.split().str.len()
    pool = holdout[words.between(30, max_words)]
    pool = pool.sample(frac=1, random_state=RANDOM_STATE)
    turn = pool.groupby("product_group").cumcount()
    chosen = pool.assign(turn=turn).sort_values("turn", kind="stable")
    return chosen.head(size).drop(columns="turn").reset_index(drop=True)


def make_pool(
    queries: pd.DataFrame, cases: pd.DataFrame,
    systems: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Merge every system's results into one shuffled list to judge.

    A case found by two systems appears once. Rank columns record who
    found it, but the judging app hides them.
    """
    rows = {}
    for system, positions in systems.items():
        for query_row, found in enumerate(positions):
            for rank, position in enumerate(found, start=1):
                key = (query_row, int(position))
                rows.setdefault(key, {})[f"rank_{system}"] = rank
    records = []
    for (query_row, position), ranks in rows.items():
        query, case = queries.iloc[query_row], cases.iloc[position]
        records.append({
            "query_id": query["complaint_id"],
            "case_id": case["complaint_id"],
            "query_text": query["narrative"],
            "case_text": case["narrative"],
            "same_labels": all(
                query[c] == case[c] for c in ("product", "issue", "sub_issue")
            ),
            **{f"rank_{s}": ranks.get(f"rank_{s}") for s in systems},
        })
    pool = pd.DataFrame(records).sample(frac=1, random_state=RANDOM_STATE)
    order = {q: i for i, q in enumerate(queries["complaint_id"])}
    pool["query_number"] = pool["query_id"].map(order) + 1
    return pool.sort_values("query_number", kind="stable", ignore_index=True)
