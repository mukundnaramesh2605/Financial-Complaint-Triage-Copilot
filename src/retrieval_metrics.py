"""Score search results against the human judgments."""

import pandas as pd

CUTOFFS = (1, 3, 5)


def load_judged_pool(
    pool: pd.DataFrame, judgments: pd.DataFrame
) -> pd.DataFrame:
    """Add judgments to the pool. Keep only fully judged queries."""
    judged = pool.merge(
        judgments[["query_id", "case_id", "relevant"]],
        on=["query_id", "case_id"], how="left", validate="one_to_one",
    )
    complete = judged.groupby("query_id")["relevant"].transform("count")
    size = judged.groupby("query_id")["relevant"].transform("size")
    judged = judged[complete == size].copy()
    judged["relevant"] = judged["relevant"].astype(int)
    return judged.reset_index(drop=True)


def score_query(
    ranks: pd.Series, relevant: pd.Series
) -> dict[str, float | None]:
    """Score one query. Ranks are empty for cases this system missed.

    Recall is relative to the judged pool. It is undefined when no case
    in the pool was relevant.
    """
    hits = sorted(ranks[ranks.notna() & (relevant == 1)])
    in_pool = int(relevant.sum())
    result = {"mrr": 1 / hits[0] if hits else 0.0}
    for k in CUTOFFS:
        found = sum(rank <= k for rank in hits)
        result[f"precision@{k}"] = found / k
        result[f"hit_rate@{k}"] = float(found > 0)
        result[f"recall@{k}"] = found / in_pool if in_pool else None
    return result


def score_system(
    judged: pd.DataFrame, system: str, label: str = "relevant"
) -> pd.DataFrame:
    """Return one row of metrics per query for a search system."""
    rows = {
        query: score_query(part[f"rank_{system}"], part[label])
        for query, part in judged.groupby("query_id", sort=False)
    }
    return pd.DataFrame(rows).T.astype(float)


def compare_systems(
    judged: pd.DataFrame, systems: list[str], label: str = "relevant"
) -> pd.DataFrame:
    """Average every metric over queries, one column per system."""
    return pd.DataFrame({
        system: score_system(judged, system, label).mean()
        for system in systems
    })


def precision_by_similarity(
    judged: pd.DataFrame, floors: tuple[float, ...]
) -> pd.DataFrame:
    """Show what each minimum similarity would keep."""
    found = judged[judged["similarity"].notna()]
    rows = {}
    for floor in floors:
        kept = found[found["similarity"] >= floor]
        rows[floor] = {
            "cases_kept": len(kept),
            "share_kept": len(kept) / len(found),
            "precision": kept["relevant"].mean(),
            "queries_with_a_case": kept["query_id"].nunique(),
        }
    table = pd.DataFrame(rows).T
    return table.rename_axis("minimum_similarity")


def list_failures(judged: pd.DataFrame, size: int = 12) -> pd.DataFrame:
    """List embedding results judged not relevant, most similar first.

    At most one per query, so the list shows different problems.
    """
    wrong = judged[
        judged["rank_embeddings"].notna() & (judged["relevant"] == 0)
    ]
    wrong = wrong.sort_values("similarity", ascending=False)
    wrong = wrong.drop_duplicates("query_id").head(size)
    columns = [
        "query_number", "query_id", "case_id", "similarity", "same_labels",
        "query_text", "case_text",
    ]
    failures = wrong[columns].reset_index(drop=True)
    failures.index = failures.index + 1
    return failures
