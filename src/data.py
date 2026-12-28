"""Load the CFPB working file, create the label and remove leakage."""

from pathlib import Path

import pandas as pd

from src.config import HOLDOUT_FRACTION, MAX_PRODUCT_SHARE, MIN_WORDS

# The one place where source column names are mapped to ours.
COLUMNS = {
    "Complaint ID": "complaint_id",
    "Date received": "date_received",
    "Product": "product",
    "Sub-product": "sub_product",
    "Issue": "issue",
    "Sub-issue": "sub_issue",
    "Consumer complaint narrative": "narrative",
    "Company": "company",
    "State": "state",
    "ZIP code": "zip_code",
    "Tags": "tags",
    "Submitted via": "channel",
    "Date sent to company": "date_sent",
    "Company response to consumer": "company_response",
    "Company public response": "public_response",
    "Timely response?": "timely_response",
}

LABELS = {
    "Closed with monetary relief": 1,
    "Closed with non-monetary relief": 1,
    "Closed with relief": 1,
    "Closed with explanation": 0,
    "Closed without relief": 0,
    "Closed": 0,
}
NO_FINAL_OUTCOME = {"In progress", "Untimely response"}

# Known only after the company handled the complaint.
LEAKAGE_COLUMNS = [
    "company_response", "public_response", "timely_response", "date_sent",
]
# ZIP is never needed. State stays for EDA only and is never a feature.
UNUSED_COLUMNS = ["zip_code"]


def load_raw(path: Path) -> pd.DataFrame:
    """Read the CSV, check its columns and parse the date."""
    raw = pd.read_csv(path, dtype=str)
    missing = set(COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    data = raw[list(COLUMNS)].rename(columns=COLUMNS)
    data["date_received"] = pd.to_datetime(data["date_received"])
    return data


def add_label(data: pd.DataFrame) -> pd.DataFrame:
    """Add relief (1 or 0) and drop cases with no final outcome."""
    response = data["company_response"]
    known = set(LABELS) | NO_FINAL_OUTCOME
    unknown = set(response.dropna()) - known
    if unknown:
        raise ValueError(f"Unknown response categories: {sorted(unknown)}")
    data = data[response.isin(LABELS)].copy()
    data["relief"] = data["company_response"].map(LABELS).astype(int)
    return data


def drop_credit_reporting(data: pd.DataFrame) -> pd.DataFrame:
    """Remove credit-reporting products, which behave differently."""
    is_credit = data["product"].str.contains("credit reporting", case=False)
    return data[~is_credit]


def check_product_cap(data: pd.DataFrame) -> None:
    """Stop if one product dominates the sample."""
    share = data["product"].value_counts(normalize=True)
    if share.iloc[0] > MAX_PRODUCT_SHARE:
        raise ValueError(f"{share.index[0]} is {share.iloc[0]:.1%} of rows")


def normalise_text(text: pd.Series) -> pd.Series:
    """Lowercase, remove XXXX masks and punctuation, for comparison only."""
    return (
        text.str.lower()
        .str.replace(r"x{2,}", " ", regex=True)
        .str.replace(r"\W+", " ", regex=True)
        .str.strip()
    )


def drop_unusable_text(data: pd.DataFrame) -> pd.DataFrame:
    """Drop near-empty narratives and repeats of an earlier narrative.

    Keeping the earliest copy means a hold-out complaint can never have
    the same text as a training complaint.
    """
    data = data.dropna(subset=["narrative"])
    data = data.sort_values(["date_received", "complaint_id"])
    key = normalise_text(data["narrative"])
    long_enough = key.str.split().str.len() >= MIN_WORDS
    return data[long_enough & ~key.duplicated()]


def fill_missing(data: pd.DataFrame) -> pd.DataFrame:
    """Give missing categories an explicit name."""
    return data.fillna(
        {"sub_issue": "Not provided", "tags": "None", "state": "Unknown"}
    )


def prepare(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every step. Return clean data and a log of rows and relief."""
    log = [("Raw file", len(data), None)]

    def record(step: str) -> None:
        log.append((step, len(data), data["relief"].mean()))

    data = add_label(data)
    record("Final outcome only")
    data = drop_credit_reporting(data)
    record("No credit reporting")
    check_product_cap(data)
    data = drop_unusable_text(data)
    record("No repeated or near-empty text")
    data = fill_missing(data)
    data = data.drop(columns=LEAKAGE_COLUMNS + UNUSED_COLUMNS)
    log_table = pd.DataFrame(log, columns=["step", "rows", "relief_rate"])
    return data.reset_index(drop=True), log_table


def split_by_time(
    data: pd.DataFrame, holdout_fraction: float = HOLDOUT_FRACTION
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into earlier rows and the latest fraction of the time range."""
    dates = data["date_received"]
    cutoff = dates.min() + (dates.max() - dates.min()) * (
        1 - holdout_fraction
    )
    return data[dates <= cutoff].copy(), data[dates > cutoff].copy()
