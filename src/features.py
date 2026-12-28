"""Turn complaints into model features, for training and for the API.

build_features works row by row and learns nothing from the data, so one
complaint gives the same features alone or in a table of 90,000.
make_preprocessor holds everything that must learn from data. It is fitted
on training rows only and saved inside the model.
"""

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_STATE

# CFPB renamed products in August 2023. One group covers old and new names.
CARD = "Credit or prepaid card"
SMALL_LOAN = "Payday, title or personal loan"
PRODUCT_GROUPS = {
    "Credit card or prepaid card": CARD,
    "Credit card": CARD,
    "Prepaid card": CARD,
    "Payday loan, title loan, or personal loan": SMALL_LOAN,
    "Payday loan, title loan, personal loan, or advance loan": SMALL_LOAN,
}

# Used when the caller does not provide a field.
DEFAULTS = {
    "product": "Unknown",
    "issue": "Unknown",
    "company": "Unknown",
    "tags": "None",
}

KEYWORDS = {
    "kw_fraud": r"\bfraud",
    "kw_unauthorized": r"\bunauthori[sz]ed\b",
    "kw_fee": r"\bfees?\b",
    "kw_late": r"\blate\b",
    "kw_identity_theft": r"\bidentity theft\b",
}
MASK = r"x{2,}"
DOLLAR_AMOUNT = r"\$\s*\d[\d,]*(?:\.\d+)?"

COUNT_COLUMNS = ["word_count", "masked_tokens"]
FLAG_COLUMNS = [
    "has_dollar", *KEYWORDS, "older_american", "servicemember",
]
NUMBER_COLUMNS = [*COUNT_COLUMNS, "month"]
CATEGORY_COLUMNS = ["product_group", "issue"]

# "not" and "no" change the meaning of a complaint, so they are kept.
STOP_WORDS = sorted(ENGLISH_STOP_WORDS - {"no", "not", "never", "nor"})
MAX_COMPANIES = 50
MAX_CATEGORIES = 40


def clean_text(text: str) -> str:
    """Lowercase, replace amounts with one token, drop masks and symbols."""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(DOLLAR_AMOUNT, " dollaramount ", text)
    text = re.sub(MASK, " ", text)
    text = re.sub(r"['’]", "", text)
    text = re.sub(r"[^a-z]+", " ", text)
    return text.strip()


def build_features(complaints: pd.DataFrame) -> pd.DataFrame:
    """Build every feature. Needs narrative and date_received columns."""
    data = complaints.copy()
    for column, default in DEFAULTS.items():
        if column not in data:
            data[column] = default
        data[column] = data[column].fillna(default)

    narrative = data["narrative"]
    lower = narrative.str.lower()
    features = pd.DataFrame(index=data.index)
    features["text"] = narrative.map(clean_text)
    features["word_count"] = narrative.str.split().str.len()
    features["masked_tokens"] = lower.str.count(MASK)
    features["has_dollar"] = lower.str.contains(DOLLAR_AMOUNT).astype(int)
    for name, pattern in KEYWORDS.items():
        features[name] = lower.str.contains(pattern).astype(int)
    features["month"] = pd.to_datetime(data["date_received"]).dt.month
    features["older_american"] = (
        data["tags"].str.contains("Older American").astype(int)
    )
    features["servicemember"] = (
        data["tags"].str.contains("Servicemember").astype(int)
    )
    features["product_group"] = data["product"].replace(PRODUCT_GROUPS)
    features["issue"] = data["issue"]
    features["company"] = data["company"]
    return features


class IQRCap(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Cap large values at Q3 + 1.5 * IQR, learned from training rows."""

    def fit(self, X, y=None):
        """Learn one upper limit per column."""
        values = np.asarray(X, dtype=float)
        q1, q3 = np.quantile(values, [0.25, 0.75], axis=0)
        self.upper_ = q3 + 1.5 * (q3 - q1)
        self.n_features_in_ = values.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        """Apply the learned limits."""
        return np.minimum(np.asarray(X, dtype=float), self.upper_)


def make_encoder(max_categories: int) -> OneHotEncoder:
    """Keep the most common values. Rare and unseen ones become Other."""
    return OneHotEncoder(
        max_categories=max_categories,
        handle_unknown="infrequent_if_exist",
    )


def make_preprocessor(
    text_only: bool = False,
    include_company: bool = True,
    svd_components: int | None = None,
) -> ColumnTransformer:
    """Return the unfitted step that turns features into numbers.

    text_only gives the plain TF-IDF baseline. svd_components squeezes
    TF-IDF into a few dense columns for boosted trees.
    """
    text_step = TfidfVectorizer(
        stop_words=STOP_WORDS, ngram_range=(1, 2),
        min_df=20, max_features=30_000, sublinear_tf=True,
    )
    if svd_components:
        text_step = make_pipeline(
            text_step,
            TruncatedSVD(svd_components, random_state=RANDOM_STATE),
        )
    steps = [("text", text_step, "text")]
    if not text_only:
        steps += [
            ("counts", make_pipeline(IQRCap(), StandardScaler()),
             COUNT_COLUMNS),
            ("month", StandardScaler(), ["month"]),
            ("flags", "passthrough", FLAG_COLUMNS),
            ("categories", make_encoder(MAX_CATEGORIES), CATEGORY_COLUMNS),
        ]
        if include_company:
            steps.append(
                ("company", make_encoder(MAX_COMPANIES + 1), ["company"])
            )
    return ColumnTransformer(steps)
