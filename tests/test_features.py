"""Checks for text cleaning, engineered features and train-only fitting."""

import numpy as np
import pandas as pd

from src.features import (
    CARD, IQRCap, build_features, clean_text, make_preprocessor,
)


def make_complaints(rows: int = 60) -> pd.DataFrame:
    """Build made-up complaints with a few repeated patterns."""
    texts = [
        "I was charged a late fee of $35.00 on XX/XX/2023 and did not agree",
        "The mortgage servicer lost my payment and never answered my calls",
        "Fraud and identity theft on my account, an unauthorized transfer",
    ]
    return pd.DataFrame({
        "narrative": [texts[i % 3] for i in range(rows)],
        "date_received": pd.date_range("2024-01-01", periods=rows),
        "product": ["Credit card", "Mortgage", "Prepaid card"] * (rows // 3),
        "issue": ["Fees or interest", "Payment", "Fraud"] * (rows // 3),
        "company": [f"Company {i % 4}" for i in range(rows)],
        "tags": ["Older American, Servicemember", "None", "Servicemember"]
        * (rows // 3),
    })


def test_clean_text():
    text = "They DIDN'T refund {$1,200.50} on XX/XX/2023! See www.bank.com"
    assert clean_text(text) == "they didnt refund dollaramount on see"


def test_flags_and_product_group():
    features = build_features(make_complaints())
    first, second, third = (features.iloc[i] for i in range(3))
    assert first[["has_dollar", "kw_fee", "kw_late"]].tolist() == [1, 1, 1]
    assert first[["older_american", "servicemember"]].tolist() == [1, 1]
    assert second[["has_dollar", "kw_fee", "kw_late"]].tolist() == [0, 0, 0]
    assert third[["kw_fraud", "kw_unauthorized"]].tolist() == [1, 1]
    assert third["kw_identity_theft"] == 1
    assert first["product_group"] == third["product_group"] == CARD


def test_words_that_only_contain_a_keyword_do_not_count():
    complaint = pd.DataFrame({
        "narrative": ["I feel the coffee shop charge came later"],
        "date_received": ["2024-01-01"],
    })
    features = build_features(complaint).iloc[0]
    assert features["kw_fee"] == 0
    assert features["kw_late"] == 0


def test_one_row_matches_the_same_row_in_a_table():
    complaints = make_complaints()
    table = build_features(complaints)
    alone = build_features(complaints.iloc[[7]])
    pd.testing.assert_frame_equal(alone, table.iloc[[7]])


def test_missing_optional_fields_get_defaults():
    complaint = pd.DataFrame({
        "narrative": ["The bank closed my account"],
        "date_received": ["2024-05-01"],
    })
    features = build_features(complaint).iloc[0]
    assert features["company"] == "Unknown"
    assert features["month"] == 5


def test_cap_uses_training_values_only():
    cap = IQRCap().fit(np.array([[1.0], [2.0], [3.0], [4.0]]))
    limit = cap.upper_[0]
    assert cap.transform(np.array([[1000.0]]))[0, 0] == limit


def test_preprocessor_handles_an_unseen_company():
    features = build_features(make_complaints())
    preprocessor = make_preprocessor().fit(features)
    new = features.iloc[[0]].assign(company="Brand new bank")
    assert preprocessor.transform(new).shape[0] == 1


def test_company_can_be_left_out():
    features = build_features(make_complaints())
    preprocessor = make_preprocessor(include_company=False).fit(features)
    names = preprocessor.get_feature_names_out()
    assert not any(name.startswith("company__") for name in names)
