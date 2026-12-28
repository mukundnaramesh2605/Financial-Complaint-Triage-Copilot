"""The two tools the Triage Agent can call: predict and find cases."""

import pandas as pd

from src.config import use_one_thread_on_mac
from src.features import build_features
from src.model import load_model
from src.retrieval import SimilarCases
from src.schemas import Complaint, Prediction, SimilarCase

use_one_thread_on_mac()


class Tools:
    """Holds the loaded model and index."""

    def __init__(self, model, card: dict, search: SimilarCases):
        self.model = model
        self.cutoff = float(card["cutoff"])
        self.search = search

    @classmethod
    def load(cls) -> "Tools":
        """Load the saved model, cutoff and index from disk."""
        model, card = load_model()
        return cls(model, card, SimilarCases.load())

    def predict(self, complaint: Complaint) -> Prediction:
        """Return the relief probability and compare it to the cutoff."""
        features = build_features(pd.DataFrame([complaint.model_dump()]))
        probability = float(self.model.predict_proba(features)[0, 1])
        return Prediction(
            relief_probability=probability,
            cutoff=self.cutoff,
            above_cutoff=probability >= self.cutoff,
        )

    def find_similar(self, complaint: Complaint) -> list[SimilarCase]:
        """Return up to three similar past cases."""
        found = self.search.search(complaint.narrative)
        return [SimilarCase(**case) for case in found]
