"""Probability-weighted timbre scoring."""

from piano_timbre_hapa.scoring.score_predictor import (
    explain_score_prediction,
    predict_scores_from_probs,
    score_contributions,
)
from piano_timbre_hapa.scoring.score_table import (
    build_score_table,
    load_score_table,
    validate_score_table,
)

__all__ = [
    "build_score_table",
    "load_score_table",
    "validate_score_table",
    "predict_scores_from_probs",
    "explain_score_prediction",
    "score_contributions",
]
