"""Timbre scoring service backed by the train-split score table."""

from __future__ import annotations

import numpy as np

from apps.api.config import settings
from apps.api.errors import ApiError
from piano_timbre_hapa.scoring.score_predictor import predict_scores_from_probs
from piano_timbre_hapa.scoring.score_table import load_score_table


class TimbreScoringService:
    disclaimer = "音色评分是对数据集主观评分体系的概率加权估计，不是绝对物理测量或绝对音质判断。"

    def __init__(self) -> None:
        if not settings.score_table_path.is_file():
            raise ApiError("SCORE_TABLE_NOT_FOUND", "评分表不存在，请先从训练集生成评分表。", 500)
        self.score_table = load_score_table(settings.score_table_path)

    def score(self, probabilities: np.ndarray) -> dict:
        scores = predict_scores_from_probs(probabilities, self.score_table)
        return {key: round(float(value), 4) for key, value in scores.items()}
