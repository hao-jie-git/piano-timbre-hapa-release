"""DSP-feature audio classifier for uploaded raw audio."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd

from apps.api.config import resolve_project_path
from piano_timbre_hapa.data.metadata import EXPECTED_CLASS_NAMES
from piano_timbre_hapa.features.dsp_features import extract_dsp_feature_dict


@lru_cache(maxsize=2)
def _load_pipeline(path: str):
    return joblib.load(path)


@lru_cache(maxsize=2)
def _feature_columns(feature_csv: str) -> list[str]:
    df = pd.read_csv(feature_csv, nrows=1)
    return [col for col in df.columns if col.startswith("feat_")]


class DspMlPredictor:
    """Predict piano class probabilities directly from uploaded audio waveforms."""

    def __init__(
        self,
        model_path: Path,
        feature_reference_csv: Path = resolve_project_path("outputs/features/dsp/8_class_train_features.csv"),
    ) -> None:
        self.model_path = model_path
        self.feature_reference_csv = feature_reference_csv
        self.pipeline = _load_pipeline(str(model_path))
        self.feature_columns = _feature_columns(str(feature_reference_csv))
        self.label_names = list(EXPECTED_CLASS_NAMES)

    def predict_audio(self, audio_path: Path, sample_rate: int = 22050) -> dict:
        y, sr = librosa.load(audio_path, sr=sample_rate, mono=True)
        feats = extract_dsp_feature_dict(y, sr)
        row = {col: float(feats.get(col, 0.0)) for col in self.feature_columns}
        x = pd.DataFrame([row], columns=self.feature_columns).to_numpy(dtype=np.float64)
        if hasattr(self.pipeline, "predict_proba"):
            probs = np.asarray(self.pipeline.predict_proba(x)[0], dtype=np.float64)
            classes = getattr(self.pipeline, "classes_", np.arange(len(probs)))
            aligned = np.zeros(len(self.label_names), dtype=np.float64)
            for index, class_id in enumerate(classes):
                aligned[int(class_id)] = probs[index]
            probs = aligned / max(aligned.sum(), 1e-12)
        else:
            pred = int(self.pipeline.predict(x)[0])
            probs = np.zeros(len(self.label_names), dtype=np.float64)
            probs[pred] = 1.0
        pred = int(np.argmax(probs))
        return {
            "probabilities": probs,
            "predictions": np.array([pred], dtype=np.int64),
            "label_names": self.label_names,
        }
