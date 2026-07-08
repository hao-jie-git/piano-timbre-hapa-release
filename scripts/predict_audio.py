"""Run slice-level and audio-level inference on a local audio file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def find_project_root() -> Path:
    current = Path(__file__).resolve().parent.parent
    if (current / "pyproject.toml").is_file():
        return current
    raise FileNotFoundError("Project root not found.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict piano timbre from audio.")
    parser.add_argument("--config", type=str, default="configs/train_cnn_advanced.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--audio", type=str, default=None)
    parser.add_argument("--audio-path", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--aggregation",
        type=str,
        default="confidence_weighted",
        choices=[
            "average_prob",
            "confidence_weighted",
            "max_confidence",
            "filtered_average",
        ],
    )
    parser.add_argument("--min-confidence", type=float, default=None)
    parser.add_argument(
        "--score-table",
        type=str,
        default=None,
        help="Path to piano_score_table.json for timbre scoring.",
    )
    parser.add_argument(
        "--calibration",
        type=str,
        default=None,
        help="Path to calibration_temperature.json (validation fit).",
    )
    args = parser.parse_args()

    project_root = find_project_root()
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import numpy as np
    import pandas as pd
    from piano_timbre_hapa.audio.audio_io import load_audio, normalize_waveform
    from piano_timbre_hapa.audio.audio_to_mel import (
        audio_path_to_slice_tensors,
        waveform_to_log_mel,
    )
    from piano_timbre_hapa.inference.aggregation import (
        aggregate_probabilities,
        compute_slice_stability,
        topk_from_probabilities,
    )
    from piano_timbre_hapa.inference.predictor import PianoSlicePredictor
    from piano_timbre_hapa.utils.config import load_config
    from piano_timbre_hapa.utils.logger import get_logger
    from piano_timbre_hapa.utils.paths import apply_env_path_overrides, load_dotenv_file, resolve_path
    from piano_timbre_hapa.visualization.audio_plots import plot_mel_spectrogram, plot_waveform
    from piano_timbre_hapa.visualization.prediction_plots import (
        plot_class_probabilities,
        plot_slice_confidence,
    )

    logger = get_logger("predict_audio")
    load_dotenv_file(project_root)
    apply_env_path_overrides(project_root)

    audio_arg = args.audio_path or args.audio
    if not audio_arg:
        logger.error("Provide --audio or --audio-path.")
        return 1

    audio_path = resolve_path(project_root, audio_arg)
    checkpoint_path = resolve_path(project_root, args.checkpoint)
    if not audio_path.is_file():
        logger.error("Audio file not found: %s", audio_path)
        return 1

    config = load_config(project_root / args.config)
    audio_cfg = {**config.get("data", {}), **config.get("audio", {})}
    inference_cfg = config.get("inference", {})

    output_dir = resolve_path(
        project_root,
        args.output_dir or f"outputs/audio_inference/{audio_path.stem}",
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    temperature = None
    if args.calibration:
        from piano_timbre_hapa.calibration.temperature_scaling import load_temperature

        temperature = load_temperature(resolve_path(project_root, args.calibration))

    try:
        predictor = PianoSlicePredictor(
            checkpoint_path, config, device=args.device, temperature=temperature
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    slice_tensors, slice_meta = audio_path_to_slice_tensors(audio_path, audio_cfg)
    result = predictor.predict_slices(slice_tensors, batch_size=int(inference_cfg.get("batch_size", 16)))
    probabilities = result["probabilities"]
    predictions = result["predictions"]
    label_names = result["label_names"]

    slice_rows = []
    for index, (prob, pred, meta) in enumerate(zip(probabilities, predictions, slice_meta)):
        top3 = topk_from_probabilities(prob, label_names, k=3)
        slice_rows.append(
            {
                "slice_index": index,
                "predicted_class_id": int(pred),
                "predicted_class_name": label_names[int(pred)],
                "confidence": float(prob.max()),
                "top1_class": top3[0]["class_name"],
                "top1_prob": top3[0]["probability"],
                "top2_class": top3[1]["class_name"] if len(top3) > 1 else "",
                "top2_prob": top3[1]["probability"] if len(top3) > 1 else 0.0,
                "top3_class": top3[2]["class_name"] if len(top3) > 2 else "",
                "top3_prob": top3[2]["probability"] if len(top3) > 2 else 0.0,
                **meta,
            }
        )

    slice_df = pd.DataFrame(slice_rows)
    slice_csv = output_dir / "slice_predictions.csv"
    slice_df.to_csv(slice_csv, index=False)
    slice_json = output_dir / "slice_predictions.json"
    slice_json.write_text(slice_df.to_json(orient="records", indent=2), encoding="utf-8")

    agg_method = args.aggregation or inference_cfg.get("aggregation", "confidence_weighted")
    min_conf = args.min_confidence
    if min_conf is None:
        min_conf = inference_cfg.get("min_confidence")

    audio_probs = aggregate_probabilities(
        probabilities,
        method=agg_method,
        min_confidence=min_conf,
    )
    top3_audio = topk_from_probabilities(audio_probs, label_names, k=3)
    stability = compute_slice_stability(probabilities, predictions)

    audio_result = {
        "audio_path": str(audio_path),
        "aggregation_method": agg_method,
        "predicted_class": top3_audio[0]["class_name"],
        "top1": top3_audio[0],
        "top3": top3_audio,
        "slice_stability": stability,
        "num_slices": len(slice_rows),
        "class_probabilities": {
            label_names[i]: float(audio_probs[i]) for i in range(len(label_names))
        },
    }

    score_table_path = args.score_table
    if score_table_path is None and config.get("scoring", {}).get("enabled"):
        score_table_path = config.get("scoring", {}).get("score_table_path")

    if score_table_path:
        from piano_timbre_hapa.scoring.score_predictor import (
            explain_score_prediction,
            predict_scores_from_probs,
        )
        from piano_timbre_hapa.scoring.score_table import load_score_table

        st_path = resolve_path(project_root, score_table_path)
        score_table = load_score_table(st_path)
        timbre = predict_scores_from_probs(audio_probs, score_table)
        audio_result["timbre_scores"] = timbre
        audio_result["score_explanation"] = explain_score_prediction(audio_probs, score_table)
    audio_json_path = output_dir / "audio_prediction.json"
    audio_json_path.write_text(json.dumps(audio_result, indent=2, ensure_ascii=False), encoding="utf-8")

    audio_csv = output_dir / "audio_prediction.csv"
    pd.DataFrame(
        [{"class_name": label_names[i], "probability": float(audio_probs[i])} for i in range(len(label_names))]
    ).to_csv(audio_csv, index=False)

    sample_rate = int(audio_cfg.get("sample_rate", 22050))
    y, sr = load_audio(audio_path, sample_rate=sample_rate)
    y = normalize_waveform(y)
    plot_waveform(y, sr, output_dir / "waveform.png")

    full_mel = waveform_to_log_mel(
        y,
        sr=sr,
        n_mels=int(audio_cfg.get("n_mels", 128)),
        n_fft=int(audio_cfg.get("n_fft", 2048)),
        hop_length=int(audio_cfg.get("hop_length", 512)),
    )
    plot_mel_spectrogram(
        full_mel,
        sr=sr,
        hop_length=int(audio_cfg.get("hop_length", 512)),
        output_path=output_dir / "mel_spectrogram.png",
    )

    plot_class_probabilities(audio_probs, label_names, output_dir / "class_probabilities.png")
    plot_slice_confidence(probabilities.max(axis=1), output_dir / "slice_confidence.png")

    logger.info("Top-1: %s (%.4f)", audio_result["top1"]["class_name"], audio_result["top1"]["probability"])
    logger.info("Slices: %s", len(slice_rows))
    logger.info("Outputs saved to %s", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
