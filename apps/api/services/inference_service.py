"""Single-audio inference orchestration."""

from __future__ import annotations

import time
from pathlib import Path

import librosa
import numpy as np

from apps.api.errors import ApiError
from apps.api.schemas.analyze import AnalyzeRequest
from apps.api.services.audio_preprocess import AudioPreprocessService
from apps.api.services.dsp_ml_predictor import DspMlPredictor
from apps.api.services.explanation import ExplanationService
from apps.api.services.history_service import HistoryService
from apps.api.services.model_loader import ModelLoaderService
from apps.api.services.model_registry import ModelRegistryService
from apps.api.services.timbre_scoring import TimbreScoringService
from apps.api.services.zone_analysis import ZoneAnalysisService
from piano_timbre_hapa.audio.audio_to_mel import (
    DATASET_MEL_HOP_LENGTH,
    DATASET_MEL_N_FFT,
    DATASET_MEL_N_MELS,
    DATASET_MEL_SAMPLE_RATE,
    EVAL_MAX_SECONDS,
    audio_path_to_slice_tensors,
    onset_energy_slice,
)
from piano_timbre_hapa.inference.aggregation import (
    aggregate_probabilities,
    compute_slice_stability,
    topk_from_probabilities,
)


MODE_PRESETS = {
    "quick": {"window_seconds": 0.6, "overlap": 0.25},
    "standard": {"window_seconds": 1.2, "overlap": 0.5},
    "fine": {"window_seconds": 2.0, "overlap": 0.75},
    "快速分析": {"window_seconds": 0.6, "overlap": 0.25},
    "标准分析": {"window_seconds": 1.2, "overlap": 0.5},
    "精细分析": {"window_seconds": 2.0, "overlap": 0.75},
}


class InferenceService:
    def analyze_single(self, request: AnalyzeRequest) -> dict:
        started = time.perf_counter()
        audio_service = AudioPreprocessService()
        audio_info = audio_service.get_session_info(request.session_id)
        audio_path = audio_service.get_processed_path(request.session_id)
        # Eval-protocol CNN/HAPA checkpoints were trained on the dataset's 44.1 kHz
        # Mel images. Render their model input from the ORIGINAL full-bandwidth upload
        # (the processed copy is downsampled to 22.05 kHz, which loses the upper
        # spectrum and makes those models collapse to a single class).
        original_audio_path = Path(str(audio_info.get("original_path") or audio_path))
        if not original_audio_path.is_file():
            original_audio_path = Path(str(audio_path))
        # Sample rate that slice meta (start_sample/num_samples) is expressed in, used
        # to convert slice indices to timestamps for the UI timeline.
        meta_sample_rate = int(audio_info["sample_rate"])

        registry = ModelRegistryService()
        model = registry.get_model(request.model_id)
        if model is None:
            raise ApiError("MODEL_NOT_REGISTERED", "模型没有注册，请检查模型注册表。", 404)
        requested_model_id = model.model_id
        model_switch_note = None

        preset = MODE_PRESETS.get(request.analysis_mode, MODE_PRESETS["standard"])
        window_seconds = float(request.slice_length or preset["window_seconds"])
        overlap = float(request.overlap if request.overlap is not None else preset["overlap"])
        overlap = min(max(overlap, 0.0), 0.9)
        hop_seconds = max(window_seconds * (1.0 - overlap), 0.01)
        classification_window_seconds = window_seconds
        classification_hop_seconds = hop_seconds
        classification_note = None

        if model.model_type == "dsp_ml":
            slice_output = DspMlPredictor(model.checkpoint_path).predict_audio(
                audio_path, sample_rate=int(audio_info["sample_rate"])
            )
            probabilities = slice_output["probabilities"].reshape(1, -1)
            predictions = slice_output["predictions"]
            agg = probabilities[0]
            label_names = slice_output["label_names"]
            meta = [{"slice_index": 0, "start_sample": 0, "num_samples": int(audio_info["duration_seconds"] * audio_info["sample_rate"])}]
            classification_window_seconds = float(audio_info["duration_seconds"])
            classification_hop_seconds = classification_window_seconds
        elif model.model_type == "cnn":
            predictor, config = ModelLoaderService().load_predictor(model, request.device)
            # eval-protocol CNN checkpoints trained on magma Mel images (low freq at the
            # bottom) rendered from full-bandwidth 44.1 kHz audio. Render the whole clip
            # in that style; matching the colormap + orientation is what stops the
            # single-class collapse (empirically better than short-slice aggregation).
            if request.slice_length is not None:
                model_window_seconds = window_seconds
                model_hop_seconds = hop_seconds
            else:
                model_window_seconds = min(float(audio_info["duration_seconds"]), EVAL_MAX_SECONDS)
                model_hop_seconds = model_window_seconds
                classification_note = "eval 协议：整段音频渲染为 magma Mel（低频在下、44.1kHz）分类，匹配训练渲染。"
            classification_window_seconds = model_window_seconds
            classification_hop_seconds = model_hop_seconds
            audio_cfg = {
                **config.get("data", {}),
                **config.get("audio", {}),
                "sample_rate": DATASET_MEL_SAMPLE_RATE,
                "window_seconds": model_window_seconds,
                "hop_seconds": model_hop_seconds,
                "n_fft": DATASET_MEL_N_FFT,
                "hop_length": DATASET_MEL_HOP_LENGTH,
                "n_mels": DATASET_MEL_N_MELS,
                "image_size": int(model.input_size),
                "mel_render": "eval_magma",
            }
            tensors, meta = audio_path_to_slice_tensors(original_audio_path, audio_cfg)
            meta_sample_rate = DATASET_MEL_SAMPLE_RATE
            slice_output = predictor.predict_slices(tensors)
            probabilities = slice_output["probabilities"]
            predictions = slice_output["predictions"]
            agg = aggregate_probabilities(
                probabilities,
                method=request.aggregation_method,
                min_confidence=request.confidence_threshold,
            )
            label_names = predictor.label_names
        elif model.model_type in {"hapa", "hapa_ensemble"}:
            if model.model_type == "hapa_ensemble":
                from apps.api.services.hapa_ensemble_predictor import HapaEnsembleUploadPredictor

                predictor = HapaEnsembleUploadPredictor(model)
            else:
                from apps.api.services.hapa_predictor import HapaUploadPredictor

                predictor = HapaUploadPredictor(model)

            use_onset = getattr(request, "segmentation_mode", "fixed") == "onset_energy"
            if use_onset:
                classification_window_seconds = 0.5
                classification_hop_seconds = 0.5
                classification_note = "onset_energy 模式：能量门控 + onset 事件切分，每个音符单独分类后加权投票。"
            elif request.slice_length is not None:
                classification_window_seconds = window_seconds
                classification_hop_seconds = hop_seconds
            else:
                classification_window_seconds = float(audio_info["duration_seconds"])
                classification_hop_seconds = classification_window_seconds
                classification_note = "eval 协议：整段音频渲染为 magma Mel + harmonic input 分类，匹配训练渲染。"
            slice_output, meta = predictor.predict_audio(
                original_audio_path,
                sample_rate=DATASET_MEL_SAMPLE_RATE,
                window_seconds=classification_window_seconds,
                hop_seconds=classification_hop_seconds,
                device=request.device,
                segmentation_mode=getattr(request, "segmentation_mode", "fixed"),
            )
            meta_sample_rate = DATASET_MEL_SAMPLE_RATE
            probabilities = slice_output["probabilities"]
            predictions = slice_output["predictions"]
            agg = aggregate_probabilities(
                probabilities,
                method=request.aggregation_method,
                min_confidence=request.confidence_threshold,
            )
            label_names = slice_output["label_names"]
        elif model.model_type == "continuous_music":
            from apps.api.services.continuous_music_predictor import ContinuousMusicPredictor

            predictor = ContinuousMusicPredictor(model)
            # analysis_mode controls how densely we slide over the audio.
            max_slices_by_mode = {
                "quick": 24,
                "standard": 40,
                "fine": 64,
                "快速分析": 24,
                "标准分析": 40,
                "精细分析": 64,
            }
            cm_max_slices = max_slices_by_mode.get(request.analysis_mode, 40)
            note_window_seconds = 0.5
            classification_window_seconds = note_window_seconds
            classification_hop_seconds = max(note_window_seconds * (1.0 - overlap), 0.05)
            classification_note = (
                "连续乐曲模式：onset_energy 音符切分 + 固定滑窗 + canonical Mel (44.1kHz)，"
                f"按「{request.analysis_mode}」控制切片密度，再以「{request.aggregation_method}」聚合。"
            )
            slice_output, meta = predictor.predict_audio(
                original_audio_path,
                sample_rate=DATASET_MEL_SAMPLE_RATE,
                device=request.device,
                min_confidence=float(request.confidence_threshold or 0.35),
                max_slices=cm_max_slices,
                sliding_overlap=overlap,
            )
            meta_sample_rate = DATASET_MEL_SAMPLE_RATE
            probabilities = slice_output["probabilities"]
            predictions = slice_output["predictions"]
            agg = aggregate_probabilities(
                probabilities,
                method=request.aggregation_method,
                min_confidence=request.confidence_threshold,
            )
            label_names = slice_output["label_names"]
        else:
            raise ApiError("MODEL_ADAPTER_UNAVAILABLE", f"暂不支持该模型类型：{model.model_type}", 400)
        top3 = topk_from_probabilities(agg, label_names, k=3)
        top1 = top3[0]
        entropy = float(-np.sum(agg * np.log(agg + 1e-12)))
        confidences = probabilities.max(axis=1)
        threshold = request.confidence_threshold or 0.0

        slices = []
        for item, probs, pred, conf in zip(meta, probabilities, predictions, confidences, strict=False):
            start_time = float(item["start_sample"] / meta_sample_rate)
            end_time = start_time + float(item["num_samples"] / meta_sample_rate)
            slices.append(
                {
                    "slice_index": int(item["slice_index"]),
                    "start_time": round(start_time, 4),
                    "end_time": round(end_time, 4),
                    "top1": {"class_id": int(pred), "class_name": label_names[int(pred)], "probability": float(conf)},
                    "top3": topk_from_probabilities(probs, label_names, k=3),
                    "used_for_aggregation": bool(conf >= threshold),
                }
            )

        scores = TimbreScoringService().score(agg)
        y, sr = librosa.load(audio_path, sr=int(audio_info["sample_rate"]), mono=True)
        zone = ZoneAnalysisService().analyze(y, sr)
        stability = compute_slice_stability(probabilities, predictions)
        result = {
            "session_id": request.session_id,
            "model": model.to_public_dict(),
            "audio_info": audio_info,
            "analysis_config": {
                "analysis_mode": request.analysis_mode,
                "window_seconds": window_seconds,
                "overlap": overlap,
                "hop_seconds": hop_seconds,
                "aggregation_method": request.aggregation_method,
                "confidence_threshold": request.confidence_threshold,
                "requested_model_id": requested_model_id,
                "effective_model_id": model.model_id,
                "model_switch_note": model_switch_note,
                "classification_window_seconds": classification_window_seconds,
                "classification_hop_seconds": classification_hop_seconds,
                "classification_note": classification_note,
            },
            "top1": top1,
            "top3": top3,
            "probabilities": [float(x) for x in agg],
            "prediction_entropy": round(entropy, 6),
            "effective_slice_count": int(sum(1 for s in slices if s["used_for_aggregation"])),
            "total_slice_count": len(slices),
            "slice_stability": stability,
            "slices": slices,
            "scores": scores,
            "zone": zone,
            "disclaimer": TimbreScoringService.disclaimer,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
            "status": "success",
        }
        result["explanation"] = ExplanationService().explain(result)
        record = HistoryService().save(
            {
                "session_id": request.session_id,
                "file_name": audio_info["file_name"],
                "model_id": model.model_id,
                "model_name": model.display_name,
                "config": result["analysis_config"],
                "predicted_class": top1["class_name"],
                "confidence": top1["probability"],
                "scores": scores,
                "zone": zone,
                "status": "success",
                "report_path": "",
                "result": result,
            }
        )
        result["record_id"] = record["record_id"]
        return result
