"""Short user-facing result explanations."""

from __future__ import annotations


class ExplanationService:
    def explain(self, result: dict) -> str:
        top1 = result["top1"]
        confidence = float(top1["probability"])
        stability = result.get("slice_stability", {})
        consistency = float(stability.get("majority_class_ratio", 0.0))
        confidence_text = "较高" if confidence >= 0.8 else "中等" if confidence >= 0.5 else "偏低"
        caution = " 建议结合 Top3 候选和频谱图判断。" if confidence < 0.5 else ""
        text = (
            f"模型主要识别为 {top1['class_name']}，综合置信度{confidence_text}。"
            f"切片一致性约 {consistency:.0%}，音色评分来自类别概率与训练集主观评分表加权。{caution}"
        )
        return text[:120]
