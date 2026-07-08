"""Generate final report draft markdown."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def write_final_report(
    output_dir: Path,
    tables_status: dict[str, str],
    figures_status: dict[str, str],
    missing: list[str],
) -> Path:
    lines = [
        "# 基于深度学习的钢琴音色识别与评分系统",
        "",
        "## 1. 项目背景",
        "钢琴音色识别结合 DSP 与深度学习，对 8 类钢琴品牌/型号进行分类，并输出音色评分。",
        "",
        "## 2. 数据集与任务定义",
        "数据源：`ccmusic-database/pianos`。主训练子集 eval（Mel），辅助 8_class（原始音频）。",
        "官方 split：train / validation / test，test 仅用于最终只读评估。",
        "",
        "## 3. 技术路线",
        "Mel 频谱 → CNN backbone → 切片/音频级聚合 → 类别概率加权评分 → HAPA 创新模块。",
        "",
        "## 4. 基础 CNN 模型",
        "SqueezeNet / ResNet / EfficientNet 等 backbone，见 `model_comparison_table.csv`。",
        "",
        "## 5. HAPA 创新方法",
        "HAPA-lite：音区对抗去偏；HAPA-full：谐波注意力 + 音区对抗。",
        "",
        "## 6. 音色评分实现",
        "评分 = Σ P(class_i) × score_table_i，分数来自数据集标注，非主观编造。",
        "",
        "## 7. 对比实验",
        "见 tables/model_comparison_table.csv 与 ml_baseline_table.csv。",
        "",
        "## 8. 消融实验",
        "见 tables/ablation_table.csv。",
        "",
        "## 9. 鲁棒性与校准分析",
        "见 robustness_table.csv 与 calibration_table.csv。",
        "",
        "## 10. 系统 Demo 输出",
        "UI：`scripts/run_ui_dev.ps1`（React + FastAPI）",
        "",
        "## 11. 结果讨论",
        "以下指标来自已有 outputs；缺失项标记为 pending，未伪造数值。",
        "",
        "### 表格状态",
    ]
    for name, status in tables_status.items():
        lines.append(f"- `{name}`: {status}")
    lines.extend(["", "### 图片状态"])
    for name, status in figures_status.items():
        lines.append(f"- `{name}`: {status}")
    if missing:
        lines.extend(["", "## 缺失项", ""])
        for item in missing:
            lines.append(f"- {item}")
    lines.extend(
        [
            "",
            "## 12. 不足与改进方向",
            "- 完整 HPO 与多 backbone 对比需更长训练周期。",
            "- 音频级扰动鲁棒性可扩展至 8_class 原始波形。",
            "",
            "## 13. 复现步骤",
            "1. `python -m venv .venv` 并安装依赖",
            "2. `python scripts/download_dataset.py`",
            "3. `python scripts/train_cnn.py`",
            "4. `python scripts/run_smoke_pipeline.py`",
            "5. `python scripts/generate_report_assets.py`",
            "",
        ]
    )
    path = output_dir / "final_report_draft.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    missing_path = output_dir / "missing_results.md"
    missing_path.write_text("\n".join(missing) if missing else "No missing keys.", encoding="utf-8")
    return path
