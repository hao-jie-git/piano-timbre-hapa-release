"""Generate presentation outline markdown."""

from __future__ import annotations

from pathlib import Path


def write_presentation_outline(output_dir: Path) -> Path:
    lines = [
        "# 答辩 PPT 大纲",
        "",
        "1. 题目与目标",
        "2. 背景：钢琴音色与频谱差异",
        "3. 数据集：ccmusic-database/pianos",
        "4. 任务：分类、评分、音区分析",
        "5. Baseline：Mel + CNN",
        "6. 性能强化：focal loss、增强、聚合",
        "7. 创新：HAPA 音高去偏",
        "8. 创新：谐波注意力",
        "9. 音色评分：类别概率加权",
        "10. 对比实验结果",
        "11. 消融实验结果",
        "12. 可解释性与 demo",
        "13. 不足与总结",
        "",
    ]
    path = output_dir / "presentation_outline.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
