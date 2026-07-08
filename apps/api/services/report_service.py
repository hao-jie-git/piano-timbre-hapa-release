"""HTML report generation for user-facing analysis results."""

from __future__ import annotations

import html
from pathlib import Path

from apps.api.config import settings
from apps.api.services.history_service import HistoryService


class ReportService:
    def generate_html(self, record_id: str) -> dict:
        record = HistoryService().get(record_id)
        result = record.get("result", {})
        report_path = settings.report_dir / f"{record_id}.html"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        top3_rows = "".join(
            f"<tr><td>{html.escape(item['class_name'])}</td><td>{item['probability']:.2%}</td></tr>"
            for item in result.get("top3", [])
        )
        scores = result.get("scores", {})
        content = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>钢琴音色分析报告</title>
  <style>
    body {{ font-family: Arial, 'Microsoft YaHei', sans-serif; margin: 40px; color: #2f2f2f; background: #f7f5f0; }}
    section {{ background: #fff; border: 1px solid #e6e2da; border-radius: 16px; padding: 20px; margin: 18px 0; }}
    table {{ border-collapse: collapse; width: 100%; }}
    td, th {{ border-bottom: 1px solid #e6e2da; padding: 8px; text-align: left; }}
  </style>
</head>
<body>
  <h1>钢琴音色分析报告</h1>
  <section>
    <h2>结果摘要</h2>
    <p>文件：{html.escape(record.get('file_name', ''))}</p>
    <p>模型：{html.escape(record.get('model_name', ''))}</p>
    <p>预测类别：{html.escape(record.get('predicted_class', ''))}</p>
    <p>综合置信度：{float(record.get('confidence', 0.0)):.2%}</p>
    <p>{html.escape(result.get('explanation', ''))}</p>
  </section>
  <section>
    <h2>Top3 候选</h2>
    <table><tbody>{top3_rows}</tbody></table>
  </section>
  <section>
    <h2>音色评分</h2>
    <p>低音 {scores.get('bass_score', 0):.2f} | 中音 {scores.get('mid_score', 0):.2f} | 高音 {scores.get('treble_score', 0):.2f} | 平均 {scores.get('avg_score', 0):.2f}</p>
    <p>{html.escape(result.get('disclaimer', ''))}</p>
  </section>
  <section>
    <h2>分析配置</h2>
    <pre>{html.escape(str(record.get('config', {})))}</pre>
  </section>
</body>
</html>
"""
        report_path.write_text(content, encoding="utf-8")
        record["report_path"] = str(report_path)
        HistoryService().save(record)
        return {"record_id": record_id, "report_path": str(report_path), "format": "html", "pdf_available": False}

    def path_for(self, record_id: str) -> Path:
        return settings.report_dir / f"{record_id}.html"
