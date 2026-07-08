import type { HistoryRecord } from '../types'

export function ReportPreview({ record, downloadUrl }: { record?: HistoryRecord; downloadUrl?: string }) {
  if (!record) return <p className="muted">选择历史记录后生成报告。</p>
  return (
    <div className="report-preview">
      <h3>{record.file_name}</h3>
      <p>预测类别：{record.predicted_class}</p>
      <p>平均评分：{record.scores?.avg_score?.toFixed(2)}</p>
      {downloadUrl ? <a href={downloadUrl} target="_blank">下载 HTML 报告</a> : <p className="muted">报告生成后可下载。</p>}
    </div>
  )
}
