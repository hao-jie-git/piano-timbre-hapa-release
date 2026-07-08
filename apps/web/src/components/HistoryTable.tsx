import type { HistoryRecord } from '../types'
import { Button } from './Button'

export function HistoryTable({ records, onReport }: { records: HistoryRecord[]; onReport: (record: HistoryRecord) => void }) {
  if (!records.length) return <p className="muted">暂无历史记录。</p>
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>时间</th>
            <th>文件</th>
            <th>模型</th>
            <th>类别</th>
            <th>置信度</th>
            <th>报告</th>
          </tr>
        </thead>
        <tbody>
          {records.map((record) => (
            <tr key={record.record_id}>
              <td>{record.analysis_time}</td>
              <td>{record.file_name}</td>
              <td>{record.model_name}</td>
              <td>{record.predicted_class}</td>
              <td>{(record.confidence * 100).toFixed(1)}%</td>
              <td><Button type="button" variant="ghost" onClick={() => onReport(record)}>生成</Button></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
