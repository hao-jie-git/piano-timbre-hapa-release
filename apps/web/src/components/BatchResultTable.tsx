export function BatchResultTable({ rows }: { rows: Record<string, unknown>[] }) {
  if (!rows.length) return <p className="muted">暂无批量结果。</p>
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>文件</th>
            <th>类别</th>
            <th>置信度</th>
            <th>平均评分</th>
            <th>音区</th>
            <th>状态</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={`${row.file_name}-${index}`}>
              <td>{String(row.file_name ?? '')}</td>
              <td>{String(row.predicted_class ?? '')}</td>
              <td>{row.confidence ? `${(Number(row.confidence) * 100).toFixed(1)}%` : ''}</td>
              <td>{row.avg_score ? Number(row.avg_score).toFixed(2) : ''}</td>
              <td>{String(row.zone ?? '')}</td>
              <td>{String(row.status ?? row.failure_reason ?? '')}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
