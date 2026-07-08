import { Button } from './Button'

export function ExportButtons({ rows }: { rows: Record<string, unknown>[] }) {
  function downloadCsv() {
    const headers = ['file_name', 'predicted_class', 'confidence', 'avg_score', 'zone', 'status', 'failure_reason']
    const csv = [headers.join(','), ...rows.map((row) => headers.map((key) => JSON.stringify(row[key] ?? '')).join(','))].join('\n')
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }))
    const link = document.createElement('a')
    link.href = url
    link.download = 'batch_results.csv'
    link.click()
    URL.revokeObjectURL(url)
  }
  return (
    <div className="row">
      <Button type="button" onClick={downloadCsv} disabled={!rows.length}>
        导出 CSV
      </Button>
      <Button type="button" variant="secondary" onClick={() => navigator.clipboard.writeText(JSON.stringify(rows, null, 2))} disabled={!rows.length}>
        复制 JSON
      </Button>
    </div>
  )
}
