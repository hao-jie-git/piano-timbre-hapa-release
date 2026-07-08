export function StatusBadge({ status, label }: { status: string; label?: string }) {
  const normalized = status === 'success' || status === 'available' ? 'success' : status === 'failed' ? 'failed' : 'warning'
  return <span className={`status-badge status-${normalized}`}>{label ?? status}</span>
}
