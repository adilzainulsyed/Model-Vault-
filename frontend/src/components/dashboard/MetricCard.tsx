import type { LucideIcon } from 'lucide-react'

export function MetricCard({ label, value, note, icon: Icon, accent = 'blue' }: {
  label: string
  value: string | number
  note: string
  icon: LucideIcon
  accent?: 'blue' | 'violet' | 'green' | 'amber'
}) {
  return (
    <article className={`metric-card metric-${accent}`}>
      <div className="metric-top">
        <span>{label}</span>
        <span className="metric-icon"><Icon size={17} strokeWidth={1.9} /></span>
      </div>
      <strong className="metric-value">{value}</strong>
      <span className="metric-note">{note}</span>
    </article>
  )
}
