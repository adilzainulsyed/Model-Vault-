import { ArrowUpRight, Clock3 } from 'lucide-react'
import { Link } from 'react-router-dom'
import type { UnlearningRequest } from '../../types/api'
import { StatusBadge } from '../ui/StatusBadge'
import { EmptyState } from '../ui/PageState'
import { formatDate } from './formatDate'

export function RequestTable({ requests, details = {}, compact = false }: {
  requests: UnlearningRequest[]
  details?: Record<string, { experiment: { affected_shard: number; affected_slice: number; unlearning_time: number } | null }>
  compact?: boolean
}) {
  if (!requests.length) {
    return <EmptyState title="No unlearning requests" description="Deletion requests will appear here after they are submitted." />
  }
  return (
    <div className="table-scroll">
      <table className="data-table">
        <thead><tr>
          <th>Request</th><th>Sample</th><th>Status</th>
          {!compact && <><th>Location</th><th>Runtime</th></>}
          <th>Created</th><th aria-label="Open" />
        </tr></thead>
        <tbody>
          {requests.map((request) => {
            const experiment = details[request.id]?.experiment
            return (
              <tr key={request.id}>
                <td><Link className="request-id" to={`/history/${request.id}`}>{request.id.slice(0, 8)}<ArrowUpRight size={13} /></Link></td>
                <td><span className="sample-cell">#{request.sample_id}</span></td>
                <td><StatusBadge status={request.status} /></td>
                {!compact && <>
                  <td>{experiment ? <span className="location-cell">S{experiment.affected_shard} <span>·</span> Sl{experiment.affected_slice}</span> : <span className="muted">—</span>}</td>
                  <td>{experiment ? `${experiment.unlearning_time.toFixed(3)}s` : <span className="muted">—</span>}</td>
                </>}
                <td><span className="date-cell"><Clock3 size={13} />{formatDate(request.created_at)}</span></td>
                <td><Link className="row-arrow" to={`/history/${request.id}`} aria-label={`View request ${request.id}`}><ArrowUpRight size={16} /></Link></td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
