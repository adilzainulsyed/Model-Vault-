import { useEffect, useMemo, useState } from 'react'
import { Activity, ArrowRight, Boxes, CircleCheck, CircleX, Clock3, Plus, Sparkles } from 'lucide-react'
import { Link } from 'react-router-dom'
import { PageHeader } from '../components/ui/PageHeader'
import { ErrorState, LoadingState } from '../components/ui/PageState'
import { MetricCard } from '../components/dashboard/MetricCard'
import { RequestTable } from '../components/history/RequestTable'
import { useAppData } from '../context/appData'

export function Overview() {
  const { requests, historyLoading, historyError, refreshHistory, details, getRequestDetail } = useAppData()
  const successfulIds = useMemo(
    () => requests.filter((request) => request.status === 'success').map((request) => request.id),
    [requests],
  )
  const missingIds = successfulIds.filter((id) => !details[id])
  const missingIdsKey = missingIds.join('|')
  const successfulIdsKey = successfulIds.join('|')
  const [detailLoadsResolvedFor, setDetailLoadsResolvedFor] = useState('')

  useEffect(() => {
    if (missingIdsKey) {
      void Promise.allSettled(missingIdsKey.split('|').map((id) => getRequestDetail(id)))
        .then(() => setDetailLoadsResolvedFor(successfulIdsKey))
    }
  }, [getRequestDetail, missingIdsKey, successfulIdsKey])

  const runtimes = successfulIds
    .map((id) => details[id]?.experiment?.unlearning_time)
    .filter((value): value is number => typeof value === 'number')
  const average = runtimes.length ? `${(runtimes.reduce((sum, value) => sum + value, 0) / runtimes.length).toFixed(3)}s` : '—'
  const successCount = requests.filter((request) => request.status === 'success').length
  const failedCount = requests.filter((request) => request.status === 'failed').length
  const metricsLoading = missingIds.length > 0 && detailLoadsResolvedFor !== successfulIdsKey

  return (
    <div className="page-stack">
      <PageHeader
        eyebrow="WORKSPACE / OVERVIEW"
        title="Overview"
        description="A live view of your SISA unlearning pipeline and recent deletion activity."
        action={<Link className="button button-primary" to="/unlearning"><Plus size={16} /> New deletion request</Link>}
      />

      {historyError && <ErrorState message={historyError} onRetry={() => void refreshHistory().catch(() => undefined)} />}
      <section className="metric-grid" aria-label="Unlearning metrics">
        <MetricCard label="Total requests" value={historyLoading ? '…' : historyError ? '—' : requests.length} note="All recorded requests" icon={Activity} />
        <MetricCard label="Successful" value={historyLoading ? '…' : historyError ? '—' : successCount} note="Completed deletions" icon={CircleCheck} accent="green" />
        <MetricCard label="Failed" value={historyLoading ? '…' : historyError ? '—' : failedCount} note="Requests not completed" icon={CircleX} accent="amber" />
        <MetricCard label="Avg. unlearning time" value={historyLoading || metricsLoading ? '…' : average} note={`${runtimes.length} of ${successfulIds.length} successful runs with timing data`} icon={Clock3} accent="violet" />
        <MetricCard label="Shards" value="5" note="Isolated model partitions" icon={Boxes} />
        <MetricCard label="Slices / shard" value="5" note="Sequential checkpoints" icon={Sparkles} accent="violet" />
      </section>

      <section className="panel">
        <div className="panel-heading">
          <div><h2>Recent requests</h2><p>Latest deletion activity recorded by the API.</p></div>
          <Link className="text-link" to="/history">View history <ArrowRight size={15} /></Link>
        </div>
        {historyLoading ? <LoadingState label="Loading request history…" /> : historyError ? (
          <div className="empty-state"><strong>History unavailable</strong><p>Connect to FastAPI to load recorded requests.</p></div>
        ) : (
          <RequestTable requests={requests.slice(0, 6)} details={details} compact />
        )}
      </section>

      <div className="overview-lower">
        <section className="panel activity-panel">
          <div className="panel-heading">
            <div><h2>System activity</h2><p>Current workspace configuration</p></div>
            <span className="soft-icon"><Activity size={17} /></span>
          </div>
          <div className="activity-list">
            <div className="activity-item"><span className="activity-check"><CircleCheck size={15} /></span><div><strong>{historyError ? 'API history unavailable' : 'API history synchronized'}</strong><small>{historyError ? 'Connect to FastAPI to load request records' : `${requests.length} request records available`}</small></div><span className="activity-time">{historyError ? 'Offline' : 'Live'}</span></div>
            <div className="activity-item"><span className="activity-check"><Boxes size={15} /></span><div><strong>SISA topology loaded</strong><small>5 shards · 5 slices per shard</small></div><span className="activity-time">Ready</span></div>
            <div className="activity-item"><span className="activity-check"><Clock3 size={15} /></span><div><strong>Run metrics</strong><small>{historyError ? 'Waiting for backend connection' : 'Runtime values load from request detail records'}</small></div><span className="activity-time">{runtimes.length} loaded</span></div>
          </div>
        </section>
        <section className="callout-card">
          <div className="callout-top"><span className="callout-icon"><Sparkles size={17} /></span><span>SELECTIVE RETRAINING</span></div>
          <h2>Remove a sample<br />with SISA precision.</h2>
          <p>Replay only the affected shard’s slices instead of retraining the full model.</p>
          <Link to="/unlearning" className="callout-link">Start a deletion <ArrowRight size={15} /></Link>
          <div className="callout-decoration"><span /><span /><span /></div>
        </section>
      </div>
    </div>
  )
}
