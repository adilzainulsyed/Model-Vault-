import { useEffect, useState } from 'react'
import { ArrowLeft, Boxes, Clock3, Database, GitBranch, RotateCcw } from 'lucide-react'
import { Link, useParams } from 'react-router-dom'
import { PageHeader } from '../components/ui/PageHeader'
import { ErrorState, LoadingState } from '../components/ui/PageState'
import { StatusBadge } from '../components/ui/StatusBadge'
import { formatDate } from '../components/history/formatDate'
import { useAppData } from '../context/appData'
import { getApiErrorMessage } from '../services/api'
import type { UnlearningDetailResponse } from '../types/api'

export function RequestDetail() {
  const { requestId = '' } = useParams()
  const { getRequestDetail } = useAppData()
  const [loadState, setLoadState] = useState<{
    requestId: string
    detail: UnlearningDetailResponse | null
    error: string
  }>({ requestId: '', detail: null, error: '' })

  useEffect(() => {
    let active = true
    getRequestDetail(requestId)
      .then((detail) => { if (active) setLoadState({ requestId, detail, error: '' }) })
      .catch((requestError: unknown) => {
        if (active) setLoadState({ requestId, detail: null, error: getApiErrorMessage(requestError) })
      })
    return () => { active = false }
  }, [getRequestDetail, requestId])

  const currentState = loadState.requestId === requestId ? loadState : null
  const detail = currentState?.detail ?? null
  const error = currentState?.error ?? ''
  const loading = !currentState

  return (
    <div className="page-stack">
      <PageHeader eyebrow="WORKSPACE / HISTORY / DETAIL" title="Request details" description="Inspect the request record, experiment metrics, and checkpoint metadata." action={<Link className="button button-secondary" to="/history"><ArrowLeft size={15} /> Back to history</Link>} />
      {loading && <LoadingState label="Loading request detail…" />}
      {error && <ErrorState message={error} />}
      {detail && (
        <>
          <section className="detail-summary panel">
            <div className="detail-summary-main"><div className="detail-icon"><GitBranch size={19} /></div><div><span className="eyebrow">REQUEST ID</span><h2 className="monospace">{detail.request.id}</h2><p>Sample #{detail.request.sample_id} <span>·</span> created {formatDate(detail.request.created_at)}</p></div></div>
            <StatusBadge status={detail.request.status} />
          </section>
          <div className="detail-grid">
            <section className="panel detail-panel">
              <div className="panel-heading"><div><h2>Experiment metrics</h2><p>Selective retraining results for this request.</p></div><span className="soft-icon violet"><Clock3 size={17} /></span></div>
              {detail.experiment ? <div className="detail-metrics">
                <DetailMetric label="Affected shard" value={`Shard ${detail.experiment.affected_shard}`} />
                <DetailMetric label="Affected slice" value={`Slice ${detail.experiment.affected_slice}`} />
                <DetailMetric label="Slices replayed" value={String(detail.experiment.replayed_slices)} />
                <DetailMetric label="Unlearning runtime" value={`${detail.experiment.unlearning_time.toFixed(4)} seconds`} />
                <DetailMetric label="Full retraining runtime" value={detail.experiment.full_retraining_time === null ? 'Not recorded for this request' : `${detail.experiment.full_retraining_time.toFixed(4)} seconds`} />
                <DetailMetric label="Speedup" value={detail.experiment.speedup === null ? 'Not recorded for this request' : `${detail.experiment.speedup.toFixed(2)}×`} />
              </div> : <div className="info-notice"><Database size={16} />No experiment metrics are associated with this request.</div>}
            </section>
            <section className="panel detail-panel">
              <div className="panel-heading"><div><h2>Checkpoint metadata</h2><p>Persisted model artifact for this run.</p></div><span className="soft-icon"><Boxes size={17} /></span></div>
              {detail.checkpoint_version ? <div className="checkpoint-info">
                <DetailMetric label="Version" value={detail.checkpoint_version.version_name} />
                <DetailMetric label="Created" value={formatDate(detail.checkpoint_version.created_at)} />
                <div className="path-field"><span>Original checkpoint path</span><code>{detail.checkpoint_version.original_checkpoint_path}</code></div>
                <div className="path-field"><span>Updated checkpoint path</span><code>{detail.checkpoint_version.updated_checkpoint_path}</code></div>
              </div> : <div className="info-notice"><Database size={16} />No checkpoint metadata is associated with this request.</div>}
            </section>
          </div>
          <div className="detail-foot"><span><Clock3 size={14} /> Completed: {formatDate(detail.request.completed_at)}</span><Link className="text-link" to="/analytics"><RotateCcw size={14} /> Open analytics</Link></div>
        </>
      )}
    </div>
  )
}

function DetailMetric({ label, value }: { label: string; value: string }) {
  return <div className="detail-metric"><span>{label}</span><strong>{value}</strong></div>
}
