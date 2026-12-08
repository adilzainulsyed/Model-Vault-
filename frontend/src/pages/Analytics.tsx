import { useEffect, useMemo, useState } from 'react'
import { Activity, ArrowRight, BarChart3, Boxes, Clock3, Gauge, Layers3, Zap } from 'lucide-react'
import {
  Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from 'recharts'
import { Link } from 'react-router-dom'
import { PageHeader } from '../components/ui/PageHeader'
import { EmptyState, ErrorState, LoadingState } from '../components/ui/PageState'
import { useAppData } from '../context/appData'
import { getApiErrorMessage } from '../services/api'
import type { UnlearningDetailResponse } from '../types/api'

export function Analytics() {
  const { requests, benchmark, benchmarkLoading, benchmarkError, refreshBenchmark, getRequestDetail } = useAppData()
  const [selectedId, setSelectedId] = useState('')
  const [detailState, setDetailState] = useState<{
    requestId: string
    detail: UnlearningDetailResponse | null
    error: string
  }>({ requestId: '', detail: null, error: '' })
  const selectedRequestId = selectedId || requests[0]?.id || ''

  useEffect(() => {
    if (!selectedRequestId) return
    let active = true
    getRequestDetail(selectedRequestId)
      .then((detail) => { if (active) setDetailState({ requestId: selectedRequestId, detail, error: '' }) })
      .catch((error: unknown) => {
        if (active) setDetailState({ requestId: selectedRequestId, detail: null, error: getApiErrorMessage(error) })
      })
    return () => { active = false }
  }, [getRequestDetail, selectedRequestId])

  const currentDetailState = detailState.requestId === selectedRequestId ? detailState : null
  const selectedDetail = currentDetailState?.detail ?? null
  const detailError = currentDetailState?.error ?? ''
  const detailLoading = Boolean(selectedRequestId && !currentDetailState)

  const successful = requests.filter((request) => request.status === 'success')
  const runtimeData = benchmark &&
    typeof benchmark.selective_unlearning_time === 'number' &&
    typeof benchmark.full_retraining_time === 'number'
    ? [
      { method: 'Selective unlearning', seconds: benchmark.selective_unlearning_time, color: '#728bff' },
      { method: 'Full retraining', seconds: benchmark.full_retraining_time, color: '#8b72e8' },
    ]
    : []
  const activityData = useMemo(() => {
    const counts = new Map<string, number>()
    for (const request of requests) {
      const date = new Date(request.created_at)
      if (!Number.isNaN(date.getTime())) {
        const key = date.toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
        counts.set(key, (counts.get(key) ?? 0) + 1)
      }
    }
    return [...counts.entries()].reverse().map(([date, count]) => ({ date, count }))
  }, [requests])

  return (
    <div className="page-stack">
      <PageHeader eyebrow="WORKSPACE / ANALYTICS" title="SISA analytics" description="Inspect shard-level replay scope and the measured Day 2 benchmark." />

      <section className="panel architecture-panel">
        <div className="panel-heading architecture-heading">
          <div><h2>Shard &amp; slice topology</h2><p>5 isolated shards · 5 sequential slices in each shard</p></div>
          <div className="select-wrap">
            <label htmlFor="visualized-request">Visualize request</label>
            <select id="visualized-request" value={selectedRequestId} onChange={(event) => setSelectedId(event.target.value)} disabled={!requests.length}>
              {!requests.length && <option value="">No requests available</option>}
              {requests.map((request) => <option value={request.id} key={request.id}>#{request.sample_id} · {request.status} · {request.id.slice(0, 8)}</option>)}
            </select>
          </div>
        </div>

        {detailLoading && <LoadingState label="Loading request mapping…" />}
        {detailError && <ErrorState message={detailError} />}
        {!requests.length && <EmptyState title="No request to visualize" description="A SISA mapping will appear when the API has an unlearning request." />}
        {selectedDetail?.experiment && (
          <div className="topology-meta">
            <span className="topology-tag"><span className="topology-dot affected-dot" /> Shard {selectedDetail.experiment.affected_shard}</span>
            <span className="topology-tag"><span className="topology-dot slice-dot" /> Slice {selectedDetail.experiment.affected_slice}</span>
            <span className="topology-tag"><span className="topology-dot replay-dot" /> {selectedDetail.experiment.replayed_slices} slice{selectedDetail.experiment.replayed_slices === 1 ? '' : 's'} replayed</span>
            <span className="topology-sample">Sample #{selectedDetail.request.sample_id}</span>
          </div>
        )}
        {selectedDetail && !selectedDetail.experiment && <div className="info-notice"><Boxes size={16} />This request has no experiment metadata. Its shard/slice mapping is not available, so no cells are highlighted.</div>}
        {!selectedDetail && !detailLoading && requests.length > 0 && !detailError && <div className="info-notice"><Boxes size={16} />Select a request to load its actual shard and slice mapping.</div>}

        <div className="sisa-grid-wrap">
          <div className="slice-axis"><span>SHARD</span><div>{[0, 1, 2, 3, 4].map((slice) => <span key={slice}>SLICE {slice}</span>)}</div></div>
          <div className="sisa-grid">
            {[0, 1, 2, 3, 4].map((shard) => {
              const experiment = selectedDetail?.experiment
              const isAffectedShard = experiment?.affected_shard === shard
              return (
                <div className="shard-row" key={shard}>
                  <div className={`shard-label ${isAffectedShard ? 'shard-label-affected' : ''}`}><Layers3 size={14} /><span>Shard {shard}</span>{isAffectedShard && <span className="shard-label-mark">ACTIVE</span>}</div>
                  <div className="slice-cells">
                    {[0, 1, 2, 3, 4].map((slice) => {
                      let kind = 'slice-unaffected'
                      if (isAffectedShard && experiment?.affected_slice === slice) kind = 'slice-affected'
                      else if (isAffectedShard && experiment && slice > experiment.affected_slice && slice < experiment.affected_slice + experiment.replayed_slices) kind = 'slice-replayed'
                      else if (isAffectedShard) kind = 'slice-same-shard'
                      return <div key={slice} className={`slice-cell ${kind}`} title={`Shard ${shard}, slice ${slice}${kind === 'slice-affected' ? ' — affected' : kind === 'slice-replayed' ? ' — replayed' : ''}`}><span>{slice}</span>{kind === 'slice-affected' && <small>AFFECTED</small>}{kind === 'slice-replayed' && <small>REPLAYED</small>}</div>
                    })}
                  </div>
                </div>
              )
            })}
          </div>
        </div>
        <div className="legend">
          <span><i className="legend-square legend-affected" />Affected slice</span>
          <span><i className="legend-square legend-replayed" />Replayed subsequent slice</span>
          <span><i className="legend-square legend-unaffected" />Unaffected</span>
          <span className="legend-note">Mappings are read from the selected request’s detail record.</span>
        </div>
      </section>

      <div className="analytics-grid">
        <section className="panel benchmark-panel">
          <div className="panel-heading">
            <div><h2>Runtime comparison</h2><p>Day 2 benchmark · selective unlearning vs full retraining</p></div>
            <span className="benchmark-badge"><BarChart3 size={13} /> DAY 2</span>
          </div>
          {benchmarkLoading ? <LoadingState label="Loading benchmark…" /> : benchmarkError ? <ErrorState message={benchmarkError} onRetry={() => void refreshBenchmark()} /> : runtimeData.length ? (
            <>
              <div className="chart-container benchmark-chart">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={runtimeData} margin={{ top: 16, right: 12, left: 0, bottom: 4 }} barSize={42}>
                    <CartesianGrid strokeDasharray="3 5" vertical={false} stroke="var(--chart-grid)" />
                    <XAxis dataKey="method" tick={{ fill: 'var(--text-muted)', fontSize: 11 }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fill: 'var(--text-muted)', fontSize: 11 }} axisLine={false} tickLine={false} unit="s" width={42} />
                    <Tooltip formatter={(value) => [`${Number(value).toFixed(4)} s`, 'Runtime']} contentStyle={{ background: 'var(--surface-raised)', border: '1px solid var(--border)', borderRadius: 9, color: 'var(--text-primary)' }} />
                    <Bar dataKey="seconds" radius={[5, 5, 0, 0]}>{runtimeData.map((item) => <Cell key={item.method} fill={item.color} />)}</Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="benchmark-numbers">
                <div><span>Selective unlearning</span><strong>{benchmark?.selective_unlearning_time?.toFixed(4)}<small> sec</small></strong></div>
                <div><span>Full retraining</span><strong>{benchmark?.full_retraining_time?.toFixed(4)}<small> sec</small></strong></div>
                <div className="speedup-number"><span>Measured speedup</span><strong><Zap size={15} />{typeof benchmark?.speedup === 'number' ? `${benchmark.speedup.toFixed(2)}×` : '—'}</strong></div>
              </div>
            </>
          ) : <EmptyState title="Runtime comparison unavailable" description="The latest experiment response does not include both measured runtimes." />}
          <p className="benchmark-footnote">These values are from the Day 2 benchmark. They do not imply that each API deletion request runs a full retraining comparison.</p>
        </section>

        <section className="panel activity-chart-panel">
          <div className="panel-heading"><div><h2>Unlearning activity</h2><p>Requests created over time</p></div><span className="soft-icon"><Activity size={17} /></span></div>
          {activityData.length ? <div className="chart-container activity-chart">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={activityData} margin={{ top: 8, right: 14, left: -18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 5" vertical={false} stroke="var(--chart-grid)" />
                <XAxis dataKey="date" tick={{ fill: 'var(--text-muted)', fontSize: 10 }} axisLine={false} tickLine={false} />
                <YAxis allowDecimals={false} tick={{ fill: 'var(--text-muted)', fontSize: 10 }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={{ background: 'var(--surface-raised)', border: '1px solid var(--border)', borderRadius: 9, color: 'var(--text-primary)' }} />
                <Line type="monotone" dataKey="count" name="Requests" stroke="#728bff" strokeWidth={2.5} dot={{ fill: '#728bff', stroke: 'var(--surface)', strokeWidth: 2, r: 4 }} activeDot={{ r: 6 }} />
              </LineChart>
            </ResponsiveContainer>
          </div> : <EmptyState title="No activity yet" description="Timestamped requests will appear here." />}
          <div className="activity-chart-foot"><span><span className="chart-dot" />Requests created</span><span>{requests.length} total</span></div>
        </section>
      </div>

      {benchmark && (typeof benchmark.unlearned_accuracy === 'number' || typeof benchmark.deleted_sample_probability_difference === 'number' || typeof benchmark.mean_probability_difference === 'number') && (
        <section className="panel benchmark-metrics-panel">
          <div className="panel-heading"><div><h2>Day 2 model quality metrics</h2><p>Only values supplied by the experiment response are shown.</p></div><span className="soft-icon violet"><Gauge size={17} /></span></div>
          <div className="quality-metrics">
            {typeof benchmark.unlearned_accuracy === 'number' && <QualityMetric label="Unlearned accuracy" value={`${benchmark.unlearned_accuracy}%`} />}
            {typeof benchmark.reference_accuracy === 'number' && <QualityMetric label="Reference accuracy" value={`${benchmark.reference_accuracy}%`} />}
            {typeof benchmark.deleted_sample_probability_difference === 'number' && <QualityMetric label="Deleted sample probability Δ" value={benchmark.deleted_sample_probability_difference.toFixed(4)} />}
            {typeof benchmark.mean_probability_difference === 'number' && <QualityMetric label="Mean probability Δ" value={benchmark.mean_probability_difference.toFixed(4)} />}
          </div>
        </section>
      )}

      <div className="analytics-record-link"><span><Clock3 size={15} />Individual API runs do not include a full-retraining measurement.</span><Link className="text-link" to="/history">Inspect request records <ArrowRight size={14} /></Link></div>
      <span className="sr-only">{successful.length} successful API runs</span>
    </div>
  )
}

function QualityMetric({ label, value }: { label: string; value: string }) {
  return <div className="quality-metric"><span>{label}</span><strong>{value}</strong></div>
}
