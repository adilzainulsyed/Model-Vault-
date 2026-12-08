import { useState, type FormEvent } from 'react'
import { AlertTriangle, ArrowLeft, ArrowRight, Check, ChevronRight, CircleCheck, Clock3, Database, GitBranch, LoaderCircle, ShieldAlert, Sparkles } from 'lucide-react'
import { Link } from 'react-router-dom'
import { PageHeader } from '../components/ui/PageHeader'
import { useAppData } from '../context/appData'
import { apiService, getApiErrorMessage } from '../services/api'
import type { UnlearnResponse } from '../types/api'

interface CompletedRequest {
  result: UnlearnResponse
  requestId: string | null
}

export function Unlearning() {
  const { refreshHistory } = useAppData()
  const [sampleId, setSampleId] = useState('')
  const [validationError, setValidationError] = useState('')
  const [error, setError] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [confirming, setConfirming] = useState(false)
  const [completed, setCompleted] = useState<CompletedRequest | null>(null)

  function requestConfirmation(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError('')
    setValidationError('')
    const trimmed = sampleId.trim()
    if (!/^\d+$/.test(trimmed) || !Number.isSafeInteger(Number(trimmed))) {
      setValidationError('Enter a non-negative whole-number sample ID.')
      return
    }
    setCompleted(null)
    setConfirming(true)
  }

  async function submitRequest() {
    const parsedId = Number(sampleId.trim())
    setSubmitting(true)
    setConfirming(false)
    setError('')
    try {
      const result = await apiService.unlearn(parsedId)
      setCompleted({ result, requestId: null })
      setSampleId('')
      try {
        const history = await refreshHistory()
        const matchingRequest = history.find(
          (request) => request.sample_id === result.sample_id && request.status === 'success',
        )
        setCompleted({ result, requestId: matchingRequest?.id ?? null })
      } catch {
        setError('Deletion succeeded, but request history could not be refreshed. Use the History page to reload records.')
      }
    } catch (requestError) {
      setError(getApiErrorMessage(requestError))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="page-stack">
      <PageHeader
        eyebrow="WORKSPACE / UNLEARNING"
        title="Delete a training sample"
        description="Submit a sample ID to remove it from the trained model using selective SISA replay."
      />

      <div className="unlearning-layout">
        <div className="unlearning-main">
          <section className="panel deletion-panel">
            <div className="panel-heading">
              <div><h2>Deletion request</h2><p>Choose the training sample to remove from the model.</p></div>
              <span className="soft-icon violet"><GitBranch size={17} /></span>
            </div>
            <form onSubmit={requestConfirmation} noValidate>
              <label className="field-label" htmlFor="sample-id">Sample ID</label>
              <div className={`input-wrap ${validationError ? 'input-error' : ''}`}>
                <span className="input-prefix">#</span>
                <input
                  id="sample-id"
                  name="sample_id"
                  type="text"
                  inputMode="numeric"
                  autoComplete="off"
                  placeholder="e.g. 1250"
                  value={sampleId}
                  onChange={(event) => {
                    setSampleId(event.target.value)
                    setValidationError('')
                  }}
                  disabled={submitting}
                  aria-describedby={validationError ? 'sample-error' : 'sample-hint'}
                />
              </div>
              {validationError
                ? <p className="field-error" id="sample-error">{validationError}</p>
                : <p className="field-hint" id="sample-hint">Use the numeric sample ID from the training dataset. IDs must be non-negative integers.</p>}

              {error && <div className="error-state form-error" role="alert"><AlertTriangle size={18} /><span>{error}</span></div>}

              <div className="form-divider" />
              <div className="request-summary">
                <div><span className="summary-icon"><Database size={16} /></span><span>Method</span><strong>SISA selective replay</strong></div>
                <div><span className="summary-icon"><Sparkles size={16} /></span><span>Model topology</span><strong>5 shards × 5 slices</strong></div>
                <div><span className="summary-icon"><Clock3 size={16} /></span><span>Expected scope</span><strong>One shard only</strong></div>
              </div>
              <button type="submit" className="button button-primary submit-button" disabled={submitting || !sampleId.trim()}>
                {submitting ? <><LoaderCircle className="spin" size={16} /> Processing deletion…</> : <>Review deletion <ArrowRight size={16} /></>}
              </button>
              {submitting && <p className="submit-note">The model is replaying affected slices. Keep this page open while the request runs.</p>}
            </form>
          </section>

          {completed && (
            <section className="success-panel" aria-live="polite">
              <div className="success-heading"><span className="success-mark"><Check size={18} /></span><div><h2>Deletion completed</h2><p>Sample #{completed.result.sample_id} was successfully removed from the model.</p></div></div>
              <div className="result-grid">
                <Result label="Affected shard" value={`Shard ${completed.result.shard_id}`} />
                <Result label="Affected slice" value={`Slice ${completed.result.affected_slice}`} />
                <Result label="Slices replayed" value={String(completed.result.replayed_slices)} />
                <Result label="Runtime" value={`${completed.result.unlearning_time.toFixed(3)}s`} />
                <Result label="Checkpoint version" value={completed.result.checkpoint_version} />
              </div>
              <div className="success-actions">
                {completed.requestId
                  ? <Link to={`/history/${completed.requestId}`} className="text-link">View request details <ArrowRight size={15} /></Link>
                  : <span className="muted small-text">The response did not include a request ID; the history record could not be matched.</span>}
                <Link to="/analytics" className="text-link">View SISA analytics <ArrowRight size={15} /></Link>
              </div>
            </section>
          )}
        </div>

        <aside className="unlearning-aside">
          <section className="info-card">
            <div className="info-card-icon"><ShieldAlert size={18} /></div>
            <h3>Confirm before deleting</h3>
            <p>This action changes the model’s checkpoints and cannot be undone through the dashboard. Review the sample ID carefully.</p>
          </section>
          <section className="panel how-panel">
            <h3>What happens next?</h3>
            <ol className="steps-list">
              <li><span>01</span><div><strong>Locate the sample</strong><small>Resolve its shard and slice from the SISA partition.</small></div></li>
              <li><span>02</span><div><strong>Replay affected slices</strong><small>Retrain only that shard from the affected slice onward.</small></div></li>
              <li><span>03</span><div><strong>Persist a checkpoint</strong><small>Record the run, timing, and checkpoint metadata.</small></div></li>
            </ol>
          </section>
          <Link className="aside-link" to="/history"><ArrowLeft size={14} /> Browse previous requests <ChevronRight size={14} /></Link>
        </aside>
      </div>

      {confirming && (
        <div className="dialog-backdrop" role="presentation" onMouseDown={(event) => {
          if (event.target === event.currentTarget) setConfirming(false)
        }}>
          <section className="confirm-dialog" role="dialog" aria-modal="true" aria-labelledby="confirm-title">
            <div className="confirm-icon"><AlertTriangle size={21} /></div>
            <h2 id="confirm-title">Confirm sample deletion</h2>
            <p>You are about to remove <strong>sample #{sampleId}</strong> from the model. The affected shard will be replayed and a new checkpoint will be saved.</p>
            <div className="confirm-warning">This operation modifies model checkpoints and cannot be undone.</div>
            <div className="dialog-actions">
              <button className="button button-secondary" onClick={() => setConfirming(false)}>Cancel</button>
              <button className="button button-danger" onClick={() => void submitRequest()} disabled={submitting}>
                {submitting ? <LoaderCircle className="spin" size={16} /> : <CircleCheck size={16} />} Confirm deletion
              </button>
            </div>
          </section>
        </div>
      )}
    </div>
  )
}

function Result({ label, value }: { label: string; value: string }) {
  return <div className="result-item"><span>{label}</span><strong title={value}>{value}</strong></div>
}
