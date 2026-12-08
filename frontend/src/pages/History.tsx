import { useMemo, useState } from 'react'
import { ChevronLeft, ChevronRight, RefreshCw, Search, SlidersHorizontal } from 'lucide-react'
import { PageHeader } from '../components/ui/PageHeader'
import { ErrorState, LoadingState } from '../components/ui/PageState'
import { RequestTable } from '../components/history/RequestTable'
import { useAppData } from '../context/appData'

const pageSize = 10

export function History() {
  const { requests, historyLoading, historyError, refreshHistory, details } = useAppData()
  const [search, setSearch] = useState('')
  const [status, setStatus] = useState('all')
  const [page, setPage] = useState(1)

  const filtered = useMemo(() => requests
    .filter((request) => status === 'all' || request.status === status)
    .filter((request) => {
      const query = search.trim().toLowerCase()
      return !query || request.id.toLowerCase().includes(query) || String(request.sample_id).includes(query)
    })
    .sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime()),
  [requests, search, status])
  const pageCount = Math.max(1, Math.ceil(filtered.length / pageSize))
  const visible = filtered.slice((page - 1) * pageSize, page * pageSize)

  return (
    <div className="page-stack">
      <PageHeader eyebrow="WORKSPACE / HISTORY" title="Experiment history" description="Browse and inspect recorded unlearning runs." />
      {historyError && <ErrorState message={historyError} onRetry={() => void refreshHistory().catch(() => undefined)} />}
      <section className="panel history-panel">
        <div className="history-toolbar">
          <div className="search-field"><Search size={16} /><input value={search} onChange={(event) => { setSearch(event.target.value); setPage(1) }} placeholder="Search sample ID or request ID" aria-label="Search sample or request ID" /></div>
          <div className="toolbar-right">
            <label className="filter-field"><SlidersHorizontal size={15} /><select value={status} onChange={(event) => { setStatus(event.target.value); setPage(1) }} aria-label="Filter by status"><option value="all">All statuses</option><option value="success">Success</option><option value="failed">Failed</option><option value="pending">Pending</option></select></label>
            <button className="button button-secondary button-small" onClick={() => void refreshHistory().catch(() => undefined)} disabled={historyLoading}><RefreshCw size={14} className={historyLoading ? 'spin' : ''} /> Refresh</button>
          </div>
        </div>
        {historyLoading ? <LoadingState label="Loading experiment history…" /> : (
          <>
            {historyError
              ? <div className="empty-state"><strong>History unavailable</strong><p>Connect to FastAPI, then retry to load recorded requests.</p></div>
              : <RequestTable requests={visible} details={details} />}
            {filtered.length > 0 && <div className="pagination">
              <span>Showing <strong>{(page - 1) * pageSize + 1}–{Math.min(page * pageSize, filtered.length)}</strong> of <strong>{filtered.length}</strong></span>
              <div className="pagination-buttons">
                <button className="icon-button" disabled={page <= 1} onClick={() => setPage((current) => current - 1)} aria-label="Previous page"><ChevronLeft size={17} /></button>
                <span>Page {page} of {pageCount}</span>
                <button className="icon-button" disabled={page >= pageCount} onClick={() => setPage((current) => current + 1)} aria-label="Next page"><ChevronRight size={17} /></button>
              </div>
            </div>}
          </>
        )}
      </section>
      <p className="page-footnote">Request timings and affected shard/slice values are loaded from each request’s detail record.</p>
    </div>
  )
}
