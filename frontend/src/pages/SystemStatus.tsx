import { useEffect } from 'react'
import { Activity, Check, Clock3, Database, Globe2, RefreshCw, Server, ShieldCheck, X } from 'lucide-react'
import { PageHeader } from '../components/ui/PageHeader'
import { useAppData } from '../context/appData'

export function SystemStatus() {
  const { connection, health, apiRoot, checkBackend } = useAppData()

  useEffect(() => {
    void checkBackend()
    const timer = window.setInterval(() => void checkBackend(), 15000)
    return () => window.clearInterval(timer)
  }, [checkBackend])

  const apiOnline = connection === 'connected'
  const databaseConnected = health?.database === 'connected'

  return (
    <div className="page-stack">
      <PageHeader eyebrow="WORKSPACE / SYSTEM" title="System status" description="Live availability and service health for your ModelVault environment." action={<button className="button button-secondary" onClick={() => void checkBackend()} disabled={connection === 'checking'}><RefreshCw size={15} className={connection === 'checking' ? 'spin' : ''} /> Check now</button>} />
      <div className="system-overview">
        <div className={`system-hero ${apiOnline ? 'system-hero-online' : ''}`}>
          <div className="system-hero-icon"><Activity size={20} /></div>
          <div><span>OVERALL SYSTEM</span><h2>{connection === 'checking' ? 'Checking services…' : apiOnline ? 'All services operational' : 'Service unavailable'}</h2><p>{connection === 'checking' ? 'Contacting FastAPI and checking database connectivity.' : apiOnline ? 'FastAPI and PostgreSQL are responding to health checks.' : 'The API did not respond. Verify the backend and database are running.'}</p></div>
          <span className={`system-state ${apiOnline ? 'state-online' : connection === 'checking' ? 'state-checking' : 'state-offline'}`}><i />{connection === 'connected' ? 'Operational' : connection === 'checking' ? 'Checking' : 'Offline'}</span>
        </div>
      </div>
      <div className="system-cards">
        <ServiceCard title="FastAPI service" description="HTTP API availability" value={connection === 'checking' ? 'Checking' : apiOnline ? 'Available' : 'Unavailable'} detail={apiRoot?.version ? `API version ${apiRoot.version}` : 'Version unavailable'} icon={Server} online={apiOnline} checking={connection === 'checking'} />
        <ServiceCard title="PostgreSQL database" description="Database connectivity" value={connection === 'checking' ? 'Checking' : databaseConnected ? 'Connected' : 'Unavailable'} detail={health?.database ?? 'No database health response'} icon={Database} online={databaseConnected} checking={connection === 'checking'} />
        <ServiceCard title="Frontend" description="Current dashboard session" value="Running" detail="React application is loaded in this browser" icon={Globe2} online />
      </div>
      <section className="panel status-detail-panel">
        <div className="panel-heading"><div><h2>Health check details</h2><p>Polled every 15 seconds while this page is open.</p></div><span className="soft-icon"><Clock3 size={17} /></span></div>
        <div className="status-detail-list">
          <div><span>FastAPI health endpoint</span><code>GET /health</code><Status online={apiOnline} checking={connection === 'checking'} /></div>
          <div><span>PostgreSQL</span><code>health.database</code><Status online={databaseConnected} checking={connection === 'checking'} /></div>
          <div><span>API version</span><code>{apiRoot?.version ?? '—'}</code><span className="status-detail-value">{apiRoot?.project ?? 'Awaiting API response'}</span></div>
          <div><span>Dashboard connection</span><code>React client</code><span className="status-detail-value status-success"><ShieldCheck size={14} /> Active</span></div>
        </div>
      </section>
      <p className="page-footnote">Status probes call the API root and <code>/health</code>. Polling stops automatically when you leave this page.</p>
    </div>
  )
}

function ServiceCard({ title, description, value, detail, icon: Icon, online, checking = false }: {
  title: string
  description: string
  value: string
  detail: string
  icon: typeof Server
  online: boolean
  checking?: boolean
}) {
  return <article className="panel service-card">
    <div className="service-card-top"><span className="service-icon"><Icon size={18} /></span><Status online={online} checking={checking} /></div>
    <div><span className="service-description">{description}</span><h3>{title}</h3></div>
    <strong className={online ? 'service-online-text' : ''}>{value}</strong><small>{detail}</small>
  </article>
}

function Status({ online, checking }: { online: boolean; checking: boolean }) {
  if (checking) return <span className="status-detail-value"><RefreshCw size={13} className="spin" /> Checking</span>
  return online
    ? <span className="status-detail-value status-success"><Check size={14} /> Healthy</span>
    : <span className="status-detail-value status-failed"><X size={14} /> Unavailable</span>
}
