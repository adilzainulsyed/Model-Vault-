import { useState } from 'react'
import { NavLink, Outlet } from 'react-router-dom'
import {
  Activity,
  Boxes,
  ChevronDown,
  Command,
  Database,
  GitBranch,
  LayoutDashboard,
  Menu,
  Moon,
  Sun,
  X,
} from 'lucide-react'
import { useAppData } from '../../context/appData'

const navigation = [
  { label: 'Overview', to: '/', icon: LayoutDashboard, end: true },
  { label: 'Unlearning', to: '/unlearning', icon: GitBranch },
  { label: 'Experiment History', to: '/history', icon: Activity },
  { label: 'Analytics', to: '/analytics', icon: Boxes },
  { label: 'System Status', to: '/system', icon: Database },
]

export function AppShell() {
  const { connection, requests } = useAppData()
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [lightTheme, setLightTheme] = useState(() => {
    const isLight = localStorage.getItem('modelvault-theme') === 'light'
    if (isLight) document.documentElement.dataset.theme = 'light'
    return isLight
  })

  function toggleTheme() {
    const next = !lightTheme
    setLightTheme(next)
    document.documentElement.dataset.theme = next ? 'light' : 'dark'
    localStorage.setItem('modelvault-theme', next ? 'light' : 'dark')
  }

  return (
    <div className="app-shell">
      {sidebarOpen && <button className="mobile-scrim" aria-label="Close navigation" onClick={() => setSidebarOpen(false)} />}
      <aside className={`sidebar ${sidebarOpen ? 'sidebar-open' : ''}`}>
        <div className="brand">
          <div className="brand-mark"><Command size={19} strokeWidth={2.2} /></div>
          <div className="brand-name">Model<span>Vault</span><small>SISA WORKBENCH</small></div>
          <button className="icon-button mobile-close" onClick={() => setSidebarOpen(false)} aria-label="Close navigation"><X size={18} /></button>
        </div>

        <div className="sidebar-caption">WORKSPACE</div>
        <nav className="sidebar-nav" aria-label="Main navigation">
          {navigation.map(({ label, to, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              onClick={() => setSidebarOpen(false)}
              className={({ isActive }) => `nav-link ${isActive ? 'nav-link-active' : ''}`}
            >
              <Icon size={17} strokeWidth={1.8} />
              <span>{label}</span>
              {label === 'Experiment History' && <span className="nav-count">{requests.length}</span>}
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-config">
            <div className="config-icon"><Boxes size={16} /></div>
            <div><span>SISA CONFIGURATION</span><strong>5 shards <i>·</i> 5 slices</strong></div>
            <ChevronDown size={14} className="config-chevron" />
          </div>
          <div className="sidebar-footnote"><span className="live-dot" /> ModelVault API <span className="version-label">v1</span></div>
        </div>
      </aside>

      <div className="main-column">
        <header className="topbar">
          <div className="topbar-left">
            <button className="icon-button mobile-menu" onClick={() => setSidebarOpen(true)} aria-label="Open navigation"><Menu size={19} /></button>
            <div className="breadcrumb"><span>ModelVault</span><span className="breadcrumb-slash">/</span><strong>Workspace</strong></div>
          </div>
          <div className="topbar-right">
            <div className={`connection-indicator connection-${connection}`}>
              <span className="connection-dot" />
              <span>{connection === 'connected' ? 'API connected' : connection === 'checking' ? 'Connecting' : 'API offline'}</span>
            </div>
            <div className="topbar-config"><Boxes size={15} /><span>5 × 5 SISA</span></div>
            <button className="icon-button theme-toggle" onClick={toggleTheme} title="Toggle theme" aria-label="Toggle theme">
              {lightTheme ? <Moon size={17} /> : <Sun size={17} />}
            </button>
          </div>
        </header>
        <main className="main-content"><Outlet /></main>
        <footer className="app-footer"><span>ModelVault</span><span>SISA-based machine unlearning</span><span>Developer workspace</span></footer>
      </div>
    </div>
  )
}
