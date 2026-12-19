import { useCallback, useEffect, useState } from 'react'
import { fetchSettings } from './api'
import { BotIcon, FileTextIcon, MessageSquareIcon, SettingsIcon } from './components/Icons'
import AgentPage from './pages/AgentPage'
import ChatPage from './pages/ChatPage'
import DocumentsPage from './pages/DocumentsPage'
import SettingsPage from './pages/SettingsPage'
import type { AppSettings, NavPage } from './types'

const NAV_ITEMS: { id: NavPage; label: string; icon: typeof FileTextIcon }[] = [
  { id: 'documents', label: 'Documents', icon: FileTextIcon },
  { id: 'chat', label: 'Chat', icon: MessageSquareIcon },
  { id: 'agent', label: 'Agent', icon: BotIcon },
  { id: 'settings', label: 'Settings', icon: SettingsIcon },
]

function initialPage(): NavPage {
  const hash = window.location.hash.replace('#', '')
  if (hash === 'documents' || hash === 'chat' || hash === 'agent' || hash === 'settings') {
    return hash
  }
  return 'documents'
}

export default function App() {
  const [activePage, setActivePage] = useState<NavPage>(initialPage)
  const [companyName, setCompanyName] = useState('Enterprise')

  const handleSettingsUpdated = useCallback((settings: AppSettings) => {
    setCompanyName(settings.company_name)
  }, [])

  useEffect(() => {
    void fetchSettings()
      .then((data) => setCompanyName(data.company_name))
      .catch(() => {
        // Keep default brand label if backend is offline
      })
  }, [])

  const navigate = (page: NavPage) => {
    setActivePage(page)
    window.location.hash = page
  }

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 md:flex-row">
      {/* Sidebar */}
      <aside className="flex shrink-0 flex-col border-b border-slate-200 bg-white md:w-64 md:border-r md:border-b-0">
        <div className="border-b border-slate-100 px-5 py-5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-600 text-sm font-bold text-white shadow-xs">
              {companyName.slice(0, 1).toUpperCase()}
            </div>
            <div className="min-w-0">
              <div className="truncate text-sm font-semibold text-slate-900">{companyName}</div>
              <div className="text-xs text-slate-500">Knowledge Assistant</div>
            </div>
          </div>
        </div>

        <nav className="flex gap-1 overflow-x-auto p-3 md:flex-col md:overflow-visible">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const active = activePage === id
            return (
              <button
                key={id}
                type="button"
                onClick={() => navigate(id)}
                className={`flex items-center gap-3 rounded-lg px-3.5 py-2.5 text-sm font-medium whitespace-nowrap transition ${
                  active
                    ? 'bg-indigo-50 text-indigo-700'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`}
              >
                <Icon className={`h-4 w-4 ${active ? 'text-indigo-600' : 'text-slate-400'}`} />
                {label}
              </button>
            )
          })}
        </nav>
      </aside>

      {/* Main Content */}
      <main className="flex-1 p-5 md:p-8">
        {activePage === 'documents' && <DocumentsPage />}
        {activePage === 'chat' && <ChatPage companyName={companyName} />}
        {activePage === 'agent' && <AgentPage />}
        {activePage === 'settings' && (
          <SettingsPage onSettingsUpdated={handleSettingsUpdated} />
        )}
      </main>
    </div>
  )
}
