import { useState } from 'react'
import { NavLink, Outlet, useNavigate } from 'react-router-dom'
import { useAuth } from '../context/AuthContext'
import ChangePasswordModal from './ChangePasswordModal'

const navItems = [
  { to: '/', label: '總覽', icon: '📊' },
  { to: '/stocks', label: '股票查詢', icon: '🔍' },
  { to: '/watchlist', label: '監控清單', icon: '⭐' },
  { to: '/ml', label: 'AI 選股', icon: '🧠' },
  { to: '/reports', label: 'GPT 報告', icon: '🤖' },
  { to: '/status', label: '系統狀態', icon: '⚙️' },
]

const adminNavItems = [
  { to: '/admin/users', label: '使用者管理', icon: '👥' },
]

export default function Layout() {
  const { username, role, logout } = useAuth()
  const navigate = useNavigate()
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [showChangePw, setShowChangePw] = useState(false)

  const handleLogout = async () => {
    await logout()
    navigate('/login', { replace: true })
  }

  const linkCls = ({ isActive }: { isActive: boolean }) =>
    `flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm transition ${
      isActive
        ? 'bg-blue-600 text-white font-medium'
        : 'text-slate-400 hover:bg-slate-800 hover:text-white'
    }`

  return (
    <div className="min-h-screen bg-slate-50 flex">

      {sidebarOpen && (
        <div
          className="fixed inset-0 bg-black/50 z-20 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* 側欄 */}
      <aside className={`
        fixed lg:static inset-y-0 left-0 z-30
        w-56 bg-slate-900 text-white flex flex-col shrink-0
        transition-transform duration-200 ease-in-out
        ${sidebarOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'}
      `}>

        {/* Logo */}
        <div className="px-6 py-5 border-b border-slate-700">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 bg-blue-600 rounded-lg flex items-center justify-center font-bold text-sm">
              T
            </div>
            <div>
              <div className="font-semibold text-sm">TSIA</div>
              <div className="text-slate-400 text-xs">股票分析系統</div>
            </div>
          </div>
        </div>

        {/* 主導覽 */}
        <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
          {navItems.map(item => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === '/'}
              onClick={() => setSidebarOpen(false)}
              className={linkCls}
            >
              <span>{item.icon}</span>
              <span>{item.label}</span>
            </NavLink>
          ))}

          {/* 管理員專屬 */}
          {role === 'admin' && (
            <>
              <div className="pt-3 pb-1 px-3">
                <span className="text-slate-600 text-xs uppercase tracking-wider">管理</span>
              </div>
              {adminNavItems.map(item => (
                <NavLink
                  key={item.to}
                  to={item.to}
                  onClick={() => setSidebarOpen(false)}
                  className={linkCls}
                >
                  <span>{item.icon}</span>
                  <span>{item.label}</span>
                </NavLink>
              ))}
            </>
          )}
        </nav>

        {/* 使用者資訊 */}
        <div className="px-4 py-4 border-t border-slate-700">
          <div className="flex items-center justify-between mb-2">
            <div className="flex items-center gap-2 min-w-0">
              <div className="w-7 h-7 bg-blue-500 rounded-full flex items-center justify-center text-xs font-bold shrink-0">
                {username?.[0]?.toUpperCase()}
              </div>
              <div className="min-w-0">
                <div className="text-slate-300 text-sm truncate">{username}</div>
                <div className="text-slate-500 text-xs">{role === 'admin' ? '管理員' : '一般'}</div>
              </div>
            </div>
            <button
              onClick={handleLogout}
              title="登出"
              className="text-slate-500 hover:text-white transition p-1 rounded shrink-0"
            >
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                  d="M17 16l4-4m0 0l-4-4m4 4H7m6 4v1a3 3 0 01-3 3H6a3 3 0 01-3-3V7a3 3 0 013-3h4a3 3 0 013 3v1" />
              </svg>
            </button>
          </div>
          <button
            onClick={() => setShowChangePw(true)}
            className="w-full text-left text-xs text-slate-500 hover:text-slate-300 transition py-1"
          >
            修改密碼
          </button>
        </div>
      </aside>

      {/* 主內容 */}
      <div className="flex-1 flex flex-col min-w-0">
        <div className="lg:hidden sticky top-0 z-10 bg-white border-b border-slate-200 px-4 py-3 flex items-center gap-3">
          <button
            onClick={() => setSidebarOpen(true)}
            className="p-1.5 rounded-md text-slate-500 hover:bg-slate-100 hover:text-slate-800 transition"
          >
            <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 6h16M4 12h16M4 18h16" />
            </svg>
          </button>
          <span className="font-semibold text-slate-800 text-sm">TSIA</span>
        </div>

        <main className="flex-1 overflow-auto">
          <Outlet />
        </main>
      </div>

      {showChangePw && <ChangePasswordModal onClose={() => setShowChangePw(false)} />}
    </div>
  )
}
