import { useState } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import {
  listUsers, createUser, updateUser, deleteUser,
  resetPassword, unlockUser, User,
} from '../api/users'

export default function UserManagement() {
  const qc = useQueryClient()
  const { data: users = [], isLoading, error } = useQuery({
    queryKey: ['admin-users'],
    queryFn: listUsers,
  })

  const [showCreate, setShowCreate] = useState(false)
  const [resetTarget, setResetTarget] = useState<User | null>(null)
  const [deleteTarget, setDeleteTarget] = useState<User | null>(null)

  const invalidate = () => qc.invalidateQueries({ queryKey: ['admin-users'] })

  const mutToggleActive = useMutation({
    mutationFn: ({ id, is_active }: { id: number; is_active: boolean }) =>
      updateUser(id, { is_active }),
    onSuccess: invalidate,
  })

  const mutToggleRole = useMutation({
    mutationFn: ({ id, role }: { id: number; role: 'admin' | 'viewer' }) =>
      updateUser(id, { role }),
    onSuccess: invalidate,
  })

  const mutUnlock = useMutation({
    mutationFn: (id: number) => unlockUser(id),
    onSuccess: invalidate,
  })

  const mutDelete = useMutation({
    mutationFn: (id: number) => deleteUser(id),
    onSuccess: () => { setDeleteTarget(null); invalidate() },
  })

  const isLocked = (u: User) =>
    !!u.locked_until && new Date(u.locked_until) > new Date()

  if (isLoading) return <div className="p-8 text-slate-500">載入中...</div>
  if (error)     return <div className="p-8 text-red-500">載入失敗</div>

  return (
    <div className="p-6 max-w-5xl mx-auto">
      <div className="flex items-center justify-between mb-6">
        <div>
          <h1 className="text-xl font-semibold text-slate-800">使用者管理</h1>
          <p className="text-sm text-slate-500 mt-0.5">共 {users.length} 個帳號</p>
        </div>
        <button
          onClick={() => setShowCreate(true)}
          className="flex items-center gap-2 px-4 py-2 bg-blue-600 text-white text-sm rounded-lg hover:bg-blue-700 transition"
        >
          <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
          </svg>
          新增使用者
        </button>
      </div>

      <div className="bg-white rounded-xl border border-slate-200 overflow-hidden">
        <table className="w-full text-sm">
          <thead className="bg-slate-50 text-slate-500 text-xs uppercase tracking-wide">
            <tr>
              <th className="px-4 py-3 text-left">使用者</th>
              <th className="px-4 py-3 text-left">角色</th>
              <th className="px-4 py-3 text-left">狀態</th>
              <th className="px-4 py-3 text-left">最後登入</th>
              <th className="px-4 py-3 text-right">操作</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {users.map(u => (
              <tr key={u.id} className="hover:bg-slate-50 transition">
                <td className="px-4 py-3">
                  <div className="flex items-center gap-3">
                    <div className="w-8 h-8 rounded-full bg-blue-100 flex items-center justify-center text-blue-600 font-semibold text-sm">
                      {u.username[0].toUpperCase()}
                    </div>
                    <div>
                      <div className="font-medium text-slate-800">{u.username}</div>
                      <div className="text-xs text-slate-400">{u.email ?? '—'}</div>
                    </div>
                  </div>
                </td>

                <td className="px-4 py-3">
                  <span className={`inline-flex items-center px-2 py-0.5 rounded text-xs font-medium ${
                    u.role === 'admin'
                      ? 'bg-purple-100 text-purple-700'
                      : 'bg-slate-100 text-slate-600'
                  }`}>
                    {u.role === 'admin' ? '管理員' : '一般'}
                  </span>
                </td>

                <td className="px-4 py-3">
                  {isLocked(u) ? (
                    <span className="inline-flex items-center gap-1 text-xs text-red-600 bg-red-50 px-2 py-0.5 rounded">
                      鎖定中
                    </span>
                  ) : u.is_active ? (
                    <span className="inline-flex items-center gap-1 text-xs text-green-700 bg-green-50 px-2 py-0.5 rounded">
                      啟用
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 text-xs text-slate-500 bg-slate-100 px-2 py-0.5 rounded">
                      停用
                    </span>
                  )}
                </td>

                <td className="px-4 py-3 text-slate-500 text-xs">
                  {u.last_login
                    ? new Date(u.last_login).toLocaleString('zh-TW', { timeZone: 'Asia/Taipei' })
                    : '從未登入'}
                </td>

                <td className="px-4 py-3">
                  <div className="flex items-center justify-end gap-2">
                    {isLocked(u) && (
                      <button
                        onClick={() => mutUnlock.mutate(u.id)}
                        className="text-xs text-orange-600 hover:text-orange-800 transition"
                      >
                        解鎖
                      </button>
                    )}
                    <button
                      onClick={() => mutToggleRole.mutate({
                        id: u.id,
                        role: u.role === 'admin' ? 'viewer' : 'admin',
                      })}
                      className="text-xs text-blue-600 hover:text-blue-800 transition"
                    >
                      {u.role === 'admin' ? '設為一般' : '設為管理員'}
                    </button>
                    <button
                      onClick={() => mutToggleActive.mutate({ id: u.id, is_active: !u.is_active })}
                      className="text-xs text-slate-500 hover:text-slate-700 transition"
                    >
                      {u.is_active ? '停用' : '啟用'}
                    </button>
                    <button
                      onClick={() => setResetTarget(u)}
                      className="text-xs text-slate-500 hover:text-slate-700 transition"
                    >
                      重設密碼
                    </button>
                    <button
                      onClick={() => setDeleteTarget(u)}
                      className="text-xs text-red-500 hover:text-red-700 transition"
                    >
                      刪除
                    </button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {showCreate && (
        <CreateUserModal
          onClose={() => setShowCreate(false)}
          onCreated={invalidate}
        />
      )}
      {resetTarget && (
        <ResetPasswordModal
          user={resetTarget}
          onClose={() => setResetTarget(null)}
        />
      )}
      {deleteTarget && (
        <ConfirmDeleteModal
          user={deleteTarget}
          onConfirm={() => mutDelete.mutate(deleteTarget.id)}
          onClose={() => setDeleteTarget(null)}
        />
      )}
    </div>
  )
}


// ── 新增使用者 Modal ──────────────────────────────────────────
function CreateUserModal({ onClose, onCreated }: { onClose: () => void; onCreated: () => void }) {
  const [form, setForm] = useState({ username: '', email: '', password: '', role: 'viewer' as 'admin' | 'viewer' })
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError(null)
    if (form.password.length < 8) { setError('密碼至少 8 字元'); return }
    setLoading(true)
    try {
      await createUser({ ...form, email: form.email || undefined })
      onCreated()
      onClose()
    } catch (err: any) {
      setError(err?.response?.data?.detail ?? '建立失敗')
    } finally {
      setLoading(false)
    }
  }

  return (
    <ModalWrapper title="新增使用者" onClose={onClose}>
      <form onSubmit={handleSubmit} className="space-y-4">
        <Field label="使用者名稱" required>
          <input
            value={form.username}
            onChange={e => setForm(p => ({ ...p, username: e.target.value }))}
            required className={inputCls}
          />
        </Field>
        <Field label="Email（選填）">
          <input
            type="email"
            value={form.email}
            onChange={e => setForm(p => ({ ...p, email: e.target.value }))}
            className={inputCls}
          />
        </Field>
        <Field label="密碼" required>
          <input
            type="password"
            value={form.password}
            onChange={e => setForm(p => ({ ...p, password: e.target.value }))}
            placeholder="至少 8 字元"
            required className={inputCls}
          />
        </Field>
        <Field label="角色">
          <select
            value={form.role}
            onChange={e => setForm(p => ({ ...p, role: e.target.value as 'admin' | 'viewer' }))}
            className={inputCls}
          >
            <option value="viewer">一般 (viewer)</option>
            <option value="admin">管理員 (admin)</option>
          </select>
        </Field>
        {error && <ErrorMsg>{error}</ErrorMsg>}
        <ModalButtons onCancel={onClose} loading={loading} confirmLabel="建立" />
      </form>
    </ModalWrapper>
  )
}


// ── 重設密碼 Modal ────────────────────────────────────────────
function ResetPasswordModal({ user, onClose }: { user: User; onClose: () => void }) {
  const [pw, setPw] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [success, setSuccess] = useState(false)
  const [loading, setLoading] = useState(false)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (pw.length < 8) { setError('密碼至少 8 字元'); return }
    setLoading(true)
    try {
      await resetPassword(user.id, pw)
      setSuccess(true)
      setTimeout(onClose, 1200)
    } catch (err: any) {
      setError(err?.response?.data?.detail ?? '重設失敗')
    } finally {
      setLoading(false)
    }
  }

  return (
    <ModalWrapper title={`重設密碼 — ${user.username}`} onClose={onClose}>
      {success ? (
        <p className="text-center text-green-600 py-3">密碼已重設</p>
      ) : (
        <form onSubmit={handleSubmit} className="space-y-4">
          <Field label="新密碼" required>
            <input
              type="password"
              value={pw}
              onChange={e => setPw(e.target.value)}
              placeholder="至少 8 字元"
              required className={inputCls}
            />
          </Field>
          {error && <ErrorMsg>{error}</ErrorMsg>}
          <ModalButtons onCancel={onClose} loading={loading} confirmLabel="確認重設" />
        </form>
      )}
    </ModalWrapper>
  )
}


// ── 確認刪除 Modal ────────────────────────────────────────────
function ConfirmDeleteModal({
  user, onConfirm, onClose,
}: { user: User; onConfirm: () => void; onClose: () => void }) {
  return (
    <ModalWrapper title="刪除使用者" onClose={onClose}>
      <p className="text-sm text-slate-600 mb-5">
        確定要刪除 <span className="font-semibold text-slate-800">{user.username}</span> 嗎？此操作無法復原。
      </p>
      <div className="flex gap-3">
        <button
          onClick={onClose}
          className="flex-1 px-4 py-2 text-sm rounded-lg border border-slate-300 text-slate-600 hover:bg-slate-50 transition"
        >
          取消
        </button>
        <button
          onClick={onConfirm}
          className="flex-1 px-4 py-2 text-sm rounded-lg bg-red-600 text-white hover:bg-red-700 transition"
        >
          確認刪除
        </button>
      </div>
    </ModalWrapper>
  )
}


// ── 共用小元件 ────────────────────────────────────────────────
const inputCls =
  'w-full border border-slate-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500'

function ModalWrapper({ title, onClose, children }: {
  title: string; onClose: () => void; children: React.ReactNode
}) {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50">
      <div className="bg-white rounded-xl shadow-xl w-full max-w-sm mx-4 p-6">
        <div className="flex items-center justify-between mb-5">
          <h2 className="text-base font-semibold text-slate-800">{title}</h2>
          <button onClick={onClose} className="text-slate-400 hover:text-slate-600 transition">
            <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
            </svg>
          </button>
        </div>
        {children}
      </div>
    </div>
  )
}

function Field({ label, required, children }: {
  label: string; required?: boolean; children: React.ReactNode
}) {
  return (
    <div>
      <label className="block text-sm text-slate-600 mb-1">
        {label}{required && <span className="text-red-500 ml-0.5">*</span>}
      </label>
      {children}
    </div>
  )
}

function ErrorMsg({ children }: { children: React.ReactNode }) {
  return (
    <p className="text-sm text-red-600 bg-red-50 rounded-lg px-3 py-2">{children}</p>
  )
}

function ModalButtons({ onCancel, loading, confirmLabel }: {
  onCancel: () => void; loading: boolean; confirmLabel: string
}) {
  return (
    <div className="flex gap-3 pt-1">
      <button
        type="button"
        onClick={onCancel}
        className="flex-1 px-4 py-2 text-sm rounded-lg border border-slate-300 text-slate-600 hover:bg-slate-50 transition"
      >
        取消
      </button>
      <button
        type="submit"
        disabled={loading}
        className="flex-1 px-4 py-2 text-sm rounded-lg bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-50 transition"
      >
        {loading ? '處理中...' : confirmLabel}
      </button>
    </div>
  )
}
