import { createContext, useContext, useEffect, useState, ReactNode } from 'react'
import { login as apiLogin, logout as apiLogout, getMe } from '../api/auth'

interface AuthState {
  username: string | null
  role: 'admin' | 'viewer' | null
  isAuthenticated: boolean
  isLoading: boolean
}

interface AuthContextValue extends AuthState {
  login: (username: string, password: string) => Promise<void>
  logout: () => Promise<void>
}

const AuthContext = createContext<AuthContextValue | null>(null)

export function AuthProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<AuthState>({
    username: null,
    role: null,
    isAuthenticated: false,
    isLoading: true,
  })

  useEffect(() => {
    getMe()
      .then(({ username, role }) => {
        setState({ username, role: role as 'admin' | 'viewer', isAuthenticated: true, isLoading: false })
      })
      .catch(() => {
        setState({ username: null, role: null, isAuthenticated: false, isLoading: false })
      })
  }, [])

  const login = async (username: string, password: string) => {
    const res = await apiLogin(username, password)
    setState({
      username: res.username,
      role: res.role as 'admin' | 'viewer',
      isAuthenticated: true,
      isLoading: false,
    })
  }

  const logout = async () => {
    await apiLogout()
    setState({ username: null, role: null, isAuthenticated: false, isLoading: false })
  }

  return (
    <AuthContext.Provider value={{ ...state, login, logout }}>
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth() {
  const ctx = useContext(AuthContext)
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider')
  return ctx
}
