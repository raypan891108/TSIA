import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { AuthProvider } from './context/AuthContext'
import ProtectedRoute from './components/ProtectedRoute'
import AdminRoute from './components/AdminRoute'
import Layout from './components/Layout'
import Login from './pages/Login'
import Home from './pages/Home'
import StockList from './pages/StockList'
import StockDetail from './pages/StockDetail'
import Reports from './pages/Reports'
import Status from './pages/Status'
import Watchlist from './pages/Watchlist'
import MLPrediction from './pages/MLPrediction'
import UserManagement from './pages/UserManagement'

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: 1, staleTime: 30_000 } },
})

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <AuthProvider>
        <BrowserRouter>
          <Routes>
            <Route path="/login" element={<Login />} />

            <Route
              path="/"
              element={
                <ProtectedRoute>
                  <Layout />
                </ProtectedRoute>
              }
            >
              <Route index element={<Home />} />
              <Route path="stocks" element={<StockList />} />
              <Route path="stocks/:code" element={<StockDetail />} />
              <Route path="watchlist" element={<Watchlist />} />
              <Route path="reports" element={<Reports />} />
              <Route path="status" element={<Status />} />
              <Route path="ml" element={<MLPrediction />} />

              {/* Admin only */}
              <Route
                path="admin/users"
                element={
                  <AdminRoute>
                    <UserManagement />
                  </AdminRoute>
                }
              />

              <Route path="*" element={<Navigate to="/" replace />} />
            </Route>
          </Routes>
        </BrowserRouter>
      </AuthProvider>
    </QueryClientProvider>
  )
}
