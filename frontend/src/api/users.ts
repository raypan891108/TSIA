import { client } from './client'

export interface User {
  id: number
  username: string
  email: string | null
  role: 'admin' | 'viewer'
  is_active: boolean
  created_at: string
  last_login: string | null
  failed_attempts: number
  locked_until: string | null
}

export interface CreateUserPayload {
  username: string
  email?: string
  password: string
  role: 'admin' | 'viewer'
}

export interface UpdateUserPayload {
  email?: string
  role?: 'admin' | 'viewer'
  is_active?: boolean
}

export async function listUsers(): Promise<User[]> {
  const { data } = await client.get<User[]>('/api/admin/users')
  return data
}

export async function createUser(payload: CreateUserPayload): Promise<{ id: number }> {
  const { data } = await client.post('/api/admin/users', payload)
  return data
}

export async function updateUser(id: number, payload: UpdateUserPayload): Promise<void> {
  await client.put(`/api/admin/users/${id}`, payload)
}

export async function deleteUser(id: number): Promise<void> {
  await client.delete(`/api/admin/users/${id}`)
}

export async function resetPassword(id: number, newPassword: string): Promise<void> {
  await client.post(`/api/admin/users/${id}/reset-password`, { new_password: newPassword })
}

export async function unlockUser(id: number): Promise<void> {
  await client.post(`/api/admin/users/${id}/unlock`)
}
