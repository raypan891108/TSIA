import { client } from './client'

export interface LoginResponse {
  username: string
  role: string
  expires_in: number
}

export async function login(username: string, password: string): Promise<LoginResponse> {
  const form = new URLSearchParams({ username, password })
  const { data } = await client.post<LoginResponse>('/api/auth/login', form, {
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
  })
  return data
}

export async function getMe(): Promise<{ username: string; role: string }> {
  const { data } = await client.get('/api/auth/me')
  return data
}

export async function logout(): Promise<void> {
  await client.post('/api/auth/logout').catch(() => {})
}

export async function changePassword(
  currentPassword: string,
  newPassword: string,
): Promise<void> {
  await client.put('/api/auth/change-password', {
    current_password: currentPassword,
    new_password: newPassword,
  })
}
