import axios, { AxiosError } from 'axios'

const BASE_URL = import.meta.env.VITE_API_URL ?? ''

export const client = axios.create({
  baseURL: BASE_URL,
  timeout: 30000,   // 30 秒，GPT 等慢端點呼叫時可個別覆寫
  withCredentials: true,  // 自動帶 HttpOnly Cookie
})

// 統一回應處理：401 登出、5xx 最多重試 2 次、統一錯誤格式
client.interceptors.response.use(
  (res) => res,
  async (error: AxiosError) => {
    const status = error.response?.status

    // 401：Cookie 失效，導回登入頁（避免已在登入頁時無限重導）
    if (status === 401) {
      if (window.location.pathname !== '/login') {
        window.location.href = '/login'
      }
      return Promise.reject(error)
    }

    // 5xx 或網路錯誤：最多重試 2 次（指數退避）
    const config = error.config as (typeof error.config & { _retryCount?: number })
    if (config && (!status || status >= 500)) {
      config._retryCount = (config._retryCount ?? 0) + 1
      if (config._retryCount <= 2) {
        await new Promise(r => setTimeout(r, 1000 * config._retryCount!))
        return client(config)
      }
    }

    // 統一錯誤訊息格式
    const message =
      (error.response?.data as { detail?: string })?.detail ??
      error.message ??
      '未知錯誤'
    return Promise.reject(new Error(message))
  }
)
