import type {
  AgentResponse,
  AppSettings,
  AskResponse,
  DocumentItem,
  SettingsUpdatePayload,
} from './types'

const rawBaseUrl = import.meta.env.VITE_API_URL as string | undefined
const API_BASE_URL = rawBaseUrl ? rawBaseUrl.replace(/\/+$/, '') : 'http://localhost:8000'

async function parseErrorMessage(response: Response): Promise<string> {
  try {
    const data = (await response.json()) as { detail?: unknown }
    if (typeof data.detail === 'string') {
      return data.detail
    }
    if (Array.isArray(data.detail)) {
      return data.detail
        .map((item) => {
          if (item && typeof item === 'object' && 'msg' in item) {
            return String((item as { msg: unknown }).msg)
          }
          return JSON.stringify(item)
        })
        .join(', ')
    }
  } catch {
    // Fall back to HTTP status text when response body isn't JSON
  }
  return response.statusText || `Request failed (${response.status})`
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init)
  } catch {
    throw new Error(
      `Cannot reach the backend API at ${API_BASE_URL}. Make sure FastAPI is running.`,
    )
  }

  if (!response.ok) {
    throw new Error(await parseErrorMessage(response))
  }
  return (await response.json()) as T
}

export function fetchDocuments(): Promise<DocumentItem[]> {
  return requestJson<DocumentItem[]>('/documents')
}

export function uploadDocument(file: File): Promise<DocumentItem> {
  const formData = new FormData()
  formData.append('file', file)
  return requestJson<DocumentItem>('/documents', {
    method: 'POST',
    body: formData,
  })
}

export function askQuestion(question: string): Promise<AskResponse> {
  return requestJson<AskResponse>('/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  })
}

export function runAgent(message: string): Promise<AgentResponse> {
  return requestJson<AgentResponse>('/agent', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message }),
  })
}

export function fetchSettings(): Promise<AppSettings> {
  return requestJson<AppSettings>('/settings')
}

export function updateSettings(payload: SettingsUpdatePayload): Promise<AppSettings> {
  return requestJson<AppSettings>('/settings', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}
