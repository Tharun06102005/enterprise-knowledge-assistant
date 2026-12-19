export type NavPage = 'documents' | 'chat' | 'agent' | 'settings'

export type AssistantTone = 'professional' | 'concise' | 'friendly' | 'technical'

export interface DocumentItem {
  id: number
  filename: string
  content_type: string
  file_size: number
  status: string
  chunk_count: number
  created_at: string
}

export interface SourceCitation {
  filename: string
  page: number | null
}

export interface AskResponse {
  answer: string
  sources: SourceCitation[]
}

export interface ToolCallLog {
  tool_name: string
  arguments: Record<string, unknown>
  result: Record<string, unknown>
  status: 'success' | 'error' | string
  error: string | null
}

export interface AgentResponse {
  answer: string
  tool_calls: ToolCallLog[]
}

export interface AppSettings {
  company_name: string
  assistant_tone: AssistantTone
  top_k: number
  updated_at: string
}

export interface SettingsUpdatePayload {
  company_name: string
  assistant_tone: AssistantTone
  top_k: number
}
