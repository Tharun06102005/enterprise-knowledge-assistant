import { type FormEvent, useState } from 'react'
import { askQuestion } from '../api'
import type { SourceCitation } from '../types'
import {
  ChevronDownIcon,
  FileTextIcon,
  MessageSquareIcon,
  SendIcon,
  SpinnerIcon,
} from '../components/Icons'

interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  sources?: SourceCitation[]
  isError?: boolean
}

function ExpandableSources({ sources }: { sources: SourceCitation[] }) {
  const [expanded, setExpanded] = useState(false)
  if (sources.length === 0) return null

  return (
    <div className="mt-3 border-t border-slate-100 pt-2.5">
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        className="inline-flex items-center gap-1.5 text-xs font-medium text-indigo-600 transition hover:text-indigo-800"
      >
        <ChevronDownIcon
          className={`h-3.5 w-3.5 transition-transform ${expanded ? 'rotate-180' : ''}`}
        />
        {sources.length} {sources.length === 1 ? 'source citation' : 'source citations'}
      </button>

      {expanded && (
        <ul className="mt-2 space-y-1.5">
          {sources.map((src, idx) => (
            <li
              key={`${src.filename}-${src.page ?? 'na'}-${idx}`}
              className="flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs text-slate-700"
            >
              <FileTextIcon className="h-3.5 w-3.5 shrink-0 text-indigo-500" />
              <span className="font-medium text-slate-900">{src.filename}</span>
              {src.page !== null && (
                <span className="ml-auto rounded bg-white px-2 py-0.5 text-[11px] font-medium text-slate-500 ring-1 ring-slate-200">
                  Page {src.page}
                </span>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

export default function ChatPage({ companyName }: { companyName: string }) {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    const question = input.trim()
    if (!question || isLoading) return

    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: 'user',
      content: question,
    }
    setMessages((prev) => [...prev, userMsg])
    setInput('')
    setIsLoading(true)

    try {
      const response = await askQuestion(question)
      setMessages((prev) => [
        ...prev,
        {
          id: `assistant-${Date.now()}`,
          role: 'assistant',
          content: response.answer,
          sources: response.sources,
        },
      ])
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          id: `error-${Date.now()}`,
          role: 'assistant',
          content: err instanceof Error ? err.message : 'Failed to get an answer.',
          isError: true,
        },
      ])
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <div className="mx-auto flex h-[calc(100vh-4rem)] max-w-4xl flex-col">
      <div className="mb-4">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Knowledge Chat</h1>
        <p className="mt-1 text-sm text-slate-500">
          Ask questions about {companyName}&apos;s uploaded documents. Answers are grounded strictly in retrieved context.
        </p>
      </div>

      {/* Message List */}
      <div className="flex-1 overflow-y-auto rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        {messages.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center text-center">
            <div className="flex h-12 w-12 items-center justify-center rounded-full bg-indigo-50 text-indigo-600">
              <MessageSquareIcon className="h-6 w-6" />
            </div>
            <h2 className="mt-3 text-sm font-semibold text-slate-900">Start a conversation</h2>
            <p className="mt-1 max-w-sm text-xs text-slate-500">
              Ask a question about policies, guides, or manuals you&apos;ve uploaded. Expand citations under any reply to verify sources.
            </p>
          </div>
        ) : (
          <div className="space-y-4">
            {messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                <div
                  className={`max-w-[82%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                    msg.role === 'user'
                      ? 'bg-indigo-600 text-white'
                      : msg.isError
                        ? 'border border-rose-200 bg-rose-50 text-rose-700'
                        : 'border border-slate-200 bg-slate-50/70 text-slate-800'
                  }`}
                >
                  <p className="whitespace-pre-wrap">{msg.content}</p>
                  {msg.role === 'assistant' && !msg.isError && msg.sources && (
                    <ExpandableSources sources={msg.sources} />
                  )}
                </div>
              </div>
            ))}

            {isLoading && (
              <div className="flex justify-start">
                <div className="inline-flex items-center gap-2 rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm text-slate-600">
                  <SpinnerIcon className="h-4 w-4 text-indigo-600" />
                  Searching documents and generating answer...
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Input Bar */}
      <form onSubmit={(e) => void handleSubmit(e)} className="mt-4 flex gap-3">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask a question about your uploaded documents..."
          disabled={isLoading}
          className="flex-1 rounded-xl border border-slate-300 bg-white px-4 py-3 text-sm text-slate-900 shadow-xs outline-none transition placeholder:text-slate-400 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 disabled:opacity-60"
        />
        <button
          type="submit"
          disabled={isLoading || !input.trim()}
          className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-medium text-white shadow-xs transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
        >
          <SendIcon className="h-4 w-4" />
          Ask
        </button>
      </form>
    </div>
  )
}
