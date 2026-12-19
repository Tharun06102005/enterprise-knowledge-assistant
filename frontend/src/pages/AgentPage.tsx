import { type FormEvent, useState } from 'react'
import { runAgent } from '../api'
import type { AgentResponse, ToolCallLog } from '../types'
import { BotIcon, ChevronDownIcon, SendIcon, SpinnerIcon } from '../components/Icons'

const EXAMPLE_PROMPTS = [
  'Search our documents for the meal reimbursement policy',
  'Create a high-priority ticket for VPN connection failures',
  'Draft an email to it@company.com asking for a monitor upgrade',
]

function ToolCallItem({ entry, index }: { entry: ToolCallLog; index: number }) {
  const [expanded, setExpanded] = useState(true)
  const isError = entry.status !== 'success'

  return (
    <div
      className={`overflow-hidden rounded-lg border ${
        isError ? 'border-rose-200 bg-rose-50/40' : 'border-slate-200 bg-slate-50/60'
      }`}
    >
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        className="flex w-full items-center justify-between gap-3 px-4 py-2.5 text-left transition hover:bg-white/60"
      >
        <div className="flex items-center gap-2.5">
          <span className="text-xs font-medium text-slate-400">#{index + 1}</span>
          <code className="rounded bg-white px-2 py-0.5 text-xs font-semibold text-indigo-700 ring-1 ring-slate-200">
            {entry.tool_name}
          </code>
          <span
            className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
              isError ? 'bg-rose-100 text-rose-700' : 'bg-emerald-100 text-emerald-700'
            }`}
          >
            {entry.status}
          </span>
        </div>
        <ChevronDownIcon
          className={`h-4 w-4 text-slate-400 transition-transform ${expanded ? 'rotate-180' : ''}`}
        />
      </button>

      {expanded && (
        <div className="space-y-3 border-t border-slate-200/80 bg-white px-4 py-3 text-xs">
          <div>
            <div className="mb-1 font-semibold uppercase tracking-wide text-slate-400">
              Arguments
            </div>
            <pre className="overflow-x-auto rounded-md bg-slate-950 p-3 text-slate-100">
              {JSON.stringify(entry.arguments, null, 2)}
            </pre>
          </div>
          {entry.error && (
            <div className="rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-rose-700">
              <strong>Error:</strong> {entry.error}
            </div>
          )}
          <div>
            <div className="mb-1 font-semibold uppercase tracking-wide text-slate-400">
              Result
            </div>
            <pre className="overflow-x-auto rounded-md bg-slate-100 p-3 text-slate-800">
              {JSON.stringify(entry.result, null, 2)}
            </pre>
          </div>
        </div>
      )}
    </div>
  )
}

export default function AgentPage() {
  const [message, setMessage] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [response, setResponse] = useState<AgentResponse | null>(null)

  const submitPrompt = async (prompt: string) => {
    const trimmed = prompt.trim()
    if (!trimmed || isLoading) return

    setError(null)
    setIsLoading(true)
    try {
      const result = await runAgent(trimmed)
      setResponse(result)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Agent request failed.')
      setResponse(null)
    } finally {
      setIsLoading(false)
    }
  }

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault()
    void submitPrompt(message)
  }

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">AI Agent</h1>
        <p className="mt-1 text-sm text-slate-500">
          Instruct the assistant to search documents, create support tickets, or draft emails using Groq tool calling.
        </p>
      </div>

      {/* Prompt Input Card */}
      <form
        onSubmit={handleSubmit}
        className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-xs"
      >
        <textarea
          rows={3}
          value={message}
          onChange={(e) => setMessage(e.target.value)}
          placeholder="Tell the agent what you'd like to do..."
          disabled={isLoading}
          className="w-full resize-none rounded-lg border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 outline-none transition placeholder:text-slate-400 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 disabled:opacity-60"
        />

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-2">
            {EXAMPLE_PROMPTS.map((example) => (
              <button
                key={example}
                type="button"
                disabled={isLoading}
                onClick={() => setMessage(example)}
                className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs text-slate-600 transition hover:border-indigo-300 hover:bg-indigo-50 hover:text-indigo-700 disabled:opacity-50"
              >
                {example}
              </button>
            ))}
          </div>

          <button
            type="submit"
            disabled={isLoading || !message.trim()}
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-xs transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isLoading ? (
              <>
                <SpinnerIcon className="h-4 w-4" />
                Running agent...
              </>
            ) : (
              <>
                <SendIcon className="h-4 w-4" />
                Run Agent
              </>
            )}
          </button>
        </div>
      </form>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          {error}
        </div>
      )}

      {isLoading && (
        <div className="flex items-center justify-center gap-2.5 rounded-xl border border-slate-200 bg-white px-6 py-12 text-sm text-slate-600">
          <SpinnerIcon className="h-5 w-5 text-indigo-600" />
          Selecting tools and executing your request...
        </div>
      )}

      {!isLoading && response && (
        <div className="grid gap-6 lg:grid-cols-5">
          {/* Answer */}
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-3">
            <div className="mb-3 flex items-center gap-2">
              <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-indigo-50 text-indigo-600">
                <BotIcon className="h-4 w-4" />
              </div>
              <h2 className="text-sm font-semibold text-slate-900">Agent Answer</h2>
            </div>
            <p className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
              {response.answer}
            </p>
          </section>

          {/* Tool-Call Log */}
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-2">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900">Tool-Call Log</h2>
              <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600">
                {response.tool_calls.length} {response.tool_calls.length === 1 ? 'call' : 'calls'}
              </span>
            </div>

            {response.tool_calls.length === 0 ? (
              <p className="rounded-lg border border-dashed border-slate-200 px-4 py-6 text-center text-xs text-slate-500">
                No tools were needed to answer this request.
              </p>
            ) : (
              <div className="space-y-3">
                {response.tool_calls.map((entry, idx) => (
                  <ToolCallItem key={`${entry.tool_name}-${idx}`} entry={entry} index={idx} />
                ))}
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  )
}
