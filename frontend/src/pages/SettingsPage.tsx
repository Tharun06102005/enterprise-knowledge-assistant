import { type FormEvent, useEffect, useState } from 'react'
import { fetchSettings, updateSettings } from '../api'
import type { AppSettings, AssistantTone } from '../types'
import { SpinnerIcon } from '../components/Icons'

const TONE_OPTIONS: { value: AssistantTone; label: string; description: string }[] = [
  {
    value: 'professional',
    label: 'Professional',
    description: 'Clear, polite, and workplace-ready answers.',
  },
  {
    value: 'concise',
    label: 'Concise',
    description: 'Brief, direct responses with minimal filler.',
  },
  {
    value: 'friendly',
    label: 'Friendly',
    description: 'Warm, approachable tone while staying factual.',
  },
  {
    value: 'technical',
    label: 'Technical',
    description: 'Precise terminology and structured technical detail.',
  },
]

interface SettingsPageProps {
  onSettingsUpdated: (settings: AppSettings) => void
}

export default function SettingsPage({ onSettingsUpdated }: SettingsPageProps) {
  const [companyName, setCompanyName] = useState('')
  const [assistantTone, setAssistantTone] = useState<AssistantTone>('professional')
  const [topK, setTopK] = useState(4)
  const [isLoading, setIsLoading] = useState(true)
  const [isSaving, setIsSaving] = useState(false)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [saveError, setSaveError] = useState<string | null>(null)
  const [saveSuccess, setSaveSuccess] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    const load = async () => {
      setIsLoading(true)
      setLoadError(null)
      try {
        const data = await fetchSettings()
        if (!active) return
        setCompanyName(data.company_name)
        setAssistantTone(data.assistant_tone)
        setTopK(data.top_k)
        onSettingsUpdated(data)
      } catch (err) {
        if (!active) return
        setLoadError(err instanceof Error ? err.message : 'Failed to load settings.')
      } finally {
        if (active) setIsLoading(false)
      }
    }
    void load()
    return () => {
      active = false
    }
  }, [onSettingsUpdated])

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    setSaveError(null)
    setSaveSuccess(null)

    const trimmedName = companyName.trim()
    if (!trimmedName) {
      setSaveError('Company name must not be blank.')
      return
    }

    setIsSaving(true)
    try {
      const updated = await updateSettings({
        company_name: trimmedName,
        assistant_tone: assistantTone,
        top_k: topK,
      })
      setCompanyName(updated.company_name)
      setAssistantTone(updated.assistant_tone)
      setTopK(updated.top_k)
      onSettingsUpdated(updated)
      setSaveSuccess('Settings saved and applied to RAG and agent prompts.')
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : 'Failed to save settings.')
    } finally {
      setIsSaving(false)
    }
  }

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Settings</h1>
        <p className="mt-1 text-sm text-slate-500">
          Customize your assistant identity, response tone, and retrieval depth. Changes are persisted in the backend and applied to prompts immediately.
        </p>
      </div>

      {loadError && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          {loadError}
        </div>
      )}

      {isLoading ? (
        <div className="flex items-center justify-center gap-2 rounded-xl border border-slate-200 bg-white px-6 py-12 text-sm text-slate-500">
          <SpinnerIcon className="h-4 w-4 text-indigo-600" />
          Loading settings...
        </div>
      ) : (
        <form
          onSubmit={(e) => void handleSubmit(e)}
          className="space-y-6 rounded-xl border border-slate-200 bg-white p-6 shadow-xs"
        >
          {/* Company Name */}
          <div>
            <label htmlFor="company-name" className="block text-sm font-semibold text-slate-900">
              Company Name
            </label>
            <p className="mt-0.5 text-xs text-slate-500">
              Used in the assistant system prompts and sidebar branding.
            </p>
            <input
              id="company-name"
              type="text"
              maxLength={120}
              value={companyName}
              onChange={(e) => setCompanyName(e.target.value)}
              className="mt-2 w-full rounded-lg border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 outline-none transition focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20"
            />
          </div>

          {/* Assistant Tone */}
          <div>
            <span className="block text-sm font-semibold text-slate-900">Assistant Tone</span>
            <p className="mt-0.5 text-xs text-slate-500">
              Controls how the LLM phrases answers in both Chat and Agent modes.
            </p>
            <div className="mt-3 grid gap-3 sm:grid-cols-2">
              {TONE_OPTIONS.map((option) => {
                const selected = assistantTone === option.value
                return (
                  <button
                    key={option.value}
                    type="button"
                    onClick={() => setAssistantTone(option.value)}
                    className={`rounded-lg border p-3.5 text-left transition ${
                      selected
                        ? 'border-indigo-600 bg-indigo-50/70 ring-1 ring-indigo-600'
                        : 'border-slate-200 bg-white hover:border-slate-300'
                    }`}
                  >
                    <div className="text-sm font-semibold text-slate-900">{option.label}</div>
                    <div className="mt-0.5 text-xs text-slate-500">{option.description}</div>
                  </button>
                )
              })}
            </div>
          </div>

          {/* Top-K Chunks */}
          <div>
            <div className="flex items-center justify-between">
              <label htmlFor="top-k" className="text-sm font-semibold text-slate-900">
                Chunks Retrieved (Top-K)
              </label>
              <span className="rounded-md bg-indigo-50 px-2.5 py-0.5 text-sm font-semibold text-indigo-700">
                {topK}
              </span>
            </div>
            <p className="mt-0.5 text-xs text-slate-500">
              Number of relevant document chunks sent to the LLM for each query (1 to 20).
            </p>
            <input
              id="top-k"
              type="range"
              min={1}
              max={20}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="mt-3 w-full accent-indigo-600"
            />
            <div className="mt-1 flex justify-between text-[11px] text-slate-400">
              <span>1 (focused)</span>
              <span>10 (balanced)</span>
              <span>20 (broad)</span>
            </div>
          </div>

          {saveSuccess && (
            <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-sm text-emerald-800">
              {saveSuccess}
            </div>
          )}
          {saveError && (
            <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-2.5 text-sm text-rose-700">
              {saveError}
            </div>
          )}

          <div className="flex justify-end border-t border-slate-100 pt-4">
            <button
              type="submit"
              disabled={isSaving}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-medium text-white shadow-xs transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {isSaving ? (
                <>
                  <SpinnerIcon className="h-4 w-4" />
                  Saving...
                </>
              ) : (
                'Save Settings'
              )}
            </button>
          </div>
        </form>
      )}
    </div>
  )
}
