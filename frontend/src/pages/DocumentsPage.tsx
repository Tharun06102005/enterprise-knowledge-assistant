import { useCallback, useEffect, useRef, useState } from 'react'
import { fetchDocuments, uploadDocument } from '../api'
import type { DocumentItem } from '../types'
import { FileTextIcon, RefreshIcon, SpinnerIcon, UploadIcon } from '../components/Icons'

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function formatDate(iso: string): string {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString()
}

export default function DocumentsPage() {
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [isLoading, setIsLoading] = useState(true)
  const [isUploading, setIsUploading] = useState(false)
  const [isDragging, setIsDragging] = useState(false)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [uploadError, setUploadError] = useState<string | null>(null)
  const [uploadSuccess, setUploadSuccess] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const loadDocuments = useCallback(async () => {
    setIsLoading(true)
    setLoadError(null)
    try {
      const list = await fetchDocuments()
      setDocuments(list)
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Failed to load documents.')
    } finally {
      setIsLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadDocuments()
  }, [loadDocuments])

  const handleFile = async (file: File) => {
    setUploadError(null)
    setUploadSuccess(null)

    const lowerName = file.name.toLowerCase()
    if (!lowerName.endsWith('.pdf') && !lowerName.endsWith('.txt')) {
      setUploadError('Only PDF (.pdf) and text (.txt) files are supported.')
      return
    }

    setIsUploading(true)
    try {
      const created = await uploadDocument(file)
      setDocuments((prev) => [created, ...prev])
      setUploadSuccess(
        `Uploaded "${created.filename}" and indexed ${created.chunk_count} chunk${created.chunk_count === 1 ? '' : 's'}.`,
      )
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Upload failed.')
    } finally {
      setIsUploading(false)
      if (fileInputRef.current) {
        fileInputRef.current.value = ''
      }
    }
  }

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Documents</h1>
          <p className="mt-1 text-sm text-slate-500">
            Upload PDF or text files to extract, chunk, and index them for semantic search.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadDocuments()}
          disabled={isLoading}
          className="inline-flex items-center gap-2 self-start rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-medium text-slate-700 shadow-xs transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
        >
          <RefreshIcon className={`h-4 w-4 ${isLoading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>

      {/* Upload Dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault()
          setIsDragging(true)
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault()
          setIsDragging(false)
          const droppedFile = e.dataTransfer.files[0]
          if (droppedFile) {
            void handleFile(droppedFile)
          }
        }}
        className={`rounded-xl border-2 border-dashed p-8 text-center transition ${
          isDragging
            ? 'border-indigo-500 bg-indigo-50/70'
            : 'border-slate-300 bg-white hover:border-indigo-400'
        }`}
      >
        <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-indigo-50 text-indigo-600">
          {isUploading ? <SpinnerIcon className="h-6 w-6" /> : <UploadIcon className="h-6 w-6" />}
        </div>
        <h2 className="mt-4 text-sm font-semibold text-slate-900">
          {isUploading ? 'Processing and indexing document...' : 'Upload a knowledge document'}
        </h2>
        <p className="mt-1 text-xs text-slate-500">
          Drag and drop a <strong>.pdf</strong> or <strong>.txt</strong> file here (max 10 MB), or browse from your computer.
        </p>

        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.txt,application/pdf,text/plain"
          className="hidden"
          onChange={(e) => {
            const selected = e.target.files?.[0]
            if (selected) {
              void handleFile(selected)
            }
          }}
        />
        <button
          type="button"
          disabled={isUploading}
          onClick={() => fileInputRef.current?.click()}
          className="mt-4 inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-xs transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {isUploading ? (
            <>
              <SpinnerIcon className="h-4 w-4" />
              Uploading...
            </>
          ) : (
            'Choose File'
          )}
        </button>

        {uploadSuccess && (
          <div className="mx-auto mt-4 max-w-lg rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-sm text-emerald-800">
            {uploadSuccess}
          </div>
        )}
        {uploadError && (
          <div className="mx-auto mt-4 max-w-lg rounded-lg border border-rose-200 bg-rose-50 px-4 py-2.5 text-sm text-rose-700">
            {uploadError}
          </div>
        )}
      </div>

      {/* Uploaded Files List */}
      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
          <h2 className="text-sm font-semibold text-slate-900">Uploaded Files</h2>
          <span className="text-xs font-medium text-slate-500">
            {documents.length} {documents.length === 1 ? 'file' : 'files'}
          </span>
        </div>

        {loadError && (
          <div className="m-4 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
            {loadError}
          </div>
        )}

        {isLoading ? (
          <div className="flex items-center justify-center gap-2 px-6 py-12 text-sm text-slate-500">
            <SpinnerIcon className="h-4 w-4 text-indigo-600" />
            Loading uploaded documents...
          </div>
        ) : documents.length === 0 ? (
          <div className="px-6 py-12 text-center">
            <FileTextIcon className="mx-auto h-8 w-8 text-slate-300" />
            <p className="mt-2 text-sm font-medium text-slate-700">No documents uploaded yet</p>
            <p className="mt-1 text-xs text-slate-500">
              Upload your first PDF or text file to start asking questions.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-50 text-xs font-medium uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="px-5 py-3">File Name</th>
                  <th className="px-5 py-3">Type</th>
                  <th className="px-5 py-3">Size</th>
                  <th className="px-5 py-3">Chunks</th>
                  <th className="px-5 py-3">Status</th>
                  <th className="px-5 py-3">Uploaded</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {documents.map((doc) => {
                  const ext = doc.filename.split('.').pop()?.toUpperCase() || 'FILE'
                  return (
                    <tr key={doc.id} className="transition hover:bg-slate-50/70">
                      <td className="px-5 py-3.5 font-medium text-slate-900">
                        <div className="flex items-center gap-2.5">
                          <FileTextIcon className="h-4 w-4 shrink-0 text-indigo-500" />
                          <span className="truncate max-w-xs" title={doc.filename}>
                            {doc.filename}
                          </span>
                        </div>
                      </td>
                      <td className="px-5 py-3.5">
                        <span className="rounded bg-slate-100 px-2 py-0.5 text-xs font-medium text-slate-700">
                          {ext}
                        </span>
                      </td>
                      <td className="px-5 py-3.5 text-slate-600">{formatBytes(doc.file_size)}</td>
                      <td className="px-5 py-3.5 text-slate-600">{doc.chunk_count}</td>
                      <td className="px-5 py-3.5">
                        <span className="inline-flex items-center rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700">
                          {doc.status}
                        </span>
                      </td>
                      <td className="px-5 py-3.5 text-xs text-slate-500">
                        {formatDate(doc.created_at)}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  )
}
