import React, { useEffect, useState } from 'react';
import { Database, FileUp, Send, Volume2 } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { useAccessibility } from '../context/AccessibilityContext';
import { apiFetch, ApiError } from '../services/apiClient';
import { RAGQueryResponse } from '../types/api';

export const Module3RAGHub: React.FC = () => {
  const { speak, announce } = useAccessibility();
  const [docs, setDocs] = useState<{ filename: string; chunk_count: number }[]>([]);
  const [question, setQuestion] = useState('');
  const [chunkSize, setChunkSize] = useState(500);
  const [chunkOverlap, setChunkOverlap] = useState(80);
  const [topK, setTopK] = useState(5);
  const [threshold, setThreshold] = useState(0.25);
  const [response, setResponse] = useState<RAGQueryResponse | null>(null);
  const [uploading, setUploading] = useState(false);
  const [querying, setQuerying] = useState(false);
  const [error, setError] = useState('');

  const loadDocs = async () => {
    try {
      const res = await apiFetch<{ documents: { filename: string; chunk_count: number }[] }>('/module3/documents');
      setDocs(res.documents || []);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadDocs();
  }, []);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setError('');
    try {
      const formData = new FormData();
      formData.append('file', file);
      formData.append('chunk_size', String(chunkSize));
      formData.append('chunk_overlap', String(chunkOverlap));
      const res = await apiFetch<{ filename: string; chunks_indexed: number }>('/module3/upload', {
        method: 'POST',
        body: formData,
      });
      announce(`Indexed ${res.filename} with ${res.chunks_indexed} chunks.`);
      await loadDocs();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Document indexing failed.');
    } finally {
      setUploading(false);
    }
  };

  const handleQuery = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim()) return;
    setQuerying(true);
    setError('');
    try {
      const res = await apiFetch<RAGQueryResponse>('/module3/query', {
        method: 'POST',
        body: JSON.stringify({ question, top_k: topK, similarity_threshold: threshold }),
      });
      setResponse(res);
      speak(res.answer, true);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'RAG query failed.');
    } finally {
      setQuerying(false);
    }
  };

  return (
    <AppLayout title="Module 3: RAG Knowledge Hub">
      <div className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-bold flex items-center gap-2">
              <Database className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
              Upload Course Materials (PDF, DOCX, TXT, CSV, JSON)
            </h2>
            <p className="vm-muted text-sm text-slate-600">
              All answers are strictly grounded in ChromaDB retrieved chunks with source citations.
            </p>
          </div>

          <label className="inline-flex items-center gap-2 rounded-xl bg-[#0D9488] px-5 py-3 font-bold text-white cursor-pointer">
            <FileUp className="h-5 w-5" aria-hidden="true" />
            <span>{uploading ? 'Indexing...' : 'Upload & Index Document'}</span>
            <input
              type="file"
              accept=".pdf,.txt,.docx,.csv,.json"
              onChange={handleUpload}
              className="sr-only"
              aria-label="Upload document to RAG Knowledge Hub"
            />
          </label>
        </div>

        {/* Configurable Parameters */}
        <div className="grid gap-4 sm:grid-cols-4 rounded-xl bg-[#FAF8F2] p-4 border border-slate-200 text-sm">
          <label>
            Chunk Size
            <input type="number" value={chunkSize} onChange={(e) => setChunkSize(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 bg-white" />
          </label>
          <label>
            Chunk Overlap
            <input type="number" value={chunkOverlap} onChange={(e) => setChunkOverlap(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 bg-white" />
          </label>
          <label>
            Top-K Retrieval
            <input type="number" min={1} max={10} value={topK} onChange={(e) => setTopK(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 bg-white" />
          </label>
          <label>
            Similarity Threshold
            <input type="number" min={0} max={1} step={0.05} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 bg-white" />
          </label>
        </div>

        {error && (
          <div role="alert" className="rounded-xl border border-rose-300 bg-rose-50 p-3 text-sm text-rose-800">
            {error}
          </div>
        )}

        <div>
          <h3 className="font-bold text-sm uppercase tracking-wider text-slate-600 mb-2">
            Indexed Knowledge Sources ({docs.length})
          </h3>
          {docs.length === 0 ? (
            <p className="vm-muted text-sm text-slate-600">No documents indexed yet.</p>
          ) : (
            <div className="flex flex-wrap gap-2">
              {docs.map((d) => (
                <span key={d.filename} className="rounded-full border border-slate-300 px-3 py-1 text-xs font-semibold">
                  {d.filename} ({d.chunk_count} chunks)
                </span>
              ))}
            </div>
          )}
        </div>

        <form onSubmit={handleQuery} className="flex gap-3">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a question grounded in your uploaded documents..."
            aria-label="Ask a RAG question"
            className="flex-1 rounded-xl border border-slate-300 px-4 py-3"
          />
          <button
            type="submit"
            disabled={querying || !question.trim()}
            className="inline-flex items-center gap-2 rounded-xl bg-[#0F1E36] px-5 py-3 font-bold text-white cursor-pointer"
          >
            <Send className="h-4 w-4" />
            <span>{querying ? 'Searching...' : 'Ask'}</span>
          </button>
        </form>

        {response && (
          <div className="space-y-4">
            <div className="rounded-2xl bg-[#FAF8F2] border border-slate-200 p-5 space-y-2">
              <div className="flex items-center justify-between">
                <h3 className="font-bold">Grounded Answer</h3>
                <button
                  type="button"
                  onClick={() => speak(response.answer)}
                  className="inline-flex items-center gap-1 text-sm font-semibold text-[#0D9488] cursor-pointer"
                >
                  <Volume2 className="h-4 w-4" /> Speak
                </button>
              </div>
              <p className="leading-relaxed">{response.answer}</p>
            </div>

            {response.sources.length > 0 && (
              <div className="space-y-2">
                <h4 className="font-bold text-sm">Source Citations ({response.sources.length})</h4>
                {response.sources.map((s, i) => (
                  <div key={i} className="rounded-xl border border-slate-200 p-3 text-sm">
                    <p className="font-semibold text-[#0D9488]">
                      {s.document} — Page {s.page}
                    </p>
                    <p className="mt-1 text-slate-700">{s.content}</p>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </AppLayout>
  );
};
