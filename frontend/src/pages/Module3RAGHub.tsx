import React, { useEffect, useState } from 'react';
import { Trash2, Upload, Volume2 } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { useAccessibility } from '../context/AccessibilityContext';
import { apiFetch } from '../services/apiClient';

export const Module3RAGHub: React.FC = () => {
  const { speak } = useAccessibility();
  const [tab, setTab] = useState<'rag' | 'embeddings' | 'eval' | 'vectors'>('rag');
  const [collections, setCollections] = useState<string[]>(['default']);
  const [collection, setCollection] = useState('default');
  const [newColl, setNewColl] = useState('');
  const [docs, setDocs] = useState<any[]>([]);
  const [question, setQuestion] = useState('How do chloroplasts perform photosynthesis and what is binary search complexity?');
  const [topK, setTopK] = useState(5);
  const [docFilter, setDocFilter] = useState('');
  const [chunkSize, setChunkSize] = useState(500);
  const [chunkOverlap, setChunkOverlap] = useState(80);
  const [ragRes, setRagRes] = useState<any>(null);
  const [compareRes, setCompareRes] = useState<any>(null);
  const [cosA, setCosA] = useState('Plants convert sunlight into chemical energy during photosynthesis.');
  const [cosB, setCosB] = useState('Chloroplasts use light energy to produce glucose in plant cells.');
  const [cosRes, setCosRes] = useState<any>(null);
  const [evalRes, setEvalRes] = useState<any>(null);
  const [benchRes, setBenchRes] = useState<any>(null);
  const [stores, setStores] = useState<any[]>([]);
  const [msg, setMsg] = useState('');
  const [err, setErr] = useState('');

  const refreshDocs = async (coll = collection) => {
    const [cs, ds] = await Promise.all([
      apiFetch<{ collections: string[] }>('/module3-lab/collections'),
      apiFetch<{ documents: any[] }>(`/module3-lab/documents?collection=${encodeURIComponent(coll)}`),
    ]);
    setCollections(cs.collections);
    setDocs(ds.documents);
  };

  useEffect(() => {
    refreshDocs().catch(() => {});
    apiFetch<{ vector_stores: any[] }>('/module3-lab/vector-stores').then((d) => setStores(d.vector_stores)).catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [collection]);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErr('');
    setMsg('');
    const fd = new FormData();
    fd.append('file', file);
    fd.append('collection', collection);
    fd.append('chunk_size', String(chunkSize));
    fd.append('chunk_overlap', String(chunkOverlap));
    try {
      const r = await apiFetch<any>('/module3-lab/upload', { method: 'POST', body: fd });
      setMsg(`Indexed ${r.filename}: ${r.chunks_indexed} chunks (${r.embedding_backend})`);
      refreshDocs(collection);
    } catch (ex) {
      setErr((ex as Error).message);
    }
  };

  const handleCreateCollection = async () => {
    if (!newColl.trim()) return;
    await apiFetch('/module3-lab/collections', { method: 'POST', body: JSON.stringify({ name: newColl.trim() }) });
    setCollection(newColl.trim());
    setNewColl('');
    refreshDocs(newColl.trim());
  };

  const handleDeleteDoc = async (filename: string) => {
    setErr('');
    try {
      await apiFetch(`/module3-lab/documents/${encodeURIComponent(collection)}/${encodeURIComponent(filename)}`, { method: 'DELETE' });
      setMsg(`Deleted ${filename}`);
      refreshDocs(collection);
    } catch (ex) {
      setErr((ex as Error).message);
    }
  };

  const runRagQuery = async () => {
    setErr('');
    const r = await apiFetch<any>('/module3-lab/query', {
      method: 'POST',
      body: JSON.stringify({ question, collection, top_k: topK, document_filter: docFilter }),
    });
    setRagRes(r);
  };

  const runCompare = async () => {
    const r = await apiFetch<any>('/module3-lab/compare-retrieval', {
      method: 'POST',
      body: JSON.stringify({ question, collection, top_k: topK }),
    });
    setCompareRes(r);
  };

  const runCosine = async () => {
    const r = await apiFetch<any>('/module3-lab/cosine', { method: 'POST', body: JSON.stringify({ text_a: cosA, text_b: cosB }) });
    setCosRes(r);
  };

  const runEval = async () => {
    const [ev, bn] = await Promise.all([
      apiFetch<any>('/module3-lab/evaluate?top_k=5'),
      apiFetch<any>('/module3-lab/index-benchmark?n_clusters=3&n_probe=1'),
    ]);
    setEvalRes(ev);
    setBenchRes(bn);
  };

  return (
    <AppLayout
      title="Module III · Embeddings, Vector Stores & Grounded RAG"
      subtitle="Multi-format ingestion (PDF/DOCX/TXT/CSV/JSON), hybrid retrieval (BM25/TF-IDF/Dense), citation validation, and NDCG/MRR/Hit@K evaluation."
    >
      <div className="flex flex-wrap gap-2" role="tablist">
        {[
          { id: 'rag', label: 'RAG Workspace' },
          { id: 'embeddings', label: 'Dense vs Sparse Lab' },
          { id: 'eval', label: 'Evaluation & HNSW/IVF' },
          { id: 'vectors', label: 'Vector Stores' },
        ].map((t) => (
          <button
            key={t.id}
            role="tab"
            aria-selected={tab === t.id}
            type="button"
            onClick={() => setTab(t.id as typeof tab)}
            className={`rounded-lg px-4 py-2 text-sm font-semibold cursor-pointer ${
              tab === t.id ? 'bg-[#0F1E36] text-white' : 'bg-white border border-[#E2DDD2] hover:bg-[#F1ECE1]'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {msg && <p className="rounded-lg bg-[#E9EFE6] text-[#3F5E36] px-3 py-2 text-sm">{msg}</p>}
      {err && <p className="rounded-lg bg-red-50 text-red-800 px-3 py-2 text-sm">{err}</p>}

      {tab === 'rag' && (
        <div className="grid gap-4 lg:grid-cols-3">
          <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-4 space-y-4">
            <div className="space-y-2">
              <h2 className="font-bold text-sm">Collections</h2>
              <div className="flex gap-1.5">
                <select value={collection} onChange={(e) => setCollection(e.target.value)} className="flex-1 rounded-lg border border-[#D4CEC2] px-2.5 py-1.5 text-sm">
                  {collections.map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
              </div>
              <div className="flex gap-1.5">
                <input value={newColl} onChange={(e) => setNewColl(e.target.value)} placeholder="New collection..." className="flex-1 rounded-lg border border-[#D4CEC2] px-2.5 py-1.5 text-xs" />
                <button type="button" onClick={handleCreateCollection} className="rounded-lg bg-[#4A6B41] px-3 py-1.5 text-xs font-semibold text-white cursor-pointer">Add</button>
              </div>
            </div>

            <div className="space-y-2 border-t border-[#E2DDD2] pt-3">
              <h2 className="font-bold text-sm">Upload Study Document</h2>
              <div className="grid grid-cols-2 gap-2 text-[11px]">
                <label>Chunk size <input type="number" value={chunkSize} onChange={(e) => setChunkSize(Number(e.target.value))} className="w-full mt-0.5 rounded border border-[#D4CEC2] px-2 py-1" /></label>
                <label>Overlap <input type="number" value={chunkOverlap} onChange={(e) => setChunkOverlap(Number(e.target.value))} className="w-full mt-0.5 rounded border border-[#D4CEC2] px-2 py-1" /></label>
              </div>
              <label className="flex items-center justify-center gap-2 rounded-xl border-2 border-dashed border-[#D4CEC2] p-3 text-xs font-semibold cursor-pointer hover:bg-[#FAF8F2]">
                <Upload className="h-4 w-4 text-[#0F766E]" aria-hidden="true" />
                <span>PDF, DOCX, TXT, CSV, JSON</span>
                <input type="file" accept=".pdf,.docx,.txt,.csv,.json" onChange={handleUpload} className="sr-only" />
              </label>
            </div>

            <div className="space-y-1.5 border-t border-[#E2DDD2] pt-3">
              <h2 className="font-bold text-sm">Indexed Files ({docs.length})</h2>
              <ul className="space-y-1.5 max-h-64 overflow-y-auto text-xs">
                {docs.map((d) => (
                  <li key={d.filename} className="flex items-center justify-between gap-2 rounded-lg bg-[#FAF8F2] border border-[#E2DDD2] px-2.5 py-1.5">
                    <div className="min-w-0">
                      <p className="font-semibold truncate">{d.filename}</p>
                      <p className="text-[10px] text-[#4A5568]">{d.chunk_count} chunks · {d.owner_id === 'system' ? 'corpus' : 'yours'}</p>
                    </div>
                    {d.owner_id !== 'system' && (
                      <button type="button" onClick={() => handleDeleteDoc(d.filename)} aria-label={`Delete ${d.filename}`} className="text-red-700 hover:bg-red-50 p-1 rounded cursor-pointer">
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          </div>

          <div className="lg:col-span-2 space-y-4">
            <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-3">
              <textarea rows={2} value={question} onChange={(e) => setQuestion(e.target.value)} className="w-full rounded-lg border border-[#D4CEC2] p-2.5 text-sm" aria-label="RAG question" />
              <div className="flex flex-wrap gap-2 items-center text-xs">
                <select value={docFilter} onChange={(e) => setDocFilter(e.target.value)} className="rounded-lg border border-[#D4CEC2] px-2 py-1.5">
                  <option value="">All documents</option>
                  {docs.map((d) => <option key={d.filename} value={d.filename}>{d.filename}</option>)}
                </select>
                <label>Top-K <input type="number" min={1} max={10} value={topK} onChange={(e) => setTopK(Number(e.target.value))} className="w-14 ml-1 rounded border border-[#D4CEC2] px-1.5 py-1" /></label>
                <button type="button" onClick={runRagQuery} className="rounded-lg bg-[#0F766E] px-4 py-1.5 font-semibold text-white cursor-pointer">Ask Grounded RAG</button>
              </div>
            </div>

            {ragRes && (
              <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-[#4A6B41]">
                    {ragRes.synthesis_mode} · {ragRes.retrieval_latency_ms} ms · Citations verified: {ragRes.citation_report?.valid_markers}/{ragRes.citation_report?.total_markers}
                  </span>
                  <button type="button" onClick={() => speak(ragRes.answer)} className="inline-flex items-center gap-1 rounded border border-[#E2DDD2] px-2.5 py-1 text-xs font-semibold cursor-pointer">
                    <Volume2 className="h-3.5 w-3.5 text-[#0F766E]" /> Read
                  </button>
                </div>
                <p className="text-sm leading-relaxed">{ragRes.answer}</p>
                <div className="space-y-2 border-t border-[#E2DDD2] pt-3">
                  <p className="text-xs font-bold uppercase tracking-wider text-[#4A5568]">Retrieved Source Passages</p>
                  {ragRes.sources.map((s: any) => (
                    <div key={s.index} className="rounded-xl bg-[#FAF8F2] border border-[#E2DDD2] p-3 text-xs space-y-1">
                      <p className="font-bold text-[#0F1E36]">[{s.index}] {s.document} · Page {s.page} · Hybrid {s.score} (BM25 {s.bm25_norm}, TF-IDF {s.tfidf_cosine}, Dense {s.dense_cosine})</p>
                      <p className="text-[#4A5568]">{s.content}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {tab === 'embeddings' && (
        <div className="space-y-4">
          <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-3">
            <h2 className="font-bold text-sm">Side-by-Side Retrieval Comparison: TF-IDF vs BM25 vs Dense Embeddings</h2>
            <div className="flex gap-2">
              <input value={question} onChange={(e) => setQuestion(e.target.value)} className="flex-1 rounded-lg border border-[#D4CEC2] px-3 py-2 text-sm" />
              <button type="button" onClick={runCompare} className="rounded-lg bg-[#0F766E] px-4 py-2 text-sm font-semibold text-white cursor-pointer">Compare</button>
            </div>
            {compareRes && (
              <div className="grid gap-3 md:grid-cols-3 pt-2">
                {Object.entries(compareRes.methods).map(([name, m]: [string, any]) => (
                  <div key={name} className="vm-surface rounded-xl bg-[#FAF8F2] border border-[#E2DDD2] p-3 text-xs space-y-2">
                    <p className="font-bold uppercase text-[#0F766E]">{name} ({m.latency_ms} ms)</p>
                    {m.results.map((r: any) => (
                      <div key={r.rank} className="bg-white rounded border border-[#E2DDD2] p-2">
                        <p className="font-semibold">#{r.rank} {r.document} ({r.score})</p>
                        <p className="text-[11px] text-[#4A5568] line-clamp-2">{r.snippet}</p>
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            )}
          </div>
          <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-3">
            <h2 className="font-bold text-sm">Cosine Similarity Calculator</h2>
            <textarea rows={2} value={cosA} onChange={(e) => setCosA(e.target.value)} className="w-full rounded-lg border border-[#D4CEC2] p-2 text-xs" />
            <textarea rows={2} value={cosB} onChange={(e) => setCosB(e.target.value)} className="w-full rounded-lg border border-[#D4CEC2] p-2 text-xs" />
            <button type="button" onClick={runCosine} className="rounded-lg bg-[#4A6B41] px-4 py-1.5 text-xs font-semibold text-white cursor-pointer">Compute Similarity</button>
            {cosRes && (
              <p className="text-xs font-mono">TF-IDF Cosine: <strong>{cosRes.tfidf_cosine_similarity}</strong> · Jaccard Overlap: <strong>{cosRes.jaccard_lexical_overlap}</strong> · Shared terms: {cosRes.shared_terms.join(', ')}</p>
            )}
          </div>
        </div>
      )}

      {tab === 'eval' && (
        <div className="space-y-4">
          <button type="button" onClick={runEval} className="rounded-lg bg-[#0F766E] px-4 py-2 text-sm font-semibold text-white cursor-pointer">Run Live Evaluation & IVF Benchmark</button>
          {evalRes && (
            <div className="grid gap-3 sm:grid-cols-5 text-xs">
              {[
                ['Hit Rate@5', `${(evalRes.hit_rate_at_k * 100).toFixed(1)}%`],
                ['MRR', evalRes.mrr],
                ['NDCG@5', evalRes.ndcg_at_k],
                ['Citation Validity', `${(evalRes.citation_correctness * 100).toFixed(1)}%`],
                ['Avg Latency', `${evalRes.avg_retrieval_latency_ms} ms`],
              ].map(([k, v]) => (
                <div key={String(k)} className="vm-card rounded-xl border border-[#E2DDD2] bg-white p-3">
                  <p className="text-[#4A5568]">{k}</p>
                  <p className="text-xl font-extrabold text-[#0F1E36]">{v}</p>
                </div>
              ))}
            </div>
          )}
          {benchRes && (
            <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-2 text-xs">
              <h3 className="font-bold text-sm">Exact Flat vs Approximate IVF Trade-Off ({benchRes.num_vectors} chunks, {benchRes.dimensions}d)</h3>
              <p className="font-mono">Flat Exact: {benchRes.flat_exact_total_ms} ms (recall 1.00) · IVF (k={benchRes.ivf_n_clusters}, probe={benchRes.ivf_n_probe}): {benchRes.ivf_approx_total_ms} ms (recall {benchRes.ivf_recall_vs_exact})</p>
              <p className="text-[#4A5568]">{benchRes.explanation}</p>
            </div>
          )}
        </div>
      )}

      {tab === 'vectors' && (
        <div className="grid gap-4 md:grid-cols-2">
          {stores.map((s) => (
            <div key={s.backend_id} className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-2 text-xs">
              <div className="flex justify-between items-center">
                <h3 className="font-bold text-sm">{s.display_name}</h3>
                <span className={`px-2 py-0.5 rounded font-bold text-[10px] ${s.active ? 'bg-[#E9EFE6] text-[#3F5E36]' : 'bg-slate-100 text-slate-600'}`}>
                  {s.active ? 'Active' : s.configured ? 'Configured' : 'Not Configured'}
                </span>
              </div>
              <p className="font-mono text-[#0F766E]">Indexes: {s.supported_index_types.join(', ')}</p>
              <p className="text-[#4A5568]">{s.note}</p>
            </div>
          ))}
        </div>
      )}
    </AppLayout>
  );
};
