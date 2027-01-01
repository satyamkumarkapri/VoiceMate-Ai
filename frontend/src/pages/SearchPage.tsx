import React, { useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import ReactMarkdown from 'react-markdown';
import { BookOpen, FileText, Globe, Search, Volume2 } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { SpeakButton } from '../components/accessibility/SpeakButton';
import { StatusBadge } from '../components/ui';
import { useAccessibility } from '../context/AccessibilityContext';
import { apiRootFetch, ApiError } from '../services/apiClient';

interface SearchResultItem {
  title: string;
  url: string;
  domain: string;
  snippet: string;
  published_date?: string;
  source_type: string;
}

interface SearchResponse {
  query: string;
  status: string;
  overview: string;
  web_results: SearchResultItem[];
  academic_results: SearchResultItem[];
  document_results: { document: string; page: number; content: string }[];
  related_questions: string[];
}

export const SearchPage: React.FC = () => {
  const { speak } = useAccessibility();
  const [searchParams] = useSearchParams();
  const [query, setQuery] = useState(searchParams.get('q') || '');
  const [tab, setTab] = useState<'all' | 'web' | 'academic' | 'docs'>('all');
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [history, setHistory] = useState<{ id: string; query: string }[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const loadHistory = () => {
    apiRootFetch<{ history: { id: string; query: string }[] }>('/search/history')
      .then((r) => setHistory(r.history || []))
      .catch(() => null);
  };

  const runSearch = async (qStr: string) => {
    if (!qStr.trim()) return;
    setLoading(true);
    setError('');
    try {
      const res = await apiRootFetch<SearchResponse>('/search', {
        method: 'POST',
        body: JSON.stringify({ query: qStr, include_academic: true, include_documents: true, limit: 6 }),
      });
      setResult(res);
      loadHistory();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Search failed.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadHistory();
    const initial = searchParams.get('q');
    if (initial) runSearch(initial);
  }, []);

  return (
    <AppLayout title="Universal AI Search">
      <div className="space-y-6">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            runSearch(query);
          }}
          className="vm-card rounded-2xl border border-slate-200 bg-white p-4 shadow-sm flex gap-3"
        >
          <Search className="h-5 w-5 text-slate-400 self-center" aria-hidden="true" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search the live web, arXiv academic papers, and your uploaded documents..."
            aria-label="Universal search query"
            className="flex-1 py-2 text-base focus:outline-none bg-transparent"
          />
          <button type="submit" disabled={loading} className="rounded-xl bg-[#0F1E36] px-5 py-2.5 text-sm font-bold text-white cursor-pointer">
            {loading ? 'Searching...' : 'Search'}
          </button>
        </form>

        {error && (
          <div role="alert" className="rounded-xl bg-rose-50 border border-rose-200 p-3 text-sm text-rose-800 flex items-center justify-between gap-3">
            <span>{error}</span>
            <button
              type="button"
              onClick={() => runSearch(query)}
              className="rounded-lg border border-rose-300 bg-white px-3 py-1 text-xs font-semibold text-rose-800 hover:bg-rose-100 shrink-0"
            >
              Retry
            </button>
          </div>
        )}

        {!result && !loading && (
          <section className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-6 shadow-sm space-y-5">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h2 className="text-lg font-bold">Search Web, Academic Papers & Your Notes</h2>
                <p className="vm-muted text-sm text-[#4A5568] mt-1">
                  Combines live web sources, arXiv research papers, and your private RAG documents with clickable citations.
                </p>
              </div>
              <SpeakButton
                text="Universal AI Search. Enter any question or pick a suggested topic below to search live web sources, arXiv academic papers, and your uploaded documents."
                label="Read search instructions aloud"
              />
            </div>

            <div className="space-y-2">
              <p className="text-xs font-bold uppercase tracking-wider text-[#4A5568] vm-muted">Suggested Queries</p>
              <div className="flex flex-wrap gap-2">
                {[
                  'Explain KL University B.Tech CSE programme',
                  'Latest Python 3.13 features',
                  'Attention Is All You Need arXiv',
                  'Complete DBMS syllabus units',
                  'Photosynthesis light-dependent reactions',
                  'India NEP 2020 higher education',
                ].map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => {
                      setQuery(s);
                      runSearch(s);
                    }}
                    className="rounded-xl border border-[#E2DDD2] bg-[#FAF8F2] px-3 py-1.5 text-xs font-semibold hover:bg-[#F1ECE1] cursor-pointer"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>

            {history.length > 0 && (
              <div className="space-y-2 border-t border-[#E2DDD2] pt-4">
                <p className="text-xs font-bold uppercase tracking-wider text-[#4A5568] vm-muted">Recent Searches</p>
                <div className="flex flex-wrap gap-2">
                  {history.slice(0, 6).map((h) => (
                    <button
                      key={h.id}
                      type="button"
                      onClick={() => {
                        setQuery(h.query);
                        runSearch(h.query);
                      }}
                      className="rounded-lg border border-[#E2DDD2] px-2.5 py-1 text-xs hover:bg-[#F1ECE1] cursor-pointer"
                    >
                      {h.query}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </section>
        )}

        {result && (
          <div className="grid gap-6 lg:grid-cols-3">
            <div className="lg:col-span-2 space-y-5">
              {/* AI Overview */}
              <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-3">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <h2 className="text-lg font-bold">AI Overview</h2>
                    <StatusBadge label={`Web: ${result.status}`} tone={result.status === 'ok' ? 'olive' : 'amber'} />
                  </div>
                  <button type="button" onClick={() => speak(result.overview, true)} className="inline-flex items-center gap-1 text-sm font-semibold text-[#0D9488] cursor-pointer">
                    <Volume2 className="h-4 w-4" /> Listen
                  </button>
                </div>
                <div className="prose prose-sm max-w-none leading-relaxed">
                  <ReactMarkdown>{result.overview}</ReactMarkdown>
                </div>
              </section>

              {/* Filter Tabs */}
              <div className="flex flex-wrap gap-2">
                {[
                  { id: 'all', label: 'All Sources' },
                  { id: 'web', label: `Web (${result.web_results.length})` },
                  { id: 'academic', label: `Academic (${result.academic_results.length})` },
                  { id: 'docs', label: `My Documents (${result.document_results.length})` },
                ].map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setTab(t.id as typeof tab)}
                    className={`rounded-xl px-3.5 py-1.5 text-xs font-bold cursor-pointer ${
                      tab === t.id ? 'bg-[#0F1E36] text-white' : 'bg-white border border-slate-300'
                    }`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>

              {/* Web Results */}
              {(tab === 'all' || tab === 'web') && result.web_results.length > 0 && (
                <section className="space-y-3">
                  <h3 className="text-sm font-bold uppercase tracking-wider text-slate-600 flex items-center gap-1.5">
                    <Globe className="h-4 w-4 text-[#0D9488]" /> Web Results
                  </h3>
                  {result.web_results.map((r, i) => (
                    <article key={i} className="vm-card rounded-2xl border border-slate-200 bg-white p-4 shadow-sm space-y-1">
                      <div className="flex items-center justify-between text-xs text-slate-500">
                        <span>{r.domain}</span>
                        {r.published_date && <span>{r.published_date}</span>}
                      </div>
                      <a href={r.url} target="_blank" rel="noreferrer" className="font-bold text-[#0F1E36] hover:text-[#0D9488] hover:underline block">
                        {r.title}
                      </a>
                      <p className="text-sm text-slate-600">{r.snippet}</p>
                    </article>
                  ))}
                </section>
              )}

              {/* Academic Results */}
              {(tab === 'all' || tab === 'academic') && result.academic_results.length > 0 && (
                <section className="space-y-3">
                  <h3 className="text-sm font-bold uppercase tracking-wider text-slate-600 flex items-center gap-1.5">
                    <BookOpen className="h-4 w-4 text-[#4D7C0F]" /> Academic Papers (arXiv)
                  </h3>
                  {result.academic_results.map((r, i) => (
                    <article key={i} className="vm-card rounded-2xl border border-slate-200 bg-white p-4 shadow-sm space-y-1">
                      <div className="flex items-center justify-between text-xs text-slate-500">
                        <span>arxiv.org</span>
                        {r.published_date && <span>Published: {r.published_date}</span>}
                      </div>
                      <a href={r.url} target="_blank" rel="noreferrer" className="font-bold text-[#0F1E36] hover:text-[#0D9488] hover:underline block">
                        {r.title}
                      </a>
                      <p className="text-sm text-slate-600">{r.snippet}</p>
                    </article>
                  ))}
                </section>
              )}

              {/* Private Documents */}
              {(tab === 'all' || tab === 'docs') && result.document_results.length > 0 && (
                <section className="space-y-3">
                  <h3 className="text-sm font-bold uppercase tracking-wider text-slate-600 flex items-center gap-1.5">
                    <FileText className="h-4 w-4 text-[#0F1E36]" /> Your Private Documents
                  </h3>
                  {result.document_results.map((d, i) => (
                    <article key={i} className="vm-card rounded-2xl border border-teal-200 bg-teal-50/40 p-4 space-y-1">
                      <p className="text-xs font-bold text-[#0D9488]">{d.document} — Page {d.page}</p>
                      <p className="text-sm text-slate-700">{d.content}</p>
                    </article>
                  ))}
                </section>
              )}
            </div>

            {/* Related Questions & Search History */}
            <aside className="space-y-5">
              <div className="vm-card rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                <h3 className="font-bold text-sm uppercase tracking-wider text-slate-600">Related Questions</h3>
                <div className="space-y-2">
                  {result.related_questions.map((rq) => (
                    <button
                      key={rq}
                      type="button"
                      onClick={() => {
                        setQuery(rq);
                        runSearch(rq);
                      }}
                      className="w-full text-left rounded-xl border border-slate-200 p-2.5 text-xs font-semibold hover:border-[#0D9488] cursor-pointer"
                    >
                      {rq}
                    </button>
                  ))}
                </div>
              </div>

              {history.length > 0 && (
                <div className="vm-card rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                  <h3 className="font-bold text-sm uppercase tracking-wider text-slate-600">Recent Searches</h3>
                  <ul className="space-y-1.5 text-xs">
                    {history.slice(0, 6).map((h) => (
                      <li key={h.id}>
                        <button
                          type="button"
                          onClick={() => {
                            setQuery(h.query);
                            runSearch(h.query);
                          }}
                          className="text-left text-[#0D9488] hover:underline truncate w-full cursor-pointer"
                        >
                          {h.query}
                        </button>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </aside>
          </div>
        )}
      </div>
    </AppLayout>
  );
};
