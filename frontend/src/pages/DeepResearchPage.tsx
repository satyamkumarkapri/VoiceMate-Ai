import React, { useState, useEffect } from 'react';
import { useSearchParams } from 'react-router-dom';
import ReactMarkdown from 'react-markdown';
import {
  Sparkles,
  Search,
  Volume2,
  Square,
  Download,
  ExternalLink,
  ListChecks,
  BookOpen,
  AlertCircle,
  Loader2,
} from 'lucide-react';
import { apiRootFetch } from '../services/apiClient';
import { useAccessibility } from '../context/AccessibilityContext';
import { AppLayout } from '../components/AppLayout';

interface ResearchSource {
  title: string;
  url: string;
  domain: string;
  snippet: string;
  published_date?: string;
  source_type?: string;
  subquestion?: string;
}

interface ResearchResponse {
  topic: string;
  subquestions: string[];
  report: string;
  sources: ResearchSource[];
  model_used: string;
  status: string;
}

const SUGGESTED_TOPICS = [
  'How do Transformers use self-attention compared to RNNs?',
  'Accessible STEM education technologies for visually impaired learners',
  'Photosynthesis light-dependent vs Calvin cycle reactions',
  'Retrieval-Augmented Generation vs fine-tuning for factual accuracy',
];

export function DeepResearchPage() {
  const [searchParams] = useSearchParams();
  const initialQuery = searchParams.get('q') || '';
  const [topic, setTopic] = useState(initialQuery);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ResearchResponse | null>(null);
  const { speak, stopSpeech, isSpeaking, announce } = useAccessibility();

  const runResearch = async (queryText: string) => {
    const trimmed = queryText.trim();
    if (!trimmed) return;
    setLoading(true);
    setError(null);
    announce(`Starting deep research on ${trimmed}`);
    try {
      const data = await apiRootFetch<ResearchResponse>('/research', {
        method: 'POST',
        body: JSON.stringify({ topic: trimmed }),
      });
      setResult(data);
      announce(`Deep research completed with ${data.sources.length} sources.`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Deep research failed';
      setError(msg);
      announce(`Deep research error: ${msg}`);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (initialQuery) {
      runResearch(initialQuery);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    runResearch(topic);
  };

  const handleReadAloud = () => {
    if (!result) return;
    if (isSpeaking) {
      stopSpeech();
      return;
    }
    const plain = result.report.replace(/[#*`_>]/g, ' ');
    speak(`Deep Research Report for ${result.topic}. ${plain}`);
  };

  const handleExportMarkdown = () => {
    if (!result) return;
    const sourcesMd = result.sources
      .map((s, idx) => `${idx + 1}. [${s.title}](${s.url}) (${s.domain}${s.published_date ? `, ${s.published_date}` : ''})`)
      .join('\n');
    const md = `# Deep Research: ${result.topic}\n\n## Subquestions Investigated\n${result.subquestions
      .map((q) => `- ${q}`)
      .join('\n')}\n\n## Report\n\n${result.report}\n\n## Sources\n\n${sourcesMd}\n`;
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `voicemate-research-${Date.now()}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <AppLayout title="Deep Research">
      <div className="max-w-5xl mx-auto space-y-6">
      <header className="space-y-2">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-teal-50 border border-teal-200 text-teal-800 text-xs font-medium">
          <Sparkles className="w-3.5 h-3.5" aria-hidden="true" />
          Multi-Step Deep Research
        </div>
        <h1 className="text-3xl font-bold text-slate-900 tracking-tight">
          Deep Research Workspace
        </h1>
        <p className="text-slate-600 max-w-2xl">
          Decompose complex topics into subquestions, retrieve live web and academic evidence, and synthesize a structured, cited report.
        </p>
      </header>

      <form onSubmit={handleSubmit} className="bg-white rounded-2xl border border-slate-200 shadow-sm p-4 space-y-3">
        <label htmlFor="research-topic" className="block text-sm font-medium text-slate-800">
          Research Topic or Complex Question
        </label>
        <div className="flex flex-col sm:flex-row gap-3">
          <input
            id="research-topic"
            type="text"
            value={topic}
            onChange={(e) => setTopic(e.target.value)}
            placeholder="e.g., Compare attention mechanisms in Transformers vs State Space Models"
            className="flex-1 px-4 py-3 rounded-xl border border-slate-300 bg-stone-50 text-slate-900 focus:outline-none focus:ring-2 focus:ring-teal-600"
            disabled={loading}
          />
          <button
            type="submit"
            disabled={loading || !topic.trim()}
            className="inline-flex items-center justify-center gap-2 px-6 py-3 rounded-xl bg-slate-900 text-white font-medium hover:bg-slate-800 disabled:opacity-50 transition-colors"
          >
            {loading ? <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" /> : <Search className="w-4 h-4" aria-hidden="true" />}
            {loading ? 'Researching...' : 'Start Research'}
          </button>
        </div>
        <div className="flex flex-wrap gap-2 pt-1">
          {SUGGESTED_TOPICS.map((item) => (
            <button
              key={item}
              type="button"
              onClick={() => {
                setTopic(item);
                runResearch(item);
              }}
              className="text-xs px-3 py-1.5 rounded-lg bg-stone-100 hover:bg-stone-200 text-slate-700 border border-stone-200 transition-colors text-left"
            >
              {item}
            </button>
          ))}
        </div>
      </form>

      {error && (
        <div role="alert" className="flex items-start justify-between gap-3 p-4 rounded-xl bg-red-50 border border-red-200 text-red-800">
          <div className="flex items-start gap-3">
            <AlertCircle className="w-5 h-5 shrink-0 mt-0.5" aria-hidden="true" />
            <div>
              <p className="font-medium">Research failed</p>
              <p className="text-sm">{error}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => runResearch(topic)}
            className="px-3 py-1.5 rounded-lg border border-red-300 bg-white text-xs font-semibold text-red-800 hover:bg-red-100 shrink-0"
          >
            Retry
          </button>
        </div>
      )}

      {loading && (
        <div className="bg-white rounded-2xl border border-slate-200 p-8 text-center space-y-3" aria-live="polite">
          <Loader2 className="w-8 h-8 animate-spin text-teal-700 mx-auto" aria-hidden="true" />
          <p className="text-slate-800 font-medium">Breaking down topic and gathering verified sources...</p>
          <p className="text-sm text-slate-500">Searching web &amp; arXiv, deduplicating evidence, and synthesizing findings.</p>
        </div>
      )}

      {result && !loading && (
        <div className="space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-3 bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
            <div className="text-sm text-slate-600">
              <span className="font-semibold text-slate-900">{result.sources.length}</span> verified sources
              {' • '}
              <span>Model: <code className="text-xs bg-stone-100 px-1.5 py-0.5 rounded">{result.model_used}</code></span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleReadAloud}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-xl border border-slate-300 bg-white hover:bg-stone-50 text-slate-800 text-sm font-medium"
              >
                {isSpeaking ? <Square className="w-4 h-4 text-red-600" aria-hidden="true" /> : <Volume2 className="w-4 h-4 text-teal-700" aria-hidden="true" />}
                {isSpeaking ? 'Stop Reading' : 'Read Aloud'}
              </button>
              <button
                type="button"
                onClick={handleExportMarkdown}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-teal-700 hover:bg-teal-800 text-white text-sm font-medium"
              >
                <Download className="w-4 h-4" aria-hidden="true" />
                Export Markdown
              </button>
            </div>
          </div>

          {result.subquestions.length > 0 && (
            <section aria-labelledby="subquestions-heading" className="bg-stone-50 rounded-2xl border border-stone-200 p-5 space-y-3">
              <h2 id="subquestions-heading" className="text-base font-semibold text-slate-900 flex items-center gap-2">
                <ListChecks className="w-5 h-5 text-teal-700" aria-hidden="true" />
                Subquestions Investigated
              </h2>
              <ul className="grid sm:grid-cols-2 gap-2.5">
                {result.subquestions.map((sq, idx) => (
                  <li key={idx} className="bg-white rounded-xl border border-stone-200 px-3.5 py-2.5 text-sm text-slate-700">
                    <span className="font-semibold text-teal-700 mr-1.5">{idx + 1}.</span>
                    {sq}
                  </li>
                ))}
              </ul>
            </section>
          )}

          <article aria-labelledby="report-heading" className="bg-white rounded-2xl border border-slate-200 p-6 sm:p-8 shadow-sm prose prose-slate max-w-none">
            <h2 id="report-heading" className="sr-only">Synthesized Research Report</h2>
            <ReactMarkdown>{result.report}</ReactMarkdown>
          </article>

          <section aria-labelledby="sources-heading" className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm space-y-4">
            <h2 id="sources-heading" className="text-lg font-semibold text-slate-900 flex items-center gap-2">
              <BookOpen className="w-5 h-5 text-teal-700" aria-hidden="true" />
              Cited Sources ({result.sources.length})
            </h2>
            {result.sources.length === 0 ? (
              <p className="text-sm text-slate-600">No external sources were returned for this query.</p>
            ) : (
              <div className="grid gap-3">
                {result.sources.map((src, idx) => (
                  <div key={`${src.url}-${idx}`} className="p-4 rounded-xl border border-slate-200 bg-stone-50/70 space-y-1.5">
                    <div className="flex items-start justify-between gap-3">
                      <a
                        href={src.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="font-medium text-slate-900 hover:text-teal-700 inline-flex items-center gap-1.5"
                      >
                        <span>[{idx + 1}] {src.title}</span>
                        <ExternalLink className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      </a>
                      <span className="text-xs px-2 py-0.5 rounded-full bg-white border border-slate-200 text-slate-600 shrink-0">
                        {src.domain}
                      </span>
                    </div>
                    {src.snippet && <p className="text-sm text-slate-600">{src.snippet}</p>}
                    <div className="flex flex-wrap gap-3 text-xs text-slate-500">
                      {src.source_type && <span>Type: {src.source_type}</span>}
                      {src.published_date && <span>Date: {src.published_date}</span>}
                      {src.subquestion && <span>Subquestion: {src.subquestion}</span>}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      )}
      </div>
    </AppLayout>
  );
}
