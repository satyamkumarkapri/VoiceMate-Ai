import React, { useEffect, useState } from 'react';
import { AppLayout } from '../components/AppLayout';
import { apiFetch } from '../services/apiClient';

interface Concept {
  id: string;
  title: string;
  layer: number;
  definition: string;
  example: string;
  why_it_matters: string;
}

interface ModelItem {
  id: string;
  name: string;
  provider: string;
  model_type: string;
  modalities: string[];
  context_window: number;
  max_output_tokens: number;
  pricing: { pricing_status: string; input_per_1m_usd: number | null; output_per_1m_usd: number | null; note: string };
  measured_latency_ms: number | null;
  latency_source: string | null;
  strengths: string[];
  limitations: string[];
  privacy: string;
  available: boolean;
}

interface TokResult {
  tokenizer_id: string;
  algorithm: string;
  vocab_size: number;
  tokens: string[];
  token_ids: number[];
  token_count: number;
  unk_count: number;
  detected_language: string;
  utf8_byte_count: number;
  chars_per_token: number;
  context_utilization_pct: number;
  context_warning: string;
  pricing_status: string;
  estimated_cost_usd: number | null;
  note: string;
}

const SAMPLE_TEXTS: Record<string, string> = {
  English: 'Transformers use self-attention to predict the next token accurately in VoiceMate AI.',
  Telugu: 'కిరణజన్య సంయోగక్రియ ద్వారా మొక్కలు ఆహారాన్ని తయారు చేస్తాయి.',
  Hindi: 'ट्रांसफॉर्मर मॉडल अगले टोकन की संभावना की भविष्यवाणी करते हैं।',
  Mixed: 'VoiceMate AI supports English, తెలుగు (Telugu), and हिन्दी (Hindi)!',
};

export const Module1GenAILabPage: React.FC = () => {
  const [tab, setTab] = useState<'concepts' | 'models' | 'tokenizers' | 'economics'>('tokenizers');
  const [concepts, setConcepts] = useState<Concept[]>([]);
  const [models, setModels] = useState<ModelItem[]>([]);
  const [demoInput, setDemoInput] = useState('What is photosynthesis?');
  const [demoRes, setDemoRes] = useState<Record<string, any> | null>(null);

  const [tokText, setTokText] = useState(SAMPLE_TEXTS.Mixed);
  const [tokComparisons, setTokComparisons] = useState<TokResult[]>([]);
  const [tokErr, setTokErr] = useState('');
  const [loading, setLoading] = useState(false);

  const [inTok, setInTok] = useState(1200);
  const [outTok, setOutTok] = useState(350);
  const [reqDay, setReqDay] = useState(250);
  const [econRes, setEconRes] = useState<Record<string, any> | null>(null);

  useEffect(() => {
    apiFetch<{ concepts: Concept[] }>('/module1-lab/concepts').then((d) => setConcepts(d.concepts)).catch(() => {});
    apiFetch<{ models: ModelItem[] }>('/module1-lab/models').then((d) => setModels(d.models)).catch(() => {});
  }, []);

  const runDiscVsGen = async () => {
    setLoading(true);
    try {
      const r = await apiFetch<Record<string, any>>('/module1-lab/disc-vs-gen', {
        method: 'POST',
        body: JSON.stringify({ text: demoInput }),
      });
      setDemoRes(r);
    } finally {
      setLoading(false);
    }
  };

  const runTokenCompare = async (textOverride?: string) => {
    const payloadText = textOverride ?? tokText;
    setLoading(true);
    setTokErr('');
    try {
      const r = await apiFetch<{ comparisons: TokResult[] }>('/module1-lab/tokenize/compare', {
        method: 'POST',
        body: JSON.stringify({ text: payloadText }),
      });
      setTokComparisons(r.comparisons);
    } catch (err) {
      setTokErr((err as Error).message);
    } finally {
      setLoading(false);
    }
  };

  const runEconomics = async () => {
    setLoading(true);
    try {
      const r = await apiFetch<Record<string, any>>('/module1-lab/economics', {
        method: 'POST',
        body: JSON.stringify({ input_tokens: inTok, output_tokens: outTok, requests_per_day: reqDay, days_per_month: 30 }),
      });
      setEconRes(r);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    runTokenCompare();
    runEconomics();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <AppLayout
      title="Module I · Generative AI & Tokenization Lab"
      subtitle="Live AI concepts, verified model catalog, multilingual BPE/WordPiece/SentencePiece tokenizers (EN/TE/HI), and token economics."
    >
      <div className="flex flex-wrap gap-2" role="tablist" aria-label="Module I sections">
        {[
          { id: 'tokenizers', label: 'Tokenization Lab' },
          { id: 'concepts', label: 'Concepts & Live Demo' },
          { id: 'models', label: 'Model Comparison' },
          { id: 'economics', label: 'Token Economics' },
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

      {tab === 'tokenizers' && (
        <div className="space-y-4">
          <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label htmlFor="tok-input" className="font-bold text-sm">Input text (English, Telugu, Hindi, or mixed)</label>
              <div className="flex flex-wrap gap-1.5">
                {Object.entries(SAMPLE_TEXTS).map(([lang, txt]) => (
                  <button
                    key={lang}
                    type="button"
                    onClick={() => { setTokText(txt); runTokenCompare(txt); }}
                    className="rounded-md bg-[#F1ECE1] px-2.5 py-1 text-xs font-semibold hover:bg-[#E2DDD2] cursor-pointer"
                  >
                    {lang}
                  </button>
                ))}
              </div>
            </div>
            <textarea
              id="tok-input"
              rows={3}
              value={tokText}
              onChange={(e) => setTokText(e.target.value)}
              className="w-full rounded-xl border border-[#D4CEC2] p-3 text-sm"
            />
            <button
              type="button"
              onClick={() => runTokenCompare()}
              disabled={loading || !tokText.trim()}
              className="rounded-lg bg-[#0F766E] px-4 py-2 text-sm font-semibold text-white hover:bg-[#0D625C] cursor-pointer disabled:opacity-50"
            >
              {loading ? 'Tokenizing...' : 'Compare All Real Tokenizers'}
            </button>
            {tokErr && <p className="text-sm text-red-700">{tokErr}</p>}
          </div>

          <div className="grid gap-4">
            {tokComparisons.map((r) => (
              <div key={r.tokenizer_id} className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="font-bold text-base">{r.algorithm}</h3>
                    <p className="vm-muted text-xs text-[#4A5568]">
                      Language: <strong>{r.detected_language}</strong> · Vocab: <strong>{r.vocab_size.toLocaleString()}</strong> · UTF-8 bytes: <strong>{r.utf8_byte_count}</strong> · Chars/token: <strong>{r.chars_per_token}</strong>
                    </p>
                  </div>
                  <div className="flex gap-2 text-xs font-bold">
                    <span className="rounded-full bg-[#E9EFE6] text-[#3F5E36] px-3 py-1">{r.token_count} tokens</span>
                    {r.unk_count > 0 && (
                      <span className="rounded-full bg-amber-100 text-amber-900 px-3 py-1">{r.unk_count} &lt;unk&gt;</span>
                    )}
                  </div>
                </div>
                <div className="flex flex-wrap gap-1.5" aria-label="Token pieces">
                  {r.tokens.map((piece, idx) => (
                    <span
                      key={idx}
                      title={`Token ID: ${r.token_ids[idx]}`}
                      className="inline-flex items-center gap-1 rounded border border-[#D4CEC2] bg-[#FAF8F2] px-2 py-0.5 text-xs font-mono"
                    >
                      <span>{piece === ' ' ? '␣' : piece}</span>
                      <span className="text-[10px] text-[#4A6B41]">{r.token_ids[idx]}</span>
                    </span>
                  ))}
                </div>
                <p className="vm-muted text-xs text-[#4A5568]">{r.note}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {tab === 'concepts' && (
        <div className="space-y-4">
          <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-3">
            <h2 className="font-bold text-base">Live Demo: Discriminative vs Generative (Actual PyTorch Checkpoints)</h2>
            <div className="flex flex-col sm:flex-row gap-2">
              <input
                type="text"
                value={demoInput}
                onChange={(e) => setDemoInput(e.target.value)}
                className="flex-1 rounded-lg border border-[#D4CEC2] px-3 py-2 text-sm"
                aria-label="Prompt for discriminative vs generative demo"
              />
              <button
                type="button"
                onClick={runDiscVsGen}
                className="rounded-lg bg-[#0F766E] px-4 py-2 text-sm font-semibold text-white cursor-pointer"
              >
                Run Both Models
              </button>
            </div>
            {demoRes && (
              <div className="grid gap-4 md:grid-cols-2 pt-2">
                <div className="vm-surface rounded-xl bg-[#F1ECE1] p-4 space-y-2 text-sm">
                  <p className="font-bold text-[#3F5E36]">Discriminative · P(label | text)</p>
                  <p className="text-xs text-[#4A5568]">{demoRes.discriminative?.model}</p>
                  <p>Predicted Intent: <strong>{demoRes.discriminative?.predicted_label}</strong></p>
                  <ul className="space-y-1 text-xs">
                    {(demoRes.discriminative?.top_predictions || []).map((p: any) => (
                      <li key={p.label}>{p.label}: {(p.probability * 100).toFixed(1)}%</li>
                    ))}
                  </ul>
                </div>
                <div className="vm-surface rounded-xl bg-[#E9EFE6] p-4 space-y-2 text-sm">
                  <p className="font-bold text-[#0F766E]">Generative · P(next token | context)</p>
                  <p className="text-xs text-[#4A5568]">{demoRes.generative?.model}</p>
                  <p className="text-xs"><strong>Continuation:</strong> {demoRes.generative?.continuation}</p>
                  <div className="flex flex-wrap gap-1.5 text-xs">
                    {(demoRes.generative?.next_token_candidates || []).map((c: any) => (
                      <span key={c.token} className="rounded bg-white px-2 py-0.5 font-mono">
                        {c.token} ({(c.probability * 100).toFixed(1)}%)
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="grid gap-3 md:grid-cols-2">
            {concepts.map((c) => (
              <article key={c.id} className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-4 space-y-1.5">
                <div className="flex items-center justify-between">
                  <h3 className="font-bold text-sm">{c.title}</h3>
                  <span className="text-[10px] font-bold uppercase px-2 py-0.5 rounded bg-[#F1ECE1] text-[#4A6B41]">Layer {c.layer}</span>
                </div>
                <p className="text-sm text-[#0F1E36]">{c.definition}</p>
                <p className="vm-muted text-xs text-[#4A5568]"><strong>In VoiceMate:</strong> {c.example}</p>
                <p className="vm-muted text-xs text-[#4A6B41]"><strong>Why it matters:</strong> {c.why_it_matters}</p>
              </article>
            ))}
          </div>
        </div>
      )}

      {tab === 'models' && (
        <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#F1ECE1] border-b border-[#E2DDD2] uppercase tracking-wider text-[11px]">
              <tr>
                <th className="p-3">Model</th>
                <th className="p-3">Type</th>
                <th className="p-3">Context / Out</th>
                <th className="p-3">Pricing (Never Invented)</th>
                <th className="p-3">Latency</th>
                <th className="p-3">Privacy & Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2DDD2]">
              {models.map((m) => (
                <tr key={m.id}>
                  <td className="p-3 font-semibold">{m.name}<div className="text-[11px] font-normal text-[#4A5568]">{m.provider}</div></td>
                  <td className="p-3">{m.model_type}<div className="text-[11px] text-[#4A5568]">{m.modalities.join(', ')}</div></td>
                  <td className="p-3 font-mono">{m.context_window.toLocaleString()} / {m.max_output_tokens.toLocaleString()}</td>
                  <td className="p-3">
                    {m.pricing.pricing_status === 'local_free' ? (
                      <span className="text-[#3F5E36] font-semibold">$0.00 API (Local)</span>
                    ) : m.pricing.input_per_1m_usd !== null ? (
                      <span>In: ${m.pricing.input_per_1m_usd}/1M · Out: ${m.pricing.output_per_1m_usd}/1M</span>
                    ) : (
                      <span className="text-amber-800">Unverified (configure env)</span>
                    )}
                  </td>
                  <td className="p-3 font-mono">{m.measured_latency_ms ? `${m.measured_latency_ms} ms` : (m.latency_source || '—')}</td>
                  <td className="p-3">
                    <span className={`inline-block rounded px-2 py-0.5 text-[10px] font-bold ${m.available ? 'bg-[#E9EFE6] text-[#3F5E36]' : 'bg-slate-100 text-slate-600'}`}>
                      {m.available ? 'Available' : 'Not Configured'}
                    </span>
                    <div className="text-[11px] text-[#4A5568] mt-1">{m.privacy}</div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {tab === 'economics' && (
        <div className="space-y-4">
          <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 grid gap-4 sm:grid-cols-4 items-end">
            <label className="text-xs font-semibold space-y-1">
              <span>Input tokens / request</span>
              <input type="number" min={0} value={inTok} onChange={(e) => setInTok(Number(e.target.value))} className="w-full rounded-lg border border-[#D4CEC2] px-3 py-2 text-sm" />
            </label>
            <label className="text-xs font-semibold space-y-1">
              <span>Output tokens / request</span>
              <input type="number" min={0} value={outTok} onChange={(e) => setOutTok(Number(e.target.value))} className="w-full rounded-lg border border-[#D4CEC2] px-3 py-2 text-sm" />
            </label>
            <label className="text-xs font-semibold space-y-1">
              <span>Requests / day</span>
              <input type="number" min={1} value={reqDay} onChange={(e) => setReqDay(Number(e.target.value))} className="w-full rounded-lg border border-[#D4CEC2] px-3 py-2 text-sm" />
            </label>
            <button type="button" onClick={runEconomics} className="rounded-lg bg-[#0F766E] px-4 py-2 text-sm font-semibold text-white cursor-pointer">
              Recalculate
            </button>
          </div>

          {econRes && (
            <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-4">
              <div className="grid gap-3 sm:grid-cols-3 text-sm">
                <div className="vm-surface rounded-xl bg-[#F1ECE1] p-3">
                  <p className="text-xs text-[#4A5568]">Total tokens / request</p>
                  <p className="text-xl font-extrabold">{econRes.total_tokens_per_request.toLocaleString()}</p>
                </div>
                <div className="vm-surface rounded-xl bg-[#F1ECE1] p-3">
                  <p className="text-xs text-[#4A5568]">Monthly requests</p>
                  <p className="text-xl font-extrabold">{econRes.monthly_requests.toLocaleString()}</p>
                </div>
                <div className="vm-surface rounded-xl bg-[#E9EFE6] p-3">
                  <p className="text-xs text-[#4A5568]">Monthly total tokens</p>
                  <p className="text-xl font-extrabold">{econRes.monthly_total_tokens.toLocaleString()}</p>
                </div>
              </div>
              <p className="text-xs text-[#4A5568]">{econRes.explanation}</p>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#F1ECE1] border-b border-[#E2DDD2]">
                    <tr>
                      <th className="p-2.5">Model</th>
                      <th className="p-2.5">Context Used</th>
                      <th className="p-2.5">Status</th>
                      <th className="p-2.5">Monthly API Cost</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E2DDD2]">
                    {econRes.models.map((m: any) => (
                      <tr key={m.model_id}>
                        <td className="p-2.5 font-semibold">{m.name}</td>
                        <td className="p-2.5 font-mono">{m.context_utilization_pct}% ({m.context_window.toLocaleString()})</td>
                        <td className="p-2.5">
                          <span className={`rounded px-2 py-0.5 text-[10px] font-bold ${
                            m.warning === 'ok' ? 'bg-[#E9EFE6] text-[#3F5E36]' : 'bg-red-100 text-red-800'
                          }`}>{m.warning}</span>
                        </td>
                        <td className="p-2.5 font-mono">
                          {m.estimated_monthly_cost_usd === null ? 'Unverified pricing' : `$${m.estimated_monthly_cost_usd.toFixed(4)}`}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </AppLayout>
  );
};
