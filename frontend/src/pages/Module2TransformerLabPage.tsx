import React, { useEffect, useState } from 'react';
import { AppLayout } from '../components/AppLayout';
import { apiFetch } from '../services/apiClient';

export const Module2TransformerLabPage: React.FC = () => {
  const [tab, setTab] = useState<'attention' | 'next-token' | 'architectures' | 'decoding' | 'lifecycle'>('attention');
  const [text, setText] = useState('What is photosynthesis in plant cells');
  const [modelType, setModelType] = useState<'encoder' | 'decoder' | 'seq2seq_cross'>('decoder');
  const [layerIdx, setLayerIdx] = useState(0);
  const [headIdx, setHeadIdx] = useState(0);
  const [attnRes, setAttnRes] = useState<any>(null);

  const [ntpRes, setNtpRes] = useState<any>(null);
  const [greedy, setGreedy] = useState(true);
  const [temp, setTemp] = useState(0.8);
  const [topK, setTopK] = useState(20);
  const [topP, setTopP] = useState(0.9);
  const [decRes, setDecRes] = useState<any>(null);
  const [archComp, setArchComp] = useState<any>(null);
  const [archTrace, setArchTrace] = useState<any>(null);
  const [lifecycle, setLifecycle] = useState<any>(null);
  const [err, setErr] = useState('');

  const runAttention = async () => {
    setErr('');
    try {
      const r = await apiFetch<any>('/module2-lab/attention', {
        method: 'POST',
        body: JSON.stringify({ text, model_type: modelType, layer_index: layerIdx }),
      });
      setAttnRes(r);
      setHeadIdx(0);
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  const runNextToken = async () => {
    setErr('');
    try {
      const r = await apiFetch<any>('/module2-lab/next-token', {
        method: 'POST',
        body: JSON.stringify({ prompt: text, steps: 6, top_k_display: 8, temperature: temp, top_k_sample: topK, top_p: topP, greedy }),
      });
      setNtpRes(r);
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  const runArchCompare = async () => {
    setErr('');
    try {
      const [c, t] = await Promise.all([
        apiFetch<any>('/module2-lab/compare-architectures', { method: 'POST', body: JSON.stringify({ text }) }),
        apiFetch<any>('/module2-lab/architecture-trace', { method: 'POST', body: JSON.stringify({ text, model_type: modelType === 'seq2seq_cross' ? 'seq2seq' : modelType }) }),
      ]);
      setArchComp(c);
      setArchTrace(t);
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  const runDecoding = async () => {
    setErr('');
    try {
      const r = await apiFetch<any>('/module2-lab/decoding-playground', {
        method: 'POST',
        body: JSON.stringify({ prompt: text, max_new_tokens: 20, temperature: temp, top_k: topK, top_p: topP }),
      });
      setDecRes(r);
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  useEffect(() => {
    runAttention();
    apiFetch<any>('/module2-lab/lifecycle').then(setLifecycle).catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const currentHead = attnRes?.heads?.[headIdx];

  return (
    <AppLayout
      title="Module II · Transformer Architecture Laboratory"
      subtitle="Real Q/K/V attention matrices, next-token softmax logits, BERT/GPT/T5 checkpoint comparisons, decoding sampling, and disk training curves."
    >
      <div className="flex flex-wrap gap-2" role="tablist">
        {[
          { id: 'attention', label: 'Attention Visualizer' },
          { id: 'next-token', label: 'Next-Token Logits' },
          { id: 'architectures', label: 'BERT vs GPT vs T5' },
          { id: 'decoding', label: 'Decoding Playground' },
          { id: 'lifecycle', label: 'Training Lifecycle' },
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

      <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-4 flex flex-wrap gap-3 items-end">
        <label className="flex-1 min-w-[240px] text-xs font-semibold space-y-1">
          <span>Input text / prompt</span>
          <input
            type="text"
            value={text}
            onChange={(e) => setText(e.target.value)}
            className="w-full rounded-lg border border-[#D4CEC2] px-3 py-2 text-sm"
          />
        </label>
        {(tab === 'attention' || tab === 'architectures') && (
          <label className="text-xs font-semibold space-y-1">
            <span>Architecture</span>
            <select value={modelType} onChange={(e) => setModelType(e.target.value as any)} className="rounded-lg border border-[#D4CEC2] px-3 py-2 text-sm">
              <option value="encoder">Encoder-Only (BERT)</option>
              <option value="decoder">Decoder-Only (GPT Causal)</option>
              <option value="seq2seq_cross">Seq2Seq Cross-Attention (T5)</option>
            </select>
          </label>
        )}
        <button
          type="button"
          onClick={() => {
            if (tab === 'attention') runAttention();
            if (tab === 'next-token') runNextToken();
            if (tab === 'architectures') runArchCompare();
            if (tab === 'decoding') runDecoding();
          }}
          className="rounded-lg bg-[#0F766E] px-4 py-2 text-sm font-semibold text-white cursor-pointer"
        >
          Run Checkpoint
        </button>
      </div>

      {err && <p className="rounded-lg bg-red-50 border border-red-200 p-3 text-sm text-red-800">{err}</p>}

      {tab === 'attention' && attnRes && (
        <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-bold text-base">{attnRes.attention_mode.replaceAll('_', ' ')}</h2>
              <p className="text-xs font-mono text-[#4A6B41]">{attnRes.formula} · sqrt(d_k) = {attnRes.scaling_factor}</p>
              <p className="vm-muted text-xs text-[#4A5568]">Mask: {attnRes.mask_applied}</p>
            </div>
            <div className="flex gap-2 items-center text-xs">
              <label className="font-semibold">Layer
                <select value={layerIdx} onChange={(e) => setLayerIdx(Number(e.target.value))} className="ml-1 rounded border border-[#D4CEC2] px-2 py-1">
                  {Array.from({ length: attnRes.n_layers }, (_, i) => <option key={i} value={i}>{i}</option>)}
                </select>
              </label>
              <label className="font-semibold">Head
                <select value={headIdx} onChange={(e) => setHeadIdx(Number(e.target.value))} className="ml-1 rounded border border-[#D4CEC2] px-2 py-1">
                  {Array.from({ length: attnRes.n_heads }, (_, i) => <option key={i} value={i}>{i}</option>)}
                </select>
              </label>
            </div>
          </div>

          {currentHead && (
            <div className="overflow-x-auto">
              <p className="text-xs font-semibold mb-2">Softmax Attention Weights (Rows = Query tokens, Columns = Key tokens)</p>
              <table className="border-collapse text-[11px] font-mono">
                <thead>
                  <tr>
                    <th className="p-1.5 text-left">Q \ K</th>
                    {attnRes.key_tokens.map((kt: string, ci: number) => (
                      <th key={ci} className="p-1.5 border border-[#E2DDD2] bg-[#F1ECE1]">{kt}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {currentHead.attention_weights.map((row: (number | null)[], ri: number) => (
                    <tr key={ri}>
                      <th className="p-1.5 border border-[#E2DDD2] bg-[#F1ECE1] text-left">{attnRes.query_tokens[ri]}</th>
                      {row.map((val, ci) => {
                        const v = val ?? 0;
                        const alpha = Math.max(0.05, Math.min(1, v));
                        return (
                          <td
                            key={ci}
                            title={`weight=${v.toFixed(4)}, scaled=${currentHead.scaled_scores[ri]?.[ci] ?? '-inf'}`}
                            className="p-1.5 border border-[#E2DDD2] text-center"
                            style={{
                              backgroundColor: `rgba(15, 118, 110, ${alpha.toFixed(2)})`,
                              color: alpha > 0.55 ? '#FFFFFF' : '#0F1E36',
                            }}
                          >
                            {v.toFixed(2)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {tab === 'next-token' && (
        <div className="space-y-4">
          <div className="flex flex-wrap gap-4 items-center text-xs bg-white border border-[#E2DDD2] rounded-xl p-3">
            <label className="inline-flex items-center gap-1.5 font-semibold">
              <input type="checkbox" checked={greedy} onChange={(e) => setGreedy(e.target.checked)} /> Greedy decoding
            </label>
            <label className="font-semibold">Temp: {temp} <input type="range" min={0.1} max={1.8} step={0.1} value={temp} onChange={(e) => setTemp(Number(e.target.value))} /></label>
            <label className="font-semibold">Top-k: {topK} <input type="range" min={1} max={50} value={topK} onChange={(e) => setTopK(Number(e.target.value))} /></label>
            <label className="font-semibold">Top-p: {topP} <input type="range" min={0.2} max={1} step={0.05} value={topP} onChange={(e) => setTopP(Number(e.target.value))} /></label>
          </div>
          {ntpRes ? (
            <div className="space-y-3">
              <div className="vm-surface rounded-xl bg-[#E9EFE6] p-3 text-sm">
                <strong>Generated Continuation:</strong> {ntpRes.generated_continuation}
              </div>
              {ntpRes.steps.map((st: any) => (
                <div key={st.step} className="vm-card rounded-xl border border-[#E2DDD2] bg-white p-4 space-y-2 text-xs">
                  <div className="flex flex-wrap justify-between gap-2">
                    <span><strong>Step {st.step}</strong> · Selected: <span className="font-mono bg-[#0F1E36] text-white px-2 py-0.5 rounded">{st.chosen_token}</span> ({(st.chosen_probability * 100).toFixed(2)}%)</span>
                    <span className="text-[#4A5568]">Entropy: {st.entropy_nats} nats · {st.strategy}</span>
                  </div>
                  <div className="grid gap-1.5 sm:grid-cols-2 md:grid-cols-4">
                    {st.top_candidates.map((c: any) => (
                      <div key={c.token_id} className="rounded bg-[#FAF8F2] border border-[#E2DDD2] px-2 py-1 flex justify-between font-mono">
                        <span>{c.token}</span>
                        <span className="text-[#0F766E]">{(c.probability * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-sm text-[#4A5568]">Click "Run Checkpoint" to inspect step-by-step logits and softmax distributions.</p>
          )}
        </div>
      )}

      {tab === 'architectures' && (
        <div className="space-y-4">
          {!archComp && <p className="text-sm text-[#4A5568]">Click "Run Checkpoint" to run all three trained PyTorch architectures live on your input.</p>}
          {archComp && (
            <div className="grid gap-4 md:grid-cols-3">
              {archComp.architectures.map((a: any) => (
                <div key={a.family} className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-4 space-y-2 text-xs">
                  <h3 className="font-bold text-sm">{a.family}</h3>
                  <p className="text-[#4A6B41] font-semibold">{a.voicemate_model}</p>
                  <p><strong>Mask:</strong> {a.attention_mask}</p>
                  <p><strong>Objective:</strong> {a.training_objective}</p>
                  <p><strong>Best for:</strong> {a.best_use_cases.join(', ')}</p>
                  {a.live_output && (
                    <div className="vm-surface rounded-lg bg-[#F1ECE1] p-2.5 mt-2">
                      <p className="font-bold">Live Output ({a.live_output.parameters.toLocaleString()} params)</p>
                      <p className="mt-1 font-mono break-words">{a.live_output.predicted_class || a.live_output.generated_text || a.live_output.simplified_text}</p>
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
          {archTrace && (
            <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-2 text-xs">
              <h3 className="font-bold text-sm">Live Layer-by-Layer Tensor Trace ({archTrace.total_parameters.toLocaleString()} total params)</h3>
              <div className="grid gap-2">
                {archTrace.stages.map((s: any, i: number) => (
                  <div key={i} className="rounded-lg bg-[#FAF8F2] border border-[#E2DDD2] px-3 py-2 flex flex-wrap justify-between gap-2">
                    <div>
                      <strong>{s.stage}</strong>
                      <span className="ml-2 text-[#4A5568]">{s.description}</span>
                    </div>
                    <span className="font-mono text-[#0F766E]">shape {JSON.stringify(s.shape)} · μ={s.mean} · σ={s.std}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {tab === 'decoding' && (
        <div className="space-y-3">
          {!decRes && <p className="text-sm text-[#4A5568]">Click "Run Checkpoint" to compare Greedy vs Temperature/Top-k/Top-p sampling (seed=42).</p>}
          {decRes?.comparisons?.map((c: any) => (
            <div key={c.label} className="vm-card rounded-xl border border-[#E2DDD2] bg-white p-4 space-y-1 text-sm">
              <div className="flex justify-between text-xs font-bold">
                <span className="text-[#0F766E]">{c.label}</span>
                <span className="text-[#4A5568]">{c.generated_count} new tokens · unique ratio {c.unique_token_ratio}</span>
              </div>
              <p className="font-mono text-xs">{c.full_text}</p>
            </div>
          ))}
        </div>
      )}

      {tab === 'lifecycle' && lifecycle && (
        <div className="space-y-4">
          <div className="grid gap-3 md:grid-cols-2">
            {lifecycle.stages.map((s: any) => (
              <div key={s.stage} className="vm-card rounded-xl border border-[#E2DDD2] bg-white p-4 space-y-1 text-xs">
                <h3 className="font-bold text-sm">{s.stage}</h3>
                <p>{s.description}</p>
                <p className="text-[#4A6B41]"><strong>VoiceMate:</strong> {s.voicemate_note}</p>
              </div>
            ))}
          </div>
          <div className="grid gap-4 md:grid-cols-2">
            {Object.entries(lifecycle.real_training_curves || {}).map(([key, val]: [string, any]) => (
              <div key={key} className="vm-card rounded-xl border border-[#E2DDD2] bg-white p-4 space-y-2 text-xs">
                <h3 className="font-bold text-sm">{val.architecture} <span className="font-normal text-[#4A5568]">({val.source_file})</span></h3>
                <div className="space-y-1 font-mono">
                  {(val.history || []).map((pt: any, i: number) => (
                    <div key={i} className="flex justify-between bg-[#FAF8F2] px-2 py-1 rounded">
                      <span>Epoch {pt.epoch ?? i + 1}</span>
                      <span>train={pt.train_loss?.toFixed?.(4) ?? '—'} · val={pt.val_loss?.toFixed?.(4) ?? '—'}</span>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </AppLayout>
  );
};
