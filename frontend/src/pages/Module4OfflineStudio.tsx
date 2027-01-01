import React, { useEffect, useState } from 'react';
import { Cpu, Star, Volume2 } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { useAccessibility } from '../context/AccessibilityContext';
import { apiFetch, ApiError } from '../services/apiClient';
import { Module4ExplainResponse } from '../types/api';
import { isFiniteNumber, safeFixed } from '../utils/format';

interface ComparisonItem {
  id: number;
  original_text: string;
  base_output: string;
  finetuned_output: string;
  avg_base_clarity?: number | null;
  avg_finetuned_clarity?: number | null;
  rating_count?: number;
}

interface Module4Status {
  model_id: string;
  model_available: boolean;
  model_status: string;
  model_size_mb: number;
  adapter_available: boolean;
  adapter_compatible: boolean;
  adapter_status: string;
  runtime_available: boolean;
  cloud_host: boolean;
  cloud_fallback_available?: boolean;
  cloud_fallback_providers?: string[];
  message: string;
}

export const Module4OfflineStudio: React.FC = () => {
  const { speak, announce } = useAccessibility();
  const [text, setText] = useState(
    'Electrochemical gradients across cellular membranes drive ATP synthase rotation during chemiosmosis.'
  );
  const [useFinetuned, setUseFinetuned] = useState(true);
  const [statusInfo, setStatusInfo] = useState<Module4Status | null>(null);
  const [result, setResult] = useState<Module4ExplainResponse | null>(null);
  const [comparisons, setComparisons] = useState<ComparisonItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const loadStatus = async () => {
    try {
      const st = await apiFetch<Module4Status>('/module4/status');
      setStatusInfo(st);
      if (!st.adapter_available || !st.adapter_compatible) {
        setUseFinetuned(false);
      }
    } catch {
      // non-blocking status probe
    }
  };

  const loadComparisons = async () => {
    try {
      const res = await apiFetch<{ examples: ComparisonItem[] }>('/module4/comparisons');
      setComparisons(res.examples || []);
    } catch {
      // ignore if not generated yet
    }
  };

  useEffect(() => {
    loadStatus();
    loadComparisons();
  }, []);

  const localReady = Boolean(statusInfo?.model_available && statusInfo?.runtime_available);
  const cloudFallbackReady = Boolean(!localReady && statusInfo?.cloud_fallback_available);

  const handleExplain = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError('');
    try {
      const res = await apiFetch<Module4ExplainResponse>('/module4/explain', {
        method: 'POST',
        body: JSON.stringify({
          text,
          use_finetuned: localReady ? useFinetuned : false,
          allow_cloud_fallback: !localReady,
        }),
      });
      setResult(res);
      speak(res.simplified_explanation, true);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Simplification request failed.');
    } finally {
      setLoading(false);
    }
  };

  const submitRating = async (exampleId: number, baseRating: number, finetunedRating: number) => {
    try {
      await apiFetch('/module4/ratings', {
        method: 'POST',
        body: JSON.stringify({
          example_id: exampleId,
          base_clarity_rating: baseRating,
          finetuned_clarity_rating: finetunedRating,
        }),
      });
      announce(`Submitted rating for example ${exampleId}`);
      await loadComparisons();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to submit rating.');
    }
  };

  return (
    <AppLayout title="Module 4: Offline AI Studio">
      <div className="space-y-6">
        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-lg font-bold flex items-center gap-2">
              <Cpu className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
              Offline Spoken Simplifier (Local Qwen2.5-0.5B + LoRA)
            </h2>
            <label className="inline-flex items-center gap-2 text-sm font-semibold">
              <input
                type="checkbox"
                checked={useFinetuned}
                disabled={Boolean(statusInfo && (!statusInfo.adapter_available || !statusInfo.adapter_compatible))}
                onChange={(e) => setUseFinetuned(e.target.checked)}
                className="h-4 w-4 accent-[#0D9488]"
              />
              Use Fine-Tuned LoRA Adapter
            </label>
          </div>

          {statusInfo && (
            <div
              role="status"
              className={`rounded-xl border p-3 text-xs font-medium ${
                statusInfo.model_available && statusInfo.runtime_available
                  ? 'border-emerald-200 bg-emerald-50 text-emerald-900'
                  : 'border-amber-200 bg-amber-50 text-amber-900'
              }`}
            >
              <strong>Environment Status:</strong> {statusInfo.message} |{' '}
              <span>
                LoRA Adapter:{' '}
                {statusInfo.adapter_available && statusInfo.adapter_compatible
                  ? 'Validated & Compatible'
                  : statusInfo.adapter_status}
              </span>
            </div>
          )}

          {error && (
            <div role="alert" className="rounded-xl border border-rose-300 bg-rose-50 p-3 text-sm text-rose-800">
              {error}
            </div>
          )}

          <form onSubmit={handleExplain} className="space-y-3">
            <textarea
              rows={3}
              value={text}
              onChange={(e) => setText(e.target.value)}
              aria-label="Complex text for spoken simplification"
              className="w-full rounded-xl border border-slate-300 p-3"
            />
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="submit"
                disabled={loading || (statusInfo !== null && !localReady && !cloudFallbackReady)}
                className="rounded-xl bg-[#0F1E36] px-5 py-2.5 font-bold text-white disabled:opacity-50 cursor-pointer"
              >
                {loading
                  ? localReady
                    ? 'Running Local Model...'
                    : 'Simplifying via Cloud...'
                  : localReady
                    ? 'Simplify Offline'
                    : 'Simplify via Cloud Fallback'}
              </button>
              {!localReady && cloudFallbackReady && (
                <span className="text-xs text-slate-600">
                  Uses live cloud providers ({(statusInfo?.cloud_fallback_providers || []).join(' → ')}) with{' '}
                  <code>offline_mode=false</code>.
                </span>
              )}
            </div>
          </form>

          {result && (
            <div className="rounded-2xl bg-[#FAF8F2] border border-slate-200 p-4 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-bold uppercase text-[#0D9488]">
                  Provider: {result.provider_used ?? (result.offline_mode ? 'local' : 'cloud')} | Model: {result.model_used} |{' '}
                  {result.offline_mode ? 'Offline (Local)' : 'Cloud Fallback'} | LoRA: {String(result.adapter_loaded)}
                  {typeof result.latency_ms === 'number' ? ` | ${Math.round(result.latency_ms)} ms` : ''}
                </span>
                <button
                  type="button"
                  onClick={() => speak(result.simplified_explanation)}
                  className="inline-flex items-center gap-1 text-sm font-semibold text-[#0D9488] cursor-pointer"
                >
                  <Volume2 className="h-4 w-4" /> Speak
                </button>
              </div>
              <p>{result.simplified_explanation}</p>
            </div>
          )}
        </section>

        {/* Held-out Comparison & Real Listener Rating Collection */}
        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <h2 className="text-lg font-bold flex items-center gap-2">
            <Star className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
            Held-Out Comparison & Listener Clarity Ratings ({comparisons.length} examples)
          </h2>
          {comparisons.length === 0 ? (
            <p className="vm-muted text-sm text-slate-600">
              No held-out comparison results found yet. Run the Module 4 evaluation script to populate real outputs.
            </p>
          ) : (
            <div className="space-y-4">
              {comparisons.map((ex) => (
                <div key={ex.id} className="rounded-xl border border-slate-200 p-4 space-y-2 text-sm">
                  <p><strong>Original #{ex.id}:</strong> {ex.original_text}</p>
                  <p><strong>Base Model:</strong> {ex.base_output}</p>
                  <p><strong>Fine-Tuned Model:</strong> {ex.finetuned_output}</p>
                  <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-slate-100">
                    <span>
                      Base Clarity: {isFiniteNumber(ex.avg_base_clarity) ? `${safeFixed(ex.avg_base_clarity, 2)}/5` : 'Not yet rated'} |{' '}
                      Fine-Tuned Clarity: {isFiniteNumber(ex.avg_finetuned_clarity) ? `${safeFixed(ex.avg_finetuned_clarity, 2)}/5` : 'Not yet rated'} ({ex.rating_count ?? 0} ratings)
                    </span>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => submitRating(ex.id, 3, 5)}
                        className="rounded-lg border border-slate-300 px-2.5 py-1 text-xs font-semibold hover:bg-slate-100 cursor-pointer"
                      >
                        Rate Fine-Tuned Clearer (3 vs 5)
                      </button>
                      <button
                        type="button"
                        onClick={() => submitRating(ex.id, 4, 4)}
                        className="rounded-lg border border-slate-300 px-2.5 py-1 text-xs font-semibold hover:bg-slate-100 cursor-pointer"
                      >
                        Rate Equal (4 vs 4)
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </AppLayout>
  );
};
