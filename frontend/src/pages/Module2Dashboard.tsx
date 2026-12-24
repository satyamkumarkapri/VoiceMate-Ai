import React, { useState } from 'react';
import { Brain, Play } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { useAccessibility } from '../context/AccessibilityContext';
import { apiFetch, ApiError } from '../services/apiClient';

export const Module2Dashboard: React.FC = () => {
  const { speak } = useAccessibility();
  const [queryText, setQueryText] = useState('Compare mitosis and meiosis in eukaryotic cells.');
  const [promptText, setPromptText] = useState('Photosynthesis is');
  const [complexText, setComplexText] = useState(
    'Mitochondria synthesize adenosine triphosphate through oxidative phosphorylation along the inner membrane.'
  );
  const [temperature, setTemperature] = useState(0.8);
  const [topK, setTopK] = useState(20);
  const [topP, setTopP] = useState(0.9);

  const [clsResult, setClsResult] = useState<{ predicted_class: string; confidence: number; probabilities: Record<string, number> } | null>(null);
  const [genResult, setGenResult] = useState<{ generated_text: string } | null>(null);
  const [simpResult, setSimpResult] = useState<{ simplified_text: string } | null>(null);
  const [loading, setLoading] = useState('');
  const [error, setError] = useState('');

  const runClassify = async () => {
    setLoading('classify');
    setError('');
    try {
      const res = await apiFetch<{ predicted_class: string; confidence: number; probabilities: Record<string, number> }>(
        '/module2/classify',
        { method: 'POST', body: JSON.stringify({ text: queryText }) }
      );
      setClsResult(res);
      speak(`Query classified as ${res.predicted_class} with ${(res.confidence * 100).toFixed(1)} percent confidence.`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Classification failed.');
    } finally {
      setLoading('');
    }
  };

  const runGenerate = async () => {
    setLoading('generate');
    setError('');
    try {
      const res = await apiFetch<{ generated_text: string }>('/module2/generate', {
        method: 'POST',
        body: JSON.stringify({ prompt: promptText, max_new_tokens: 40, temperature, top_k: topK, top_p: topP }),
      });
      setGenResult(res);
      speak(res.generated_text);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Generation failed.');
    } finally {
      setLoading('');
    }
  };

  const runSimplify = async () => {
    setLoading('simplify');
    setError('');
    try {
      const res = await apiFetch<{ simplified_text: string }>('/module2/simplify', {
        method: 'POST',
        body: JSON.stringify({ text: complexText }),
      });
      setSimpResult(res);
      speak(res.simplified_text);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Simplification failed.');
    } finally {
      setLoading('');
    }
  };

  return (
    <AppLayout title="Module 2: Custom PyTorch Transformers">
      {error && (
        <div role="alert" className="rounded-xl border border-rose-300 bg-rose-50 p-3 text-sm text-rose-800">
          {error}
        </div>
      )}

      <div className="grid gap-6">
        {/* A. Encoder-Only */}
        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <h2 className="text-lg font-bold flex items-center gap-2">
            <Brain className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
            1. Encoder-Only Query Classifier
          </h2>
          <input
            type="text"
            value={queryText}
            onChange={(e) => setQueryText(e.target.value)}
            aria-label="Student query to classify"
            className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5"
          />
          <button
            type="button"
            onClick={runClassify}
            disabled={loading === 'classify'}
            className="inline-flex items-center gap-2 rounded-xl bg-[#0F1E36] px-4 py-2 text-sm font-bold text-white cursor-pointer"
          >
            <Play className="h-4 w-4" />
            {loading === 'classify' ? 'Classifying...' : 'Classify Query'}
          </button>
          {clsResult && (
            <div className="rounded-xl bg-[#FAF8F2] p-4 border border-slate-200 text-sm space-y-1">
              <p>
                <strong>Predicted Class:</strong> {clsResult.predicted_class} ({(clsResult.confidence * 100).toFixed(1)}%)
              </p>
            </div>
          )}
        </section>

        {/* B. Decoder-Only */}
        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <h2 className="text-lg font-bold">2. Decoder-Only Educational Generator (Autoregressive)</h2>
          <input
            type="text"
            value={promptText}
            onChange={(e) => setPromptText(e.target.value)}
            aria-label="Prompt for decoder-only transformer"
            className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5"
          />
          <div className="grid gap-3 sm:grid-cols-3 text-sm">
            <label>
              Temperature ({temperature})
              <input type="range" min="0.2" max="1.5" step="0.1" value={temperature} onChange={(e) => setTemperature(parseFloat(e.target.value))} className="w-full" />
            </label>
            <label>
              Top-k ({topK})
              <input type="range" min="1" max="50" step="1" value={topK} onChange={(e) => setTopK(parseInt(e.target.value))} className="w-full" />
            </label>
            <label>
              Top-p ({topP})
              <input type="range" min="0.1" max="1.0" step="0.05" value={topP} onChange={(e) => setTopP(parseFloat(e.target.value))} className="w-full" />
            </label>
          </div>
          <button
            type="button"
            onClick={runGenerate}
            disabled={loading === 'generate'}
            className="inline-flex items-center gap-2 rounded-xl bg-[#0D9488] px-4 py-2 text-sm font-bold text-white cursor-pointer"
          >
            <Play className="h-4 w-4" />
            {loading === 'generate' ? 'Generating...' : 'Generate Explanation'}
          </button>
          {genResult && (
            <p className="rounded-xl bg-[#FAF8F2] p-4 border border-slate-200 text-sm">{genResult.generated_text}</p>
          )}
        </section>

        {/* C. Encoder-Decoder */}
        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <h2 className="text-lg font-bold">3. Encoder-Decoder Spoken-Friendly Simplifier</h2>
          <textarea
            rows={2}
            value={complexText}
            onChange={(e) => setComplexText(e.target.value)}
            aria-label="Complex educational text to simplify"
            className="w-full rounded-xl border border-slate-300 p-3"
          />
          <button
            type="button"
            onClick={runSimplify}
            disabled={loading === 'simplify'}
            className="inline-flex items-center gap-2 rounded-xl bg-[#0F1E36] px-4 py-2 text-sm font-bold text-white cursor-pointer"
          >
            <Play className="h-4 w-4" />
            {loading === 'simplify' ? 'Simplifying...' : 'Simplify for Audio'}
          </button>
          {simpResult && (
            <p className="rounded-xl bg-[#FAF8F2] p-4 border border-slate-200 text-sm">{simpResult.simplified_text}</p>
          )}
        </section>
      </div>
    </AppLayout>
  );
};
