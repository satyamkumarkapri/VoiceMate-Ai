import React, { useState } from 'react';
import { Image, RotateCcw, Send, Upload, Volume2 } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { StatusBadge } from '../components/ui';
import { useAccessibility } from '../context/AccessibilityContext';
import { apiFetch, ApiError } from '../services/apiClient';
import { Module1ImageResponse, Module1TextResponse } from '../types/api';

export const DiagramDescriptionPage: React.FC = () => {
  const { prefs, speak, replaySpeech, announce } = useAccessibility();
  const [result, setResult] = useState<Module1ImageResponse | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>('');
  const [selectedLabel, setSelectedLabel] = useState<string>('');
  const [followUp, setFollowUp] = useState('');
  const [followUpAnswer, setFollowUpAnswer] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setPreviewUrl(URL.createObjectURL(file));
    setError('');
    setFollowUpAnswer('');
    setLoading(true);
    announce('Analyzing diagram and extracting labels.');

    try {
      const formData = new FormData();
      formData.append('file', file);
      const res = await apiFetch<Module1ImageResponse>('/module1/image', { method: 'POST', body: formData });
      setResult(res);
      setSelectedLabel(res.labels[0] || '');
      const narration = `${res.diagram_type || 'Diagram'}: ${res.title || ''}. ${res.description}`;
      if (prefs.auto_speak_answers) speak(narration, true);
      announce('Diagram description complete.');
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Diagram analysis failed.');
    } finally {
      setLoading(false);
    }
  };

  const explainSelectedElement = async (lbl: string) => {
    setSelectedLabel(lbl);
    if (!lbl) return;
    try {
      const res = await apiFetch<Module1TextResponse>('/module1/text', {
        method: 'POST',
        body: JSON.stringify({
          question: `Explain the educational meaning of the diagram element "${lbl}" in context of "${result?.title || 'this diagram'}".`,
        }),
      });
      setFollowUpAnswer(res.answer);
      speak(`${lbl}: ${res.answer}`, true);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Element explanation failed.');
    }
  };

  const askFollowUp = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!followUp.trim() || !result) return;
    try {
      const res = await apiFetch<Module1TextResponse>('/module1/text', {
        method: 'POST',
        body: JSON.stringify({
          question: `Diagram description: ${result.description}. Labels: ${result.labels.join(', ')}. Student question: ${followUp}`,
        }),
      });
      setFollowUpAnswer(res.answer);
      speak(res.answer, true);
      setFollowUp('');
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Follow-up failed.');
    }
  };

  return (
    <AppLayout title="Diagram & Handwritten Notes Explorer">
      <div className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-bold flex items-center gap-2">
              <Image className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
              Upload Diagram, Chart, Graph, or Handwritten Notes
            </h2>
            <p className="vm-muted text-sm text-slate-600">
              Identifies diagram type, title, OCR labels, connections, and logical reading order.
            </p>
          </div>
          <label className="inline-flex items-center gap-2 rounded-xl bg-[#0D9488] px-5 py-3 font-bold text-white hover:bg-[#0F766E] cursor-pointer">
            <Upload className="h-5 w-5" aria-hidden="true" />
            <span>{loading ? 'Analyzing...' : 'Upload Image'}</span>
            <input type="file" accept="image/*" onChange={handleUpload} className="sr-only" aria-label="Upload diagram image" />
          </label>
        </div>

        {error && <div role="alert" className="rounded-xl border border-rose-300 bg-rose-50 p-3 text-sm text-rose-800">{error}</div>}

        {previewUrl && (
          <div className="rounded-xl border border-slate-200 p-3 bg-[#FAF8F2]">
            <img src={previewUrl} alt="Uploaded educational diagram preview" className="max-h-72 rounded-lg mx-auto object-contain" />
          </div>
        )}

        {result && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <StatusBadge label={result.diagram_type || 'Educational Diagram'} tone="olive" />
                <h3 className="text-lg font-bold">{result.title || 'Diagram Analysis'}</h3>
              </div>
              <div className="flex flex-wrap gap-2">
                <button type="button" onClick={() => speak(result.description, true)} className="inline-flex items-center gap-1.5 rounded-xl bg-[#0F1E36] px-3.5 py-2 text-xs font-bold text-white cursor-pointer">
                  <Volume2 className="h-4 w-4" /> Read Full Description
                </button>
                <button type="button" onClick={() => speak(`Labels: ${result.labels.join(', ')}`, true)} className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 px-3.5 py-2 text-xs font-bold cursor-pointer">
                  Read Labels
                </button>
                <button type="button" onClick={replaySpeech} className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 px-3.5 py-2 text-xs font-bold cursor-pointer">
                  <RotateCcw className="h-3.5 w-3.5" /> Repeat
                </button>
              </div>
            </div>

            <p className="rounded-xl bg-[#FAF8F2] p-4 border border-slate-200 leading-relaxed">{result.description}</p>

            <div className="grid gap-4 md:grid-cols-2">
              <div className="rounded-xl border border-slate-200 p-4 space-y-2">
                <h4 className="font-bold">Recognized Labels ({result.labels.length}) — Click to Explain</h4>
                <div className="flex flex-wrap gap-2">
                  {result.labels.map((l, i) => (
                    <button
                      key={i}
                      type="button"
                      onClick={() => explainSelectedElement(l)}
                      className={`rounded-lg px-2.5 py-1 text-xs font-semibold border cursor-pointer ${
                        selectedLabel === l ? 'bg-[#0D9488] text-white border-[#0D9488]' : 'border-slate-300 hover:bg-slate-100'
                      }`}
                    >
                      {l}
                    </button>
                  ))}
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 p-4 space-y-2">
                <h4 className="font-bold">Logical Reading Order & Connections</h4>
                <ol className="list-decimal pl-5 space-y-1 text-sm">
                  {result.reading_order.map((step, i) => (
                    <li key={i}>{step}</li>
                  ))}
                </ol>
                {result.relationships && result.relationships.length > 0 && (
                  <p className="text-xs text-slate-600 pt-2">
                    <strong>Connections:</strong> {result.relationships.join(' • ')}
                  </p>
                )}
              </div>
            </div>

            <form onSubmit={askFollowUp} className="flex gap-2">
              <input
                type="text"
                value={followUp}
                onChange={(e) => setFollowUp(e.target.value)}
                placeholder="Ask a follow-up question about this diagram..."
                aria-label="Ask a follow-up question about this diagram"
                className="flex-1 rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm"
              />
              <button type="submit" className="inline-flex items-center gap-1.5 rounded-xl bg-[#0D9488] px-4 py-2.5 text-sm font-bold text-white cursor-pointer">
                <Send className="h-4 w-4" /> Ask
              </button>
            </form>

            {followUpAnswer && (
              <div className="rounded-xl bg-teal-50/70 border border-teal-200 p-4 text-sm">
                <strong>Answer:</strong> {followUpAnswer}
              </div>
            )}
          </div>
        )}
      </div>
    </AppLayout>
  );
};
