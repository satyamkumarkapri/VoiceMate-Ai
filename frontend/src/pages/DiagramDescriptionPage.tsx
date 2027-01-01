import React, { useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  Check,
  Copy,
  Download,
  Image as ImageIcon,
  RefreshCw,
  RotateCcw,
  Send,
  Trash2,
  Upload,
  Volume2,
} from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { SpeechControls } from '../components/SpeechControls';
import { StatusBadge } from '../components/ui';
import { useAccessibility } from '../context/AccessibilityContext';
import { apiFetch, ApiError } from '../services/apiClient';
import { Module1ImageResponse } from '../types/api';

interface FollowUpMessage {
  role: 'user' | 'assistant';
  content: string;
}

const QUICK_FOLLOWUPS = [
  'Explain this more simply',
  'Explain each component',
  'What do the arrows or connections mean?',
  'Generate revision notes',
];

export const DiagramDescriptionPage: React.FC = () => {
  const { prefs, speak, replaySpeech, announce } = useAccessibility();
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>('');
  const [dragActive, setDragActive] = useState(false);
  const [result, setResult] = useState<Module1ImageResponse | null>(null);
  const [selectedLabel, setSelectedLabel] = useState<string>('');
  const [followUp, setFollowUp] = useState('');
  const [followUpMessages, setFollowUpMessages] = useState<FollowUpMessage[]>([]);
  const [followUpLoading, setFollowUpLoading] = useState(false);
  const [loading, setLoading] = useState(false);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState('');
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const analyzeFile = async (file: File) => {
    const allowed = ['image/png', 'image/jpeg', 'image/jpg', 'image/webp', 'image/bmp'];
    if (file.type && !allowed.includes(file.type.toLowerCase())) {
      setError('Unsupported image format. Please upload a PNG, JPG, or WEBP image.');
      return;
    }
    if (file.size > 25 * 1024 * 1024) {
      setError('Image exceeds the 25 MB maximum upload limit.');
      return;
    }

    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setError('');
    setResult(null);
    setFollowUpMessages([]);
    setLoading(true);
    announce('Uploading and analyzing image with multimodal vision.');

    try {
      const formData = new FormData();
      formData.append('file', file);
      const res = await apiFetch<Module1ImageResponse>('/module1/image', {
        method: 'POST',
        body: formData,
      });
      setResult(res);
      setSelectedLabel(res.labels[0] || '');
      const narration = `${res.diagram_type || 'Diagram'}: ${res.title || ''}. ${res.easy_summary || res.description}`;
      if (prefs.auto_speak_answers) speak(narration, true);
      announce('Diagram analysis complete.');
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Diagram analysis failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) analyzeFile(file);
    e.target.value = '';
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) analyzeFile(file);
  };

  const clearImage = () => {
    setSelectedFile(null);
    setPreviewUrl('');
    setResult(null);
    setFollowUpMessages([]);
    setError('');
    setSelectedLabel('');
  };

  const sendFollowUp = async (questionText: string) => {
    const q = questionText.trim();
    if (!q || !result || followUpLoading) return;
    setError('');
    setFollowUpLoading(true);
    const updatedHistory = [...followUpMessages, { role: 'user' as const, content: q }];
    setFollowUpMessages(updatedHistory);
    setFollowUp('');

    try {
      const res = await apiFetch<{ answer: string; model_used: string }>('/module1/image/followup', {
        method: 'POST',
        body: JSON.stringify({
          question: q,
          diagram_context: result,
          history: followUpMessages.slice(-8),
        }),
      });
      setFollowUpMessages((prev) => [...prev, { role: 'assistant', content: res.answer }]);
      if (prefs.auto_speak_answers) speak(res.answer, true);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Follow-up question failed.');
    } finally {
      setFollowUpLoading(false);
    }
  };

  const explainSelectedElement = (lbl: string) => {
    setSelectedLabel(lbl);
    if (lbl) {
      sendFollowUp(`Explain the component or label "${lbl}" in this diagram in simple spoken language.`);
    }
  };

  const buildMarkdownNotes = (): string => {
    if (!result) return '';
    return [
      `# ${result.title || 'Diagram Analysis'}`,
      `**Type:** ${result.diagram_type || 'Educational Diagram'}`,
      '',
      `## Overall Explanation`,
      result.overall_explanation || result.description,
      '',
      result.easy_summary ? `## Easy Summary\n${result.easy_summary}\n` : '',
      result.labels.length ? `## Important Components\n${result.labels.map((l) => `- ${l}`).join('\n')}\n` : '',
      result.relationships?.length
        ? `## Relationships & Connections\n${result.relationships.map((r) => `- ${r}`).join('\n')}\n`
        : '',
      result.reading_order.length
        ? `## Step-by-Step Reading Order\n${result.reading_order.map((s, i) => `${i + 1}. ${s}`).join('\n')}\n`
        : '',
      result.important_observations?.length
        ? `## Important Observations\n${result.important_observations.map((o) => `- ${o}`).join('\n')}\n`
        : '',
      result.ocr_text ? `## Extracted Text (OCR)\n${result.ocr_text}\n` : '',
    ]
      .filter(Boolean)
      .join('\n');
  };

  const copyExplanation = async () => {
    const md = buildMarkdownNotes();
    if (!md) return;
    await navigator.clipboard.writeText(md);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const downloadNotes = () => {
    const md = buildMarkdownNotes();
    if (!md) return;
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${(result?.title || 'diagram-notes').toLowerCase().replace(/[^a-z0-9]+/g, '-')}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <AppLayout title="Diagram & Handwritten Notes Explorer">
      <div className="space-y-6">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
          className={`vm-card rounded-2xl border-2 p-6 shadow-sm space-y-5 transition ${
            dragActive ? 'border-[#0D9488] bg-teal-50/40' : 'border-slate-200 bg-white'
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-lg font-bold flex items-center gap-2">
                <ImageIcon className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
                Upload Diagram, Chart, Graph, or Handwritten Notes
              </h2>
              <p className="vm-muted text-sm text-slate-600">
                Drag and drop or select a PNG, JPG, or WEBP image for multimodal vision analysis, OCR, and spoken guidance.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={loading}
                className="inline-flex items-center gap-2 rounded-xl bg-[#0D9488] px-5 py-2.5 font-bold text-white hover:bg-[#0F766E] disabled:opacity-50 cursor-pointer"
              >
                <Upload className="h-4 w-4" aria-hidden="true" />
                <span>{loading ? 'Analyzing...' : selectedFile ? 'Replace Image' : 'Upload Image'}</span>
              </button>
              {selectedFile && (
                <>
                  <button
                    type="button"
                    onClick={() => analyzeFile(selectedFile)}
                    disabled={loading}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm font-semibold hover:bg-slate-50 disabled:opacity-50 cursor-pointer"
                  >
                    <RefreshCw className="h-4 w-4" /> Retry
                  </button>
                  <button
                    type="button"
                    onClick={clearImage}
                    disabled={loading}
                    aria-label="Remove uploaded image"
                    className="inline-flex items-center gap-1.5 rounded-xl border border-rose-200 px-3.5 py-2.5 text-sm font-semibold text-rose-700 hover:bg-rose-50 disabled:opacity-50 cursor-pointer"
                  >
                    <Trash2 className="h-4 w-4" /> Remove
                  </button>
                </>
              )}
              <input
                ref={fileInputRef}
                type="file"
                accept="image/png,image/jpeg,image/webp,image/bmp"
                onChange={handleFileChange}
                className="sr-only"
                aria-label="Upload diagram image"
              />
            </div>
          </div>

          {loading && (
            <div role="status" className="rounded-xl border border-teal-200 bg-teal-50 p-3 text-sm font-medium text-teal-900">
              Preprocessing image and running multimodal vision + OCR analysis...
            </div>
          )}

          {error && (
            <div role="alert" className="rounded-xl border border-rose-300 bg-rose-50 p-3 text-sm text-rose-800 flex flex-wrap items-center justify-between gap-2">
              <span>{error}</span>
              {selectedFile && (
                <button
                  type="button"
                  onClick={() => analyzeFile(selectedFile)}
                  className="rounded-lg bg-rose-700 px-3 py-1 text-xs font-bold text-white cursor-pointer"
                >
                  Retry Analysis
                </button>
              )}
            </div>
          )}

          {previewUrl && (
            <div className="rounded-xl border border-slate-200 p-3 bg-[#FAF8F2]">
              <img src={previewUrl} alt="Uploaded educational diagram preview" className="max-h-80 rounded-lg mx-auto object-contain" />
            </div>
          )}
        </div>

        {result && (
          <div className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <StatusBadge label={result.diagram_type || 'Educational Diagram'} tone="olive" />
                  {result.provider_used && (
                    <span className="text-xs font-semibold text-slate-500">
                      {result.provider_used} ({result.model_used})
                      {result.image_dimensions ? ` • ${result.image_dimensions}` : ''}
                    </span>
                  )}
                </div>
                <h3 className="text-xl font-bold">{result.title || 'Diagram Analysis'}</h3>
              </div>

              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => speak(result.overall_explanation || result.description, true)}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-[#0F1E36] px-3.5 py-2 text-xs font-bold text-white cursor-pointer"
                >
                  <Volume2 className="h-4 w-4" /> Read Full
                </button>
                {result.easy_summary && (
                  <button
                    type="button"
                    onClick={() => speak(result.easy_summary || '', true)}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 px-3 py-2 text-xs font-bold cursor-pointer"
                  >
                    Read Summary
                  </button>
                )}
                <button
                  type="button"
                  onClick={replaySpeech}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 px-3 py-2 text-xs font-bold cursor-pointer"
                >
                  <RotateCcw className="h-3.5 w-3.5" /> Repeat
                </button>
                <button
                  type="button"
                  onClick={copyExplanation}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 px-3 py-2 text-xs font-bold cursor-pointer"
                >
                  {copied ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
                  {copied ? 'Copied' : 'Copy'}
                </button>
                <button
                  type="button"
                  onClick={downloadNotes}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 px-3 py-2 text-xs font-bold cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" /> Notes (.md)
                </button>
              </div>
            </div>

            <SpeechControls />

            <div className="rounded-xl bg-[#FAF8F2] p-4 border border-slate-200 space-y-2">
              <h4 className="text-xs font-bold uppercase tracking-wide text-[#0D9488]">Overall Explanation</h4>
              <p className="leading-relaxed">{result.overall_explanation || result.description}</p>
              {result.easy_summary && (
                <p className="text-sm text-slate-700 pt-2 border-t border-slate-200">
                  <strong>Easy Summary:</strong> {result.easy_summary}
                </p>
              )}
            </div>

            <div className="grid gap-4 md:grid-cols-2">
              <div className="rounded-xl border border-slate-200 p-4 space-y-2">
                <h4 className="font-bold">Important Components ({result.labels.length}) — Click to Explain</h4>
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
                <h4 className="font-bold">Step-by-Step Reading Order & Connections</h4>
                <ol className="list-decimal pl-5 space-y-1 text-sm">
                  {result.reading_order.map((step, i) => (
                    <li key={i}>{step}</li>
                  ))}
                </ol>
                {result.relationships && result.relationships.length > 0 && (
                  <div className="pt-2 border-t border-slate-100 space-y-1">
                    <p className="text-xs font-bold text-slate-600">Relationships & Connections</p>
                    <ul className="list-disc pl-5 text-xs text-slate-700 space-y-0.5">
                      {result.relationships.map((rel, i) => (
                        <li key={i}>{rel}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </div>

            {result.important_observations && result.important_observations.length > 0 && (
              <div className="rounded-xl border border-slate-200 p-4 space-y-2">
                <h4 className="font-bold">Important Observations & Visible Values</h4>
                <ul className="list-disc pl-5 text-sm space-y-1">
                  {result.important_observations.map((obs, i) => (
                    <li key={i}>{obs}</li>
                  ))}
                </ul>
              </div>
            )}

            {(result.ocr_text || result.ocr_uncertain_notes) && (
              <div className="rounded-xl border border-slate-200 p-4 space-y-2">
                <h4 className="font-bold">Extracted Text (OCR)</h4>
                {result.ocr_text && <p className="text-sm whitespace-pre-wrap text-slate-800">{result.ocr_text}</p>}
                {result.ocr_uncertain_notes && (
                  <p className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-lg p-2">
                    <strong>Uncertain / Partially Legible Text:</strong> {result.ocr_uncertain_notes}
                  </p>
                )}
              </div>
            )}

            <div className="border-t border-slate-200 pt-4 space-y-3">
              <h4 className="font-bold">Ask Follow-Up Questions About This Image</h4>
              <div className="flex flex-wrap gap-2">
                {QUICK_FOLLOWUPS.map((q) => (
                  <button
                    key={q}
                    type="button"
                    disabled={followUpLoading}
                    onClick={() => sendFollowUp(q)}
                    className="rounded-full border border-slate-300 px-3 py-1 text-xs font-medium hover:bg-slate-50 disabled:opacity-50 cursor-pointer"
                  >
                    {q}
                  </button>
                ))}
              </div>

              {followUpMessages.length > 0 && (
                <div className="space-y-2 max-h-96 overflow-y-auto">
                  {followUpMessages.map((msg, idx) => (
                    <div
                      key={idx}
                      className={`rounded-xl p-3 text-sm ${
                        msg.role === 'user' ? 'bg-[#0F1E36] text-white ml-8' : 'bg-[#FAF8F2] border border-slate-200 mr-4'
                      }`}
                    >
                      {msg.role === 'assistant' ? (
                        <div className="space-y-2">
                          <div className="prose prose-sm max-w-none">
                            <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.content}</ReactMarkdown>
                          </div>
                          <button
                            type="button"
                            onClick={() => speak(msg.content, true)}
                            className="inline-flex items-center gap-1 text-xs font-bold text-[#0D9488] cursor-pointer"
                          >
                            <Volume2 className="h-3.5 w-3.5" /> Speak Answer
                          </button>
                        </div>
                      ) : (
                        <p>{msg.content}</p>
                      )}
                    </div>
                  ))}
                </div>
              )}

              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  sendFollowUp(followUp);
                }}
                className="flex gap-2"
              >
                <input
                  value={followUp}
                  onChange={(e) => setFollowUp(e.target.value)}
                  placeholder="Ask about a component, arrow, equation, or request exam notes..."
                  aria-label="Follow-up question about uploaded image"
                  className="flex-1 rounded-xl border border-slate-300 px-3 py-2 text-sm"
                />
                <button
                  type="submit"
                  disabled={followUpLoading || !followUp.trim()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-[#0F1E36] px-4 py-2 text-sm font-bold text-white disabled:opacity-50 cursor-pointer"
                >
                  <Send className="h-4 w-4" /> {followUpLoading ? 'Thinking...' : 'Ask'}
                </button>
              </form>
            </div>
          </div>
        )}
      </div>
    </AppLayout>
  );
};
