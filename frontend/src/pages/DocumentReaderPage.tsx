import React, { useState } from 'react';
import { ChevronLeft, ChevronRight, FileText, HelpCircle, RotateCcw, Sparkles, Upload, Volume2 } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { useAccessibility } from '../context/AccessibilityContext';
import { apiFetch, ApiError } from '../services/apiClient';
import { Module1ImageResponse, Module1TextResponse } from '../types/api';

export const DocumentReaderPage: React.FC = () => {
  const { speak, announce } = useAccessibility();
  const [paragraphs, setParagraphs] = useState<string[]>([
    'Upload a PDF, DOCX, TXT, or Image note to extract text and listen paragraph by paragraph.',
  ]);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [sentenceIdx, setSentenceIdx] = useState(0);
  const [pastedText, setPastedText] = useState('');
  const [docName, setDocName] = useState('Welcome Guide');
  const [aiHelperOut, setAiHelperOut] = useState('');
  const [docQuestion, setDocQuestion] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const currentPara = paragraphs[currentIndex] || '';
  const sentences = currentPara.split(/(?<=[.!?])\s+/).filter(Boolean);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setError('');
    setLoading(true);
    try {
      const formData = new FormData();
      formData.append('file', file);

      if (file.type.startsWith('image/')) {
        const res = await apiFetch<Module1ImageResponse>('/module1/image', { method: 'POST', body: formData });
        const extracted = res.labels.length > 0 ? res.labels : [res.description];
        setParagraphs(extracted);
        setCurrentIndex(0);
        setSentenceIdx(0);
        setDocName(`${file.name} (OCR)`);
        speak(`OCR extracted ${extracted.length} sections from ${file.name}. ${extracted[0]}`);
      } else {
        const res = await apiFetch<{ filename: string; paragraphs: string[] }>('/module3/extract-text', {
          method: 'POST',
          body: formData,
        });
        if (res.paragraphs.length > 0) {
          setParagraphs(res.paragraphs);
          setCurrentIndex(0);
          setSentenceIdx(0);
          setDocName(res.filename);
          announce(`Loaded ${res.filename} with ${res.paragraphs.length} sections.`);
          speak(`Loaded ${res.filename}. Section 1 of ${res.paragraphs.length}. ${res.paragraphs[0]}`);
        } else {
          setError('No readable text found in file.');
        }
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to extract document text.');
    } finally {
      setLoading(false);
    }
  };

  const goTo = (idx: number) => {
    const clamped = Math.max(0, Math.min(paragraphs.length - 1, idx));
    setCurrentIndex(clamped);
    setSentenceIdx(0);
    speak(`Section ${clamped + 1} of ${paragraphs.length}. ${paragraphs[clamped]}`, true);
  };

  const summarizeSection = async () => {
    setLoading(true);
    try {
      const res = await apiFetch<Module1TextResponse>('/module1/text', {
        method: 'POST',
        body: JSON.stringify({ question: `Summarize this educational paragraph simply: ${currentPara}` }),
      });
      setAiHelperOut(res.answer);
      speak(`Section summary: ${res.answer}`, true);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Summarization failed.');
    } finally {
      setLoading(false);
    }
  };

  const explainDifficultTerms = async () => {
    setLoading(true);
    try {
      const res = await apiFetch<{ simplified_explanation: string }>('/module4/explain', {
        method: 'POST',
        body: JSON.stringify({ text: currentPara, use_finetuned: true }),
      });
      setAiHelperOut(res.simplified_explanation);
      speak(`Simple explanation: ${res.simplified_explanation}`, true);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Term explanation failed.');
    } finally {
      setLoading(false);
    }
  };

  const askAboutSection = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!docQuestion.trim()) return;
    setLoading(true);
    try {
      const res = await apiFetch<Module1TextResponse>('/module1/text', {
        method: 'POST',
        body: JSON.stringify({ question: `Context: ${currentPara}\nQuestion: ${docQuestion}` }),
      });
      setAiHelperOut(res.answer);
      speak(res.answer, true);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Question failed.');
    } finally {
      setLoading(false);
    }
  };

  const progressPct = Math.round(((currentIndex + 1) / Math.max(1, paragraphs.length)) * 100);

  return (
    <AppLayout title="Accessible Document Reader">
      <div className="grid gap-6 lg:grid-cols-4">
        {/* Document Outline */}
        <aside className="vm-card rounded-2xl border border-slate-200 bg-white p-4 shadow-sm space-y-3 h-fit">
          <h2 className="text-sm font-bold uppercase tracking-wider text-slate-600">Document Outline</h2>
          <p className="text-xs font-semibold text-[#0D9488]">
            Progress: {progressPct}% ({currentIndex + 1}/{paragraphs.length})
          </p>
          <div className="w-full h-2 rounded-full bg-slate-200 overflow-hidden">
            <div className="h-full bg-[#0D9488]" style={{ width: `${progressPct}%` }} />
          </div>
          <ul className="space-y-1 max-h-72 overflow-y-auto text-xs">
            {paragraphs.map((p, idx) => (
              <li key={idx}>
                <button
                  type="button"
                  onClick={() => goTo(idx)}
                  className={`w-full text-left rounded-lg px-2.5 py-1.5 truncate cursor-pointer ${
                    idx === currentIndex ? 'bg-[#0F1E36] text-white font-bold' : 'hover:bg-slate-100'
                  }`}
                >
                  {idx + 1}. {p.slice(0, 42)}
                </button>
              </li>
            ))}
          </ul>
        </aside>

        {/* Main Reader */}
        <div className="lg:col-span-3 vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-lg font-bold flex items-center gap-2">
                <FileText className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
                {docName}
              </h2>
              <p className="vm-muted text-sm text-slate-600">
                Section {currentIndex + 1} of {paragraphs.length}
              </p>
            </div>
            <label className="inline-flex items-center gap-2 rounded-xl bg-[#0F1E36] px-4 py-2.5 text-sm font-bold text-white hover:bg-[#1B365D] cursor-pointer">
              <Upload className="h-4 w-4" aria-hidden="true" />
              <span>{loading ? 'Extracting...' : 'Upload PDF / DOCX / TXT / Image'}</span>
              <input
                type="file"
                accept=".pdf,.txt,.docx,.csv,.json,image/*"
                onChange={handleFileUpload}
                className="sr-only"
                aria-label="Upload document or image to read aloud"
              />
            </label>
          </div>

          {error && (
            <div role="alert" className="rounded-xl border border-rose-300 bg-rose-50 p-3 text-sm text-rose-800">
              {error}
            </div>
          )}

          {/* Sentence-highlighted active paragraph */}
          <div className="rounded-2xl border-2 border-[#0D9488] bg-[#FAF8F2] p-6 text-lg leading-relaxed" tabIndex={0} aria-live="polite">
            {sentences.map((s, idx) => (
              <span
                key={idx}
                onClick={() => {
                  setSentenceIdx(idx);
                  speak(s, true);
                }}
                className={`cursor-pointer rounded px-1 ${
                  idx === sentenceIdx ? 'bg-teal-200/80 font-semibold' : ''
                }`}
              >
                {s}{' '}
              </span>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button type="button" disabled={currentIndex === 0} onClick={() => goTo(currentIndex - 1)} className="inline-flex items-center gap-1 rounded-xl border border-slate-300 px-3.5 py-2 text-sm font-semibold disabled:opacity-40 cursor-pointer">
              <ChevronLeft className="h-4 w-4" /> Prev Paragraph
            </button>
            <button type="button" onClick={() => speak(currentPara, true)} className="inline-flex items-center gap-1.5 rounded-xl bg-[#0D9488] px-4 py-2 text-sm font-bold text-white cursor-pointer">
              <Volume2 className="h-4 w-4" /> Read Paragraph
            </button>
            <button type="button" onClick={() => speak(sentences[sentenceIdx] || currentPara, true)} className="inline-flex items-center gap-1 rounded-xl border border-slate-300 px-3.5 py-2 text-sm font-semibold cursor-pointer">
              <RotateCcw className="h-4 w-4" /> Repeat Sentence
            </button>
            <button type="button" disabled={currentIndex >= paragraphs.length - 1} onClick={() => goTo(currentIndex + 1)} className="inline-flex items-center gap-1 rounded-xl border border-slate-300 px-3.5 py-2 text-sm font-semibold disabled:opacity-40 cursor-pointer">
              Next Paragraph <ChevronRight className="h-4 w-4" />
            </button>
          </div>

          <div className="flex flex-wrap gap-2.5 pt-2 border-t border-slate-200">
            <button type="button" onClick={summarizeSection} disabled={loading} className="inline-flex items-center gap-1.5 rounded-xl bg-[#4D7C0F] px-4 py-2 text-sm font-bold text-white cursor-pointer">
              <Sparkles className="h-4 w-4" /> Summarize Section
            </button>
            <button type="button" onClick={explainDifficultTerms} disabled={loading} className="inline-flex items-center gap-1.5 rounded-xl bg-[#0F1E36] px-4 py-2 text-sm font-bold text-white cursor-pointer">
              <HelpCircle className="h-4 w-4" /> Explain Difficult Terms
            </button>
          </div>

          <form onSubmit={askAboutSection} className="flex gap-2">
            <input
              type="text"
              value={docQuestion}
              onChange={(e) => setDocQuestion(e.target.value)}
              placeholder="Ask a question about this section..."
              aria-label="Ask a question about this section"
              className="flex-1 rounded-xl border border-slate-300 px-3.5 py-2 text-sm"
            />
            <button type="submit" disabled={loading || !docQuestion.trim()} className="rounded-xl bg-[#0D9488] px-4 py-2 text-sm font-bold text-white cursor-pointer">
              Ask
            </button>
          </form>

          {aiHelperOut && (
            <div className="rounded-xl bg-teal-50/70 border border-teal-200 p-4 text-sm space-y-1">
              <p className="font-bold text-[#0D9488]">AI Explanation</p>
              <p>{aiHelperOut}</p>
            </div>
          )}

          <div className="border-t border-slate-200 pt-4 space-y-2">
            <label htmlFor="paste-notes" className="block text-sm font-semibold">Or paste study notes</label>
            <textarea id="paste-notes" rows={3} value={pastedText} onChange={(e) => setPastedText(e.target.value)} className="w-full rounded-xl border border-slate-300 p-3 text-sm" placeholder="Paste paragraphs here..." />
            <button
              type="button"
              onClick={() => {
                const parts = pastedText.split(/\n+/).map((p) => p.trim()).filter(Boolean);
                if (parts.length > 0) {
                  setParagraphs(parts);
                  setCurrentIndex(0);
                  setSentenceIdx(0);
                  setDocName('Pasted Study Notes');
                  speak(parts[0], true);
                }
              }}
              className="rounded-xl bg-[#0F1E36] px-4 py-2 text-sm font-bold text-white cursor-pointer"
            >
              Load Pasted Notes
            </button>
          </div>
        </div>
      </div>
    </AppLayout>
  );
};
