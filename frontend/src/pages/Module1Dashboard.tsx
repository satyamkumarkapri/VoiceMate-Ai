import React, { useState } from 'react';
import { FileAudio, Image, MessageSquare, Sparkles, Video, Volume2 } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { useAccessibility } from '../context/AccessibilityContext';
import { apiFetch, ApiError } from '../services/apiClient';
import {
  Module1AudioResponse,
  Module1ImageResponse,
  Module1TextResponse,
  Module1VideoResponse,
} from '../types/api';

export const Module1Dashboard: React.FC = () => {
  const { speak } = useAccessibility();
  const [tab, setTab] = useState<'text' | 'audio' | 'video' | 'image'>('text');
  const [question, setQuestion] = useState('');
  const [textRes, setTextRes] = useState<Module1TextResponse | null>(null);
  const [audioRes, setAudioRes] = useState<Module1AudioResponse | null>(null);
  const [videoRes, setVideoRes] = useState<Module1VideoResponse | null>(null);
  const [imageRes, setImageRes] = useState<Module1ImageResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleText = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim()) return;
    setLoading(true);
    setError('');
    try {
      const res = await apiFetch<Module1TextResponse>('/module1/text', {
        method: 'POST',
        body: JSON.stringify({ question }),
      });
      setTextRes(res);
      speak(`${res.structured_for_audio.introduction} ${res.structured_for_audio.main_points.join('. ')}`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Text request failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleFile = async (endpoint: 'audio' | 'video' | 'image', file: File) => {
    setLoading(true);
    setError('');
    const formData = new FormData();
    formData.append('file', file);
    try {
      if (endpoint === 'audio') {
        const res = await apiFetch<Module1AudioResponse>('/module1/audio', { method: 'POST', body: formData });
        setAudioRes(res);
        speak(`Transcript: ${res.transcript}. Answer: ${res.answer}`);
      } else if (endpoint === 'video') {
        const res = await apiFetch<Module1VideoResponse>('/module1/video', { method: 'POST', body: formData });
        setVideoRes(res);
        speak(`Summary: ${res.summary}`);
      } else {
        const res = await apiFetch<Module1ImageResponse>('/module1/image', { method: 'POST', body: formData });
        setImageRes(res);
        speak(`Description: ${res.description}`);
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : `${endpoint} processing failed.`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <AppLayout title="Module 1: Multimodal AI Service">
      <div className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-6">
        <div className="flex flex-wrap gap-2" role="tablist" aria-label="Multimodal input types">
          {[
            { id: 'text', label: 'Text Q&A', icon: MessageSquare },
            { id: 'audio', label: 'Audio Question', icon: FileAudio },
            { id: 'video', label: 'Lecture Video', icon: Video },
            { id: 'image', label: 'Diagram / Image', icon: Image },
          ].map((t) => {
            const Icon = t.icon;
            return (
              <button
                key={t.id}
                role="tab"
                aria-selected={tab === t.id}
                type="button"
                onClick={() => setTab(t.id as typeof tab)}
                className={`inline-flex items-center gap-2 rounded-xl px-4 py-2.5 text-sm font-bold cursor-pointer ${
                  tab === t.id ? 'bg-[#0F1E36] text-white' : 'border border-slate-300 hover:bg-slate-100'
                }`}
              >
                <Icon className="h-4 w-4" aria-hidden="true" />
                {t.label}
              </button>
            );
          })}
        </div>

        {error && (
          <div role="alert" className="rounded-xl border border-rose-300 bg-rose-50 p-3 text-sm text-rose-800">
            {error}
          </div>
        )}

        {tab === 'text' && (
          <div className="space-y-4">
            <form onSubmit={handleText} className="space-y-3">
              <label htmlFor="m1-text-q" className="block text-sm font-semibold">
                Educational Question
              </label>
              <textarea
                id="m1-text-q"
                rows={3}
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                className="w-full rounded-xl border border-slate-300 p-3 text-base"
                placeholder="Ask any educational question..."
              />
              <button
                type="submit"
                disabled={loading}
                className="inline-flex items-center gap-2 rounded-xl bg-[#0D9488] px-5 py-2.5 font-bold text-white cursor-pointer"
              >
                <Sparkles className="h-4 w-4" aria-hidden="true" />
                {loading ? 'Generating...' : 'Get Audio-Structured Answer'}
              </button>
            </form>

            {textRes && (
              <div className="rounded-2xl bg-[#FAF8F2] border border-slate-200 p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="font-bold">Structured Educational Answer</h3>
                  <button
                    type="button"
                    onClick={() => speak(textRes.answer)}
                    className="inline-flex items-center gap-1 text-sm font-semibold text-[#0D9488] cursor-pointer"
                  >
                    <Volume2 className="h-4 w-4" /> Speak
                  </button>
                </div>
                <p>{textRes.answer}</p>
                <div className="text-sm space-y-1">
                  <p><strong>Introduction:</strong> {textRes.structured_for_audio.introduction}</p>
                  <p><strong>Main Points:</strong></p>
                  <ul className="list-disc pl-5">
                    {textRes.structured_for_audio.main_points.map((p, i) => (
                      <li key={i}>{p}</li>
                    ))}
                  </ul>
                  <p><strong>Conclusion:</strong> {textRes.structured_for_audio.conclusion}</p>
                </div>
              </div>
            )}
          </div>
        )}

        {tab === 'audio' && (
          <div className="space-y-4">
            <label className="block">
              <span className="block text-sm font-semibold mb-2">Upload Spoken Question (.wav, .mp3, .webm, .m4a)</span>
              <input
                type="file"
                accept="audio/*"
                onChange={(e) => e.target.files?.[0] && handleFile('audio', e.target.files[0])}
                className="block w-full rounded-xl border border-slate-300 p-3"
              />
            </label>
            {audioRes && (
              <div className="rounded-2xl bg-[#FAF8F2] border border-slate-200 p-5 space-y-2">
                <p><strong>Transcript:</strong> {audioRes.transcript}</p>
                <p><strong>Answer:</strong> {audioRes.answer}</p>
              </div>
            )}
          </div>
        )}

        {tab === 'video' && (
          <div className="space-y-4">
            <label className="block">
              <span className="block text-sm font-semibold mb-2">Upload Lecture Video (.mp4, .webm, .mov)</span>
              <input
                type="file"
                accept="video/*"
                onChange={(e) => e.target.files?.[0] && handleFile('video', e.target.files[0])}
                className="block w-full rounded-xl border border-slate-300 p-3"
              />
            </label>
            {videoRes && (
              <div className="rounded-2xl bg-[#FAF8F2] border border-slate-200 p-5 space-y-2">
                <p><strong>Summary:</strong> {videoRes.summary}</p>
                <ul className="list-disc pl-5">
                  {videoRes.key_points.map((k, i) => (
                    <li key={i}>{k}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}

        {tab === 'image' && (
          <div className="space-y-4">
            <label className="block">
              <span className="block text-sm font-semibold mb-2">Upload Diagram or Handwritten Notes (.png, .jpg, .webp)</span>
              <input
                type="file"
                accept="image/*"
                onChange={(e) => e.target.files?.[0] && handleFile('image', e.target.files[0])}
                className="block w-full rounded-xl border border-slate-300 p-3"
              />
            </label>
            {imageRes && (
              <div className="rounded-2xl bg-[#FAF8F2] border border-slate-200 p-5 space-y-2">
                <p><strong>Description:</strong> {imageRes.description}</p>
                <p><strong>Labels:</strong> {imageRes.labels.join(', ')}</p>
                <p><strong>Reading Order:</strong> {imageRes.reading_order.join(' -> ')}</p>
              </div>
            )}
          </div>
        )}
      </div>
    </AppLayout>
  );
};
