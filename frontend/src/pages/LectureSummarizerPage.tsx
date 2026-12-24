import React, { useState } from 'react';
import { Upload, Video, Volume2 } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { useAccessibility } from '../context/AccessibilityContext';
import { apiFetch, ApiError } from '../services/apiClient';
import { Module1VideoResponse } from '../types/api';

export const LectureSummarizerPage: React.FC = () => {
  const { prefs, speak, announce } = useAccessibility();
  const [result, setResult] = useState<Module1VideoResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setError('');
    setLoading(true);
    announce('Uploading and summarizing lecture video.');

    try {
      const formData = new FormData();
      formData.append('file', file);
      const res = await apiFetch<Module1VideoResponse>('/module1/video', {
        method: 'POST',
        body: formData,
      });
      setResult(res);
      if (prefs.auto_speak_answers) {
        speak(`Lecture summary: ${res.summary}. Key points: ${res.key_points.join('. ')}`);
      }
      announce('Lecture summary ready.');
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Lecture summarization failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <AppLayout title="Lecture Video Summarizer">
      <div className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-bold flex items-center gap-2">
              <Video className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
              Upload Lecture Video
            </h2>
            <p className="vm-muted text-sm text-slate-600">
              Extracts audio track, transcribes speech with Whisper, analyzes representative frames, and produces key points.
            </p>
          </div>
          <label className="inline-flex items-center gap-2 rounded-xl bg-[#0D9488] px-5 py-3 font-bold text-white hover:bg-[#0F766E] cursor-pointer">
            <Upload className="h-5 w-5" aria-hidden="true" />
            <span>{loading ? 'Processing Video...' : 'Upload Lecture Video'}</span>
            <input
              type="file"
              accept="video/*"
              onChange={handleUpload}
              className="sr-only"
              aria-label="Upload lecture video"
            />
          </label>
        </div>

        {error && (
          <div role="alert" className="rounded-xl border border-rose-300 bg-rose-50 p-3 text-sm text-rose-800">
            {error}
          </div>
        )}

        {result && (
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-lg font-bold">Lecture Summary</h3>
              <button
                type="button"
                onClick={() => speak(`${result.summary}. Key points: ${result.key_points.join('. ')}`)}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[#0F1E36] px-4 py-2 text-sm font-bold text-white cursor-pointer"
              >
                <Volume2 className="h-4 w-4" aria-hidden="true" />
                Speak Summary
              </button>
            </div>
            <p className="rounded-xl bg-[#FAF8F2] p-4 border border-slate-200 leading-relaxed">{result.summary}</p>
            <div className="rounded-xl border border-slate-200 p-4">
              <h4 className="font-bold mb-2">Key Educational Points</h4>
              <ul className="list-disc pl-5 space-y-1.5">
                {result.key_points.map((pt, i) => (
                  <li key={i}>{pt}</li>
                ))}
              </ul>
            </div>
          </div>
        )}
      </div>
    </AppLayout>
  );
};
