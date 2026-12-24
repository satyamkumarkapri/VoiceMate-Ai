import React, { useState } from 'react';
import { HelpCircle, Send, Volume2 } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { useAccessibility } from '../context/AccessibilityContext';
import { apiFetch, ApiError } from '../services/apiClient';

export const HelpSupportPage: React.FC = () => {
  const { speak, announce } = useAccessibility();
  const [question, setQuestion] = useState('');
  const [modelOutput, setModelOutput] = useState('');
  const [expectedLabel, setExpectedLabel] = useState('Explanation');
  const [notes, setNotes] = useState('');
  const [msg, setMsg] = useState('');
  const [err, setErr] = useState('');

  const guideText =
    'Welcome to VoiceMate AI Help. Press Tab to move between controls. Press Alt+S to stop speech, or Alt+R to replay the last explanation. Use Voice Assistant to speak questions or commands like Read my notes and Explain this diagram.';

  const submitFeedback = async (e: React.FormEvent) => {
    e.preventDefault();
    setMsg('');
    setErr('');
    try {
      await apiFetch('/module2/feedback', {
        method: 'POST',
        body: JSON.stringify({ question, model_output: modelOutput, expected_label: expectedLabel, notes }),
      });
      setMsg('Feedback submitted for mentor review.');
      announce('Feedback submitted.');
      setQuestion('');
      setModelOutput('');
      setNotes('');
    } catch (e2) {
      setErr(e2 instanceof ApiError ? e2.message : 'Failed to submit feedback.');
    }
  };

  return (
    <AppLayout title="Help & Support">
      <div className="space-y-6">
        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-bold flex items-center gap-2">
              <HelpCircle className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
              Getting Started & Keyboard Shortcuts
            </h2>
            <button type="button" onClick={() => speak(guideText, true)} className="inline-flex items-center gap-1.5 rounded-xl bg-[#0F1E36] px-4 py-2 text-sm font-bold text-white cursor-pointer">
              <Volume2 className="h-4 w-4" /> Listen to Guide
            </button>
          </div>
          <div className="grid gap-4 md:grid-cols-2 text-sm">
            <div className="rounded-xl bg-[#FAF8F2] p-4 border border-slate-200 space-y-1.5">
              <p className="font-bold">Keyboard Navigation</p>
              <p><code>Tab / Shift + Tab</code> — Navigate controls</p>
              <p><code>Alt + S</code> — Stop speaking immediately</p>
              <p><code>Alt + R</code> — Replay last spoken answer</p>
              <p><code>Esc</code> — Close dialogs</p>
            </div>
            <div className="rounded-xl bg-[#FAF8F2] p-4 border border-slate-200 space-y-1.5">
              <p className="font-bold">Voice Commands</p>
              <p>"Read my notes" • "Explain this diagram"</p>
              <p>"Summarize this lecture" • "Pause speaking"</p>
              <p>"Continue reading" • "Explain this in simple language"</p>
            </div>
          </div>
        </section>

        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <h2 className="text-lg font-bold">Submit Explanation Feedback (Continuous Improvement)</h2>
          {msg && <div role="status" className="rounded-xl bg-emerald-50 border border-emerald-200 p-3 text-sm text-emerald-800">{msg}</div>}
          {err && <div role="alert" className="rounded-xl bg-rose-50 border border-rose-200 p-3 text-sm text-rose-800">{err}</div>}
          <form onSubmit={submitFeedback} className="space-y-3">
            <input type="text" required value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="Question asked..." className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm" />
            <input type="text" required value={modelOutput} onChange={(e) => setModelOutput(e.target.value)} placeholder="Model output or expected answer..." className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm" />
            <select value={expectedLabel} onChange={(e) => setExpectedLabel(e.target.value)} className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm bg-white">
              {['Definition', 'Explanation', 'Diagram', 'Example', 'Summary', 'Comparison', 'Procedure', 'Mathematical question', 'Technical question', 'General study question'].map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
            <textarea rows={2} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="Optional clarity notes..." className="w-full rounded-xl border border-slate-300 p-3 text-sm" />
            <button type="submit" className="inline-flex items-center gap-2 rounded-xl bg-[#0D9488] px-5 py-2.5 font-bold text-white cursor-pointer">
              <Send className="h-4 w-4" /> Submit Feedback
            </button>
          </form>
        </section>
      </div>
    </AppLayout>
  );
};
