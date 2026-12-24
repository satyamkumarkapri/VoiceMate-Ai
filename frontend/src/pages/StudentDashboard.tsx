import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Activity, Brain, CheckCircle2, Compass, Cpu, Database, FileText, Image, Mic, Sparkles, Video } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { Modal } from '../components/ui';
import { useAuth } from '../context/AuthContext';
import { useAccessibility } from '../context/AccessibilityContext';
import { apiFetch } from '../services/apiClient';
import { HealthResponse, LearningHistoryItem } from '../types/api';

export const StudentDashboard: React.FC = () => {
  const { user } = useAuth();
  const { speak } = useAccessibility();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [history, setHistory] = useState<LearningHistoryItem[]>([]);
  const [docs, setDocs] = useState<{ filename: string; chunk_count: number }[]>([]);
  const [showOnboarding, setShowOnboarding] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const loadDashboard = async () => {
      try {
        const [hRes, histRes] = await Promise.allSettled([
          apiFetch<HealthResponse>('/health'),
          apiFetch<LearningHistoryItem[]>('/auth/history?limit=10'),
        ]);
        if (hRes.status === 'fulfilled') setHealth(hRes.value);
        if (histRes.status === 'fulfilled') setHistory(histRes.value);

        try {
          const docRes = await apiFetch<{ documents: { filename: string; chunk_count: number }[] }>(
            '/module3/documents'
          );
          setDocs(docRes.documents || []);
        } catch {
          // Module 3 may not be running in isolated unit mode
        }
      } catch (err) {
        setError('Some dashboard services are currently unavailable.');
      }
    };
    loadDashboard();
  }, []);

  const usedModules = new Set(history.map((h) => h.module));
  const welcomeSummary = `Welcome ${user?.full_name || 'Student'}. You have ${docs.length} uploaded documents and ${history.length} recent learning activities.`;

  return (
    <AppLayout title="Student Dashboard">
      {/* Welcome Banner */}
      <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold">Welcome back, {user?.full_name}</h2>
          <p className="vm-muted text-slate-600 mt-1">
            Use voice commands, describe diagrams, read notes aloud, or query your study materials.
          </p>
        </div>
        <div className="flex flex-wrap gap-3">
          <button
            type="button"
            onClick={() => setShowOnboarding(true)}
            className="inline-flex items-center gap-1.5 rounded-xl bg-[#4D7C0F] px-4 py-2.5 text-sm font-bold text-white cursor-pointer"
          >
            <Compass className="h-4 w-4" aria-hidden="true" />
            <span>Quick Tour</span>
          </button>
          <button
            type="button"
            onClick={() => speak(welcomeSummary)}
            className="rounded-xl border border-slate-300 px-4 py-2.5 text-sm font-semibold hover:bg-slate-100 cursor-pointer"
          >
            Read Summary Aloud
          </button>
          <Link
            to="/voice"
            className="inline-flex items-center gap-2 rounded-xl bg-[#0D9488] px-5 py-2.5 text-sm font-bold text-white hover:bg-[#0F766E]"
          >
            <Mic className="h-4 w-4" aria-hidden="true" />
            <span>Open Voice Assistant</span>
          </Link>
        </div>
      </section>

      <Modal open={showOnboarding} onClose={() => setShowOnboarding(false)} title="Getting Started with VoiceMate AI">
        <ol className="list-decimal pl-5 space-y-2 text-sm">
          <li><strong>Upload Notes:</strong> Use Document Reader or Module 3 RAG Hub to upload PDF, DOCX, TXT, or Image notes.</li>
          <li><strong>Use Microphone:</strong> Open Voice Assistant and click Speak Question or Record Audio.</li>
          <li><strong>Ask Questions:</strong> Ask any study question by voice or keyboard.</li>
          <li><strong>Listen to Answers:</strong> Adjust playback speed, pause, resume, or replay with <code>Alt+R</code>.</li>
          <li><strong>Understand Diagrams:</strong> Upload charts or handwritten notes in Diagram Description for reading-order narration.</li>
          <li><strong>Offline AI:</strong> Use Module 4 Offline AI Studio to simplify complex text without internet.</li>
        </ol>
        <div className="flex justify-end gap-2 pt-2">
          <button type="button" onClick={() => speak('Getting started: Upload notes, use the microphone in Voice Assistant, listen to answers, explore diagrams, and use Offline AI Studio.')} className="rounded-xl border border-slate-300 px-4 py-2 text-sm font-semibold cursor-pointer">
            Read Tour Aloud
          </button>
          <button type="button" onClick={() => setShowOnboarding(false)} className="rounded-xl bg-[#0F1E36] px-4 py-2 text-sm font-bold text-white cursor-pointer">
            Got It
          </button>
        </div>
      </Modal>

      {error && (
        <div role="alert" className="rounded-xl border border-amber-300 bg-amber-50 p-4 text-sm font-medium text-amber-900">
          {error}
        </div>
      )}

      {/* Quick Actions */}
      <section aria-labelledby="quick-actions-heading" className="space-y-3">
        <h2 id="quick-actions-heading" className="text-lg font-bold">
          Quick Actions
        </h2>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[
            { to: '/reader', label: 'Read Notes Aloud', desc: 'Paragraph-by-paragraph audio reader', icon: FileText },
            { to: '/diagrams', label: 'Describe Diagram', desc: 'OCR + structured narration', icon: Image },
            { to: '/lectures', label: 'Summarize Lecture', desc: 'Video transcription & key points', icon: Video },
            { to: '/module3', label: 'Ask Textbook (RAG)', desc: 'Grounded answers with citations', icon: Database },
          ].map((action) => {
            const Icon = action.icon;
            return (
              <Link
                key={action.to}
                to={action.to}
                className="vm-card rounded-2xl border border-slate-200 bg-white p-5 shadow-sm hover:border-[#0D9488] transition-colors flex flex-col gap-2"
              >
                <Icon className="h-6 w-6 text-[#0D9488]" aria-hidden="true" />
                <span className="font-bold text-base">{action.label}</span>
                <span className="vm-muted text-sm text-slate-600">{action.desc}</span>
              </Link>
            );
          })}
        </div>
      </section>

      {/* Module Completion & Service Availability */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <h2 className="text-lg font-bold flex items-center gap-2">
            <Activity className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
            Module Completion & Access
          </h2>
          <div className="space-y-3">
            {[
              { id: 'module1', name: 'Module 1: Multimodal AI', icon: Sparkles, to: '/module1' },
              { id: 'module2', name: 'Module 2: Custom Transformers', icon: Brain, to: '/module2' },
              { id: 'module3', name: 'Module 3: RAG Knowledge Hub', icon: Database, to: '/module3' },
              { id: 'module4', name: 'Module 4: Offline AI Studio', icon: Cpu, to: '/module4' },
            ].map((m) => {
              const Icon = m.icon;
              const active = usedModules.has(m.id);
              return (
                <Link
                  key={m.id}
                  to={m.to}
                  className="flex items-center justify-between rounded-xl border border-slate-200 p-3 hover:bg-slate-50"
                >
                  <span className="flex items-center gap-2.5 font-medium">
                    <Icon className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
                    {m.name}
                  </span>
                  <span className="inline-flex items-center gap-1 text-xs font-semibold">
                    {active ? (
                      <>
                        <CheckCircle2 className="h-4 w-4 text-emerald-600" aria-hidden="true" />
                        <span className="text-emerald-700">Active</span>
                      </>
                    ) : (
                      <span className="vm-muted text-slate-500">Ready</span>
                    )}
                  </span>
                </Link>
              );
            })}
          </div>
        </section>

        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <h2 className="text-lg font-bold">Model & Service Availability</h2>
          {health ? (
            <ul className="space-y-2 text-sm">
              {Object.entries(health.dependencies).map(([svc, status]) => (
                <li key={svc} className="flex items-center justify-between rounded-xl border border-slate-200 px-3 py-2">
                  <span className="font-semibold uppercase">{svc}</span>
                  <span
                    className={`rounded-full px-2.5 py-0.5 text-xs font-bold ${
                      status === 'ok' || status === 'healthy'
                        ? 'bg-emerald-100 text-emerald-800'
                        : 'bg-amber-100 text-amber-800'
                    }`}
                  >
                    {status}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="vm-muted text-sm text-slate-600">Checking microservice health...</p>
          )}
        </section>
      </div>

      {/* Recent Documents & Recent Questions */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-3">
          <h2 className="text-lg font-bold">Recently Uploaded Documents</h2>
          {docs.length === 0 ? (
            <p className="vm-muted text-sm text-slate-600">
              No documents uploaded yet. Visit the{' '}
              <Link to="/module3" className="font-semibold text-[#0D9488] underline">
                RAG Knowledge Hub
              </Link>{' '}
              to upload PDF, DOCX, TXT, CSV, or JSON files.
            </p>
          ) : (
            <ul className="space-y-2 text-sm">
              {docs.slice(0, 5).map((d) => (
                <li key={d.filename} className="flex items-center justify-between rounded-xl border border-slate-200 px-3 py-2">
                  <span className="font-medium truncate">{d.filename}</span>
                  <span className="vm-muted text-xs text-slate-500">{d.chunk_count} chunks</span>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-3">
          <h2 className="text-lg font-bold">Recent Learning Activity</h2>
          {history.length === 0 ? (
            <p className="vm-muted text-sm text-slate-600">No recent questions or activities recorded yet.</p>
          ) : (
            <ul className="space-y-2 text-sm">
              {history.slice(0, 5).map((item, idx) => (
                <li key={item.id || idx} className="rounded-xl border border-slate-200 px-3 py-2">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-[#0D9488] uppercase text-xs">{item.module}</span>
                    <span className="vm-muted text-xs text-slate-500">{item.action}</span>
                  </div>
                  <p className="mt-1 truncate font-medium">{item.input_summary}</p>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </AppLayout>
  );
};
