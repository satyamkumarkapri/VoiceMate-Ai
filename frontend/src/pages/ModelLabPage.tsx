import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Cpu,
  Layers,
  Database,
  HardDrive,
  Activity,
  BarChart3,
  ArrowRight,
  Sparkles,
  Image as ImageIcon,
  FileText,
  Video,
  CheckCircle2,
  AlertTriangle,
} from 'lucide-react';
import { apiFetch } from '../services/apiClient';
import { AppLayout } from '../components/AppLayout';

interface RegistryModel {
  model_name: string;
  version?: string;
  architecture?: string;
  status?: string;
  device?: string;
  available?: boolean;
  last_evaluation?: string;
}

const WORKSPACES = [
  {
    title: 'Module 1: Multimodal AI Studio',
    description: 'Text Q&A, speech transcription, lecture video summarization, and OCR diagram descriptions.',
    to: '/module1',
    icon: Sparkles,
    badge: 'Text • Audio • Video • Image',
  },
  {
    title: 'Module 2: Custom Transformers',
    description: 'Run inference on custom-trained Encoder classifier, Decoder generator, and Seq2Seq simplifier.',
    to: '/module2',
    icon: Layers,
    badge: 'PyTorch From Scratch',
  },
  {
    title: 'Module 3: RAG Knowledge Hub',
    description: 'Query uploaded PDF, DOCX, TXT, CSV, and JSON documents with grounded citations.',
    to: '/module3',
    icon: Database,
    badge: 'ChromaDB Retrieval',
  },
  {
    title: 'Module 4: Offline AI Studio',
    description: 'Local open-source Qwen2.5-0.5B inference & LoRA fine-tuned model comparison.',
    to: '/module4',
    icon: HardDrive,
    badge: 'Local / Offline',
  },
  {
    title: 'Diagram Understanding',
    description: 'Upload flowcharts, science diagrams, or handwritten notes for logical reading order.',
    to: '/diagrams',
    icon: ImageIcon,
    badge: 'OCR + Vision',
  },
  {
    title: 'Document Reader',
    description: 'Accessible sentence-by-sentence audio reader with heading navigation.',
    to: '/reader',
    icon: FileText,
    badge: 'WCAG 2.2 AA',
  },
  {
    title: 'Lecture Summarizer',
    description: 'Extract audio and key educational points from lecture videos.',
    to: '/lectures',
    icon: Video,
    badge: 'Video + Audio',
  },
  {
    title: 'Training Dashboard',
    description: 'Inspect training runs, loss curves, and checkpoint status.',
    to: '/training',
    icon: Activity,
    badge: 'MLOps',
  },
  {
    title: 'Model Evaluation',
    description: 'Review actual test metrics, F1 scores, ROUGE, and RAG Recall@5.',
    to: '/evaluation',
    icon: BarChart3,
    badge: 'Benchmarks',
  },
];

export function ModelLabPage() {
  const [models, setModels] = useState<RegistryModel[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    apiFetch<{ models?: RegistryModel[] } | RegistryModel[]>('/models/registry')
      .then((data) => {
        if (!active) return;
        const list = Array.isArray(data) ? data : data.models || [];
        setModels(list);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Unable to load model registry');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <AppLayout title="Model Lab">
      <div className="max-w-6xl mx-auto space-y-8">
      <header className="space-y-2">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-teal-50 border border-teal-200 text-teal-800 text-xs font-medium">
          <Cpu className="w-3.5 h-3.5" aria-hidden="true" />
          VoiceMate Model Lab &amp; AI Studios
        </div>
        <h1 className="text-3xl font-bold text-slate-900 tracking-tight">Model Lab</h1>
        <p className="text-slate-600 max-w-2xl">
          Unified hub for VoiceMate AI modules, custom PyTorch Transformers, multimodal studios, training runs, and live model registry status.
        </p>
      </header>

      <section aria-labelledby="workspaces-heading" className="space-y-4">
        <h2 id="workspaces-heading" className="text-lg font-semibold text-slate-900">
          AI Workspaces &amp; Tools
        </h2>
        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {WORKSPACES.map((ws) => {
            const Icon = ws.icon;
            return (
              <Link
                key={ws.to}
                to={ws.to}
                className="group bg-white rounded-2xl border border-slate-200 p-5 shadow-sm hover:border-teal-600 hover:shadow-md transition-all flex flex-col justify-between gap-4"
              >
                <div className="space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="p-2 rounded-xl bg-stone-100 text-slate-800 group-hover:bg-teal-50 group-hover:text-teal-700 transition-colors">
                      <Icon className="w-5 h-5" aria-hidden="true" />
                    </span>
                    <span className="text-xs font-medium px-2.5 py-0.5 rounded-full bg-stone-100 text-slate-600">
                      {ws.badge}
                    </span>
                  </div>
                  <h3 className="font-semibold text-slate-900 group-hover:text-teal-800 transition-colors">
                    {ws.title}
                  </h3>
                  <p className="text-sm text-slate-600">{ws.description}</p>
                </div>
                <span className="inline-flex items-center gap-1.5 text-sm font-medium text-teal-700">
                  Open workspace
                  <ArrowRight className="w-4 h-4 group-hover:translate-x-0.5 transition-transform" aria-hidden="true" />
                </span>
              </Link>
            );
          })}
        </div>
      </section>

      <section aria-labelledby="registry-heading" className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm space-y-4">
        <div className="flex items-center justify-between gap-3">
          <h2 id="registry-heading" className="text-lg font-semibold text-slate-900">
            Live Model Registry
          </h2>
          <Link to="/evaluation" className="text-sm font-medium text-teal-700 hover:underline">
            View full evaluation metrics
          </Link>
        </div>

        {loading && <p className="text-sm text-slate-500">Loading model registry...</p>}
        {error && (
          <div className="flex items-center gap-2 text-sm text-amber-800 bg-amber-50 border border-amber-200 rounded-xl p-3">
            <AlertTriangle className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>{error}</span>
          </div>
        )}
        {!loading && !error && models.length === 0 && (
          <p className="text-sm text-slate-600">No models registered yet.</p>
        )}
        {!loading && models.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-slate-600">
                  <th className="py-2.5 pr-4 font-medium">Model</th>
                  <th className="py-2.5 pr-4 font-medium">Architecture</th>
                  <th className="py-2.5 pr-4 font-medium">Device</th>
                  <th className="py-2.5 pr-4 font-medium">Version</th>
                  <th className="py-2.5 font-medium">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {models.map((m, i) => (
                  <tr key={`${m.model_name}-${i}`}>
                    <td className="py-3 pr-4 font-medium text-slate-900">{m.model_name}</td>
                    <td className="py-3 pr-4 text-slate-600">{m.architecture || '—'}</td>
                    <td className="py-3 pr-4 text-slate-600">{m.device || 'auto'}</td>
                    <td className="py-3 pr-4 text-slate-600">{m.version || 'v1'}</td>
                    <td className="py-3">
                      <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-medium bg-teal-50 text-teal-800 border border-teal-200">
                        <CheckCircle2 className="w-3.5 h-3.5" aria-hidden="true" />
                        {m.status || (m.available ? 'Available' : 'Registered')}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
      </div>
    </AppLayout>
  );
}
