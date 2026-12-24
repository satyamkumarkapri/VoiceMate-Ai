import React, { useEffect, useState } from 'react';
import { BarChart3 } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { apiFetch } from '../services/apiClient';

export const EvaluationDashboard: React.FC = () => {
  const [m2Eval, setM2Eval] = useState<Record<string, any> | null>(null);
  const [m3Eval, setM3Eval] = useState<Record<string, any> | null>(null);

  useEffect(() => {
    apiFetch<Record<string, any>>('/module2/metrics').then(setM2Eval).catch(() => null);
    apiFetch<Record<string, any>>('/module3/evaluation').then(setM3Eval).catch(() => null);
  }, []);

  return (
    <AppLayout title="Evaluation Dashboard">
      <div className="space-y-6">
        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <h2 className="text-lg font-bold flex items-center gap-2">
            <BarChart3 className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
            Module 3: RAG 20-Question Evaluation Results
          </h2>
          {!m3Eval ? (
            <p className="vm-muted text-sm text-slate-600">Run the 20-question RAG evaluation to view hit rate, Recall@5, faithfulness, and citation correctness.</p>
          ) : (
            <div className="grid gap-4 sm:grid-cols-4 text-sm">
              <div className="rounded-xl bg-[#FAF8F2] p-4 border border-slate-200">
                <p className="vm-muted text-slate-600">Retrieval Hit Rate</p>
                <p className="text-2xl font-extrabold text-[#0F1E36]">{((m3Eval.retrieval_hit_rate || 0) * 100).toFixed(1)}%</p>
              </div>
              <div className="rounded-xl bg-[#FAF8F2] p-4 border border-slate-200">
                <p className="vm-muted text-slate-600">Recall@5</p>
                <p className="text-2xl font-extrabold text-[#0F1E36]">{((m3Eval.recall_at_5 || 0) * 100).toFixed(1)}%</p>
              </div>
              <div className="rounded-xl bg-[#FAF8F2] p-4 border border-slate-200">
                <p className="vm-muted text-slate-600">Answer Faithfulness</p>
                <p className="text-2xl font-extrabold text-[#0F1E36]">{((m3Eval.answer_faithfulness || 0) * 100).toFixed(1)}%</p>
              </div>
              <div className="rounded-xl bg-[#FAF8F2] p-4 border border-slate-200">
                <p className="vm-muted text-slate-600">Citation Correctness</p>
                <p className="text-2xl font-extrabold text-[#0F1E36]">{((m3Eval.citation_correctness || 0) * 100).toFixed(1)}%</p>
              </div>
            </div>
          )}
        </section>

        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-3">
          <h2 className="text-lg font-bold">Module 2: Transformer Test Set Evaluation</h2>
          {!m2Eval ? (
            <p className="vm-muted text-sm text-slate-600">No Module 2 evaluation results found yet.</p>
          ) : (
            <pre className="rounded-xl bg-[#FAF8F2] p-4 text-xs overflow-x-auto border border-slate-200">
              {JSON.stringify(m2Eval, null, 2)}
            </pre>
          )}
        </section>
      </div>
    </AppLayout>
  );
};
