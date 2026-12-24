import React, { useEffect, useState } from 'react';
import { History, Volume2 } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { useAccessibility } from '../context/AccessibilityContext';
import { apiFetch } from '../services/apiClient';
import { LearningHistoryItem } from '../types/api';

export const LearningHistoryPage: React.FC = () => {
  const { speak } = useAccessibility();
  const [items, setItems] = useState<LearningHistoryItem[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    apiFetch<LearningHistoryItem[]>('/auth/history?limit=100')
      .then(setItems)
      .catch(() => setItems([]))
      .finally(() => setLoading(false));
  }, []);

  return (
    <AppLayout title="Learning History">
      <div className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
        <h2 className="text-lg font-bold flex items-center gap-2">
          <History className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
          Recent Study Sessions
        </h2>
        {loading ? (
          <p>Loading learning history...</p>
        ) : items.length === 0 ? (
          <p className="vm-muted text-sm text-slate-600">No study interactions logged yet.</p>
        ) : (
          <ul className="space-y-3">
            {items.map((item, idx) => (
              <li key={item.id || idx} className="rounded-xl border border-slate-200 p-4 space-y-1">
                <div className="flex items-center justify-between text-xs font-bold uppercase text-[#0D9488]">
                  <span>{item.module} — {item.action}</span>
                  <button
                    type="button"
                    onClick={() => speak(`${item.input_summary}. ${item.output_summary}`)}
                    className="inline-flex items-center gap-1 hover:underline cursor-pointer"
                  >
                    <Volume2 className="h-3.5 w-3.5" /> Read
                  </button>
                </div>
                <p className="font-semibold">{item.input_summary}</p>
                <p className="vm-muted text-sm text-slate-600">{item.output_summary}</p>
              </li>
            ))}
          </ul>
        )}
      </div>
    </AppLayout>
  );
};
