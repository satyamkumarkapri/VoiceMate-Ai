import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Search, X } from 'lucide-react';

const COMMAND_ROUTES = [
  { label: 'Home', path: '/', group: 'Core' },
  { label: 'AI Chat', path: '/chat', group: 'Core' },
  { label: 'Universal Search', path: '/search', group: 'Core' },
  { label: 'Deep Research', path: '/research', group: 'Core' },
  { label: 'Document Workspace', path: '/documents', group: 'Core' },
  { label: 'Accessible Document Reader', path: '/reader', group: 'Core' },
  { label: 'Voice Assistant', path: '/voice', group: 'Core' },
  { label: 'Diagram & Notes Explorer', path: '/diagrams', group: 'Core' },
  { label: 'Module I — GenAI & Tokenization Lab', path: '/labs/module1', group: 'AI Labs' },
  { label: 'Module II — Transformer Architecture Lab', path: '/labs/module2', group: 'AI Labs' },
  { label: 'Module III — RAG & Vector Stores Hub', path: '/module3', group: 'AI Labs' },
  { label: 'Module IV — Prompt Engineering Studio', path: '/labs/module4', group: 'AI Labs' },
  { label: 'Module V — Fine-Tuning & LoRA Lab', path: '/labs/module5', group: 'AI Labs' },
  { label: 'Module VI — AI Platform & MCP Ops', path: '/labs/module6', group: 'AI Labs' },
  { label: 'Evaluation Suite', path: '/evaluation', group: 'System' },
  { label: 'Accessibility Settings', path: '/accessibility', group: 'System' },
  { label: 'Settings', path: '/settings', group: 'System' },
];

export const CommandPalette: React.FC = () => {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const navigate = useNavigate();

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setOpen((prev) => !prev);
      } else if (e.key === 'Escape') {
        setOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  if (!open) return null;

  const filtered = COMMAND_ROUTES.filter(
    (item) =>
      item.label.toLowerCase().includes(query.toLowerCase()) ||
      item.group.toLowerCase().includes(query.toLowerCase()),
  );

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Quick navigation command palette"
      className="fixed inset-0 z-50 bg-slate-900/40 backdrop-blur-xs flex items-start justify-center pt-20 px-4"
      onClick={() => setOpen(false)}
    >
      <div
        className="w-full max-w-lg rounded-2xl border border-slate-200 bg-white shadow-xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-2 px-4 py-3 border-b border-slate-200">
          <Search className="h-4 w-4 text-slate-400" aria-hidden="true" />
          <input
            autoFocus
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Jump to workspace or AI Lab... (Esc to close)"
            aria-label="Filter pages"
            className="flex-1 text-sm bg-transparent focus:outline-none text-slate-900"
          />
          <button
            type="button"
            onClick={() => setOpen(false)}
            aria-label="Close command palette"
            className="p-1 rounded-lg hover:bg-slate-100 text-slate-500 cursor-pointer"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
        <ul className="max-h-80 overflow-y-auto divide-y divide-slate-100">
          {filtered.length === 0 ? (
            <li className="px-4 py-6 text-center text-sm text-slate-500">No matching workspaces.</li>
          ) : (
            filtered.map((item) => (
              <li key={item.path}>
                <button
                  type="button"
                  onClick={() => {
                    navigate(item.path);
                    setOpen(false);
                    setQuery('');
                  }}
                  className="w-full px-4 py-2.5 text-left flex items-center justify-between hover:bg-stone-50 text-sm cursor-pointer"
                >
                  <span className="font-medium text-slate-900">{item.label}</span>
                  <span className="text-xs px-2 py-0.5 rounded-full bg-stone-100 text-slate-600">{item.group}</span>
                </button>
              </li>
            ))
          )}
        </ul>
      </div>
    </div>
  );
};
