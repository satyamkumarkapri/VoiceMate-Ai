import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Database, FileText, FolderOpen } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { apiFetch } from '../services/apiClient';

interface DocRecord {
  id: string;
  filename: string;
  chunks_indexed?: number;
  size_bytes?: number;
  created_at?: string;
}

export const UploadedDocumentsPage: React.FC = () => {
  const [mongoDocs, setMongoDocs] = useState<DocRecord[]>([]);
  const [ragDocs, setRagDocs] = useState<{ filename: string; chunk_count: number }[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.allSettled([
      apiFetch<{ documents: DocRecord[] }>('/documents'),
      apiFetch<{ documents: { filename: string; chunk_count: number }[] }>('/module3/documents'),
    ])
      .then(([mRes, rRes]) => {
        if (mRes.status === 'fulfilled') setMongoDocs(mRes.value.documents || []);
        if (rRes.status === 'fulfilled') setRagDocs(rRes.value.documents || []);
      })
      .finally(() => setLoading(false));
  }, []);

  return (
    <AppLayout title="Uploaded Documents">
      <div className="space-y-6">
        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-lg font-bold flex items-center gap-2">
              <FolderOpen className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
              Your Uploaded Files (MongoDB Atlas)
            </h2>
            <div className="flex gap-2">
              <Link to="/reader" className="rounded-xl bg-[#0D9488] px-4 py-2 text-sm font-bold text-white">Open Reader</Link>
              <Link to="/module3" className="rounded-xl bg-[#0F1E36] px-4 py-2 text-sm font-bold text-white">Index in RAG</Link>
            </div>
          </div>

          {loading ? (
            <p className="text-sm">Loading documents...</p>
          ) : mongoDocs.length === 0 ? (
            <p className="vm-muted text-sm text-slate-600">No personal documents uploaded yet. Upload a PDF, DOCX, TXT, CSV, or JSON in Module 3 or Document Reader.</p>
          ) : (
            <ul className="space-y-2 text-sm">
              {mongoDocs.map((d) => (
                <li key={d.id} className="flex items-center justify-between rounded-xl border border-slate-200 px-4 py-3">
                  <span className="flex items-center gap-2 font-semibold">
                    <FileText className="h-4 w-4 text-[#0D9488]" /> {d.filename}
                  </span>
                  <span className="vm-muted text-xs text-slate-500">
                    {d.chunks_indexed ?? 0} chunks • {d.size_bytes ? `${(d.size_bytes / 1024).toFixed(1)} KB` : ''}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-3">
          <h2 className="text-lg font-bold flex items-center gap-2">
            <Database className="h-5 w-5 text-[#4D7C0F]" aria-hidden="true" />
            Indexed Knowledge Base (ChromaDB)
          </h2>
          <div className="flex flex-wrap gap-2">
            {ragDocs.map((d) => (
              <span key={d.filename} className="rounded-full border border-slate-300 px-3 py-1 text-xs font-semibold">
                {d.filename} ({d.chunk_count} chunks)
              </span>
            ))}
          </div>
        </section>
      </div>
    </AppLayout>
  );
};
