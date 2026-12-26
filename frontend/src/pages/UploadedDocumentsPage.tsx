import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { BookOpen, Database, FileText, FolderOpen, GitCompare, Loader2, Volume2 } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { apiFetch } from '../services/apiClient';
import { useAccessibility } from '../context/AccessibilityContext';

interface DocRecord {
  id: string;
  filename: string;
  chunks_indexed?: number;
  size_bytes?: number;
  created_at?: string;
}

interface StudyNotesResponse {
  document: string;
  study_notes: string;
  key_excerpts: string[];
  sources: { document: string; page?: number; content: string }[];
}

interface CompareResponse {
  doc1: string;
  doc2: string;
  doc1_summary: string;
  doc2_summary: string;
  doc1_excerpts: string[];
  doc2_excerpts: string[];
}

export const UploadedDocumentsPage: React.FC = () => {
  const { speak, announce } = useAccessibility();
  const [mongoDocs, setMongoDocs] = useState<DocRecord[]>([]);
  const [ragDocs, setRagDocs] = useState<{ filename: string; chunk_count: number }[]>([]);
  const [loading, setLoading] = useState(true);

  const [selectedDoc, setSelectedDoc] = useState('');
  const [notesLoading, setNotesLoading] = useState(false);
  const [studyNotes, setStudyNotes] = useState<StudyNotesResponse | null>(null);
  const [notesError, setNotesError] = useState('');

  const [doc1, setDoc1] = useState('');
  const [doc2, setDoc2] = useState('');
  const [compareLoading, setCompareLoading] = useState(false);
  const [comparison, setComparison] = useState<CompareResponse | null>(null);
  const [compareError, setCompareError] = useState('');

  useEffect(() => {
    Promise.allSettled([
      apiFetch<{ documents: DocRecord[] }>('/documents'),
      apiFetch<{ documents: { filename: string; chunk_count: number }[] }>('/module3/documents'),
    ])
      .then(([mRes, rRes]) => {
        if (mRes.status === 'fulfilled') setMongoDocs(mRes.value.documents || []);
        if (rRes.status === 'fulfilled') {
          const docs = rRes.value.documents || [];
          setRagDocs(docs);
          if (docs.length > 0) {
            setSelectedDoc(docs[0].filename);
            setDoc1(docs[0].filename);
            setDoc2(docs.length > 1 ? docs[1].filename : docs[0].filename);
          }
        }
      })
      .finally(() => setLoading(false));
  }, []);

  const handleGenerateNotes = async () => {
    if (!selectedDoc) return;
    setNotesLoading(true);
    setNotesError('');
    setStudyNotes(null);
    announce(`Generating study notes for ${selectedDoc}`);
    try {
      const res = await apiFetch<StudyNotesResponse>('/module3/study-notes', {
        method: 'POST',
        body: JSON.stringify({ document: selectedDoc }),
      });
      setStudyNotes(res);
      announce('Study notes ready.');
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to generate study notes.';
      setNotesError(msg);
      announce(`Error: ${msg}`);
    } finally {
      setNotesLoading(false);
    }
  };

  const handleCompare = async () => {
    if (!doc1 || !doc2) return;
    setCompareLoading(true);
    setCompareError('');
    setComparison(null);
    announce(`Comparing ${doc1} and ${doc2}`);
    try {
      const res = await apiFetch<CompareResponse>('/module3/compare', {
        method: 'POST',
        body: JSON.stringify({ doc1, doc2 }),
      });
      setComparison(res);
      announce('Document comparison ready.');
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to compare documents.';
      setCompareError(msg);
      announce(`Error: ${msg}`);
    } finally {
      setCompareLoading(false);
    }
  };

  return (
    <AppLayout title="My Documents">
      <div className="space-y-6">
        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-lg font-bold flex items-center gap-2">
              <FolderOpen className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
              Your Uploaded Files (MongoDB Atlas)
            </h2>
            <div className="flex flex-wrap gap-2">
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
                    <FileText className="h-4 w-4 text-[#0D9488]" aria-hidden="true" /> {d.filename}
                  </span>
                  <span className="vm-muted text-xs text-slate-500">
                    {d.chunks_indexed ?? 0} chunks • {d.size_bytes ? `${(d.size_bytes / 1024).toFixed(1)} KB` : ''}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <h2 className="text-lg font-bold flex items-center gap-2">
            <Database className="h-5 w-5 text-[#4D7C0F]" aria-hidden="true" />
            Indexed Knowledge Base (ChromaDB)
          </h2>
          {ragDocs.length === 0 ? (
            <p className="text-sm text-slate-600">No indexed documents found in ChromaDB yet.</p>
          ) : (
            <div className="flex flex-wrap gap-2">
              {ragDocs.map((d) => (
                <span key={d.filename} className="rounded-full border border-slate-300 px-3 py-1 text-xs font-semibold">
                  {d.filename} ({d.chunk_count} chunks)
                </span>
              ))}
            </div>
          )}
        </section>

        <div className="grid lg:grid-cols-2 gap-6">
          <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
            <h2 className="text-lg font-bold flex items-center gap-2">
              <BookOpen className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
              Generate Study Notes
            </h2>
            <p className="text-sm text-slate-600">
              Create structured, audio-friendly study notes grounded in an indexed document.
            </p>
            <div className="flex flex-col sm:flex-row gap-2">
              <label htmlFor="study-doc-select" className="sr-only">Select document for study notes</label>
              <select
                id="study-doc-select"
                value={selectedDoc}
                onChange={(e) => setSelectedDoc(e.target.value)}
                className="flex-1 rounded-xl border border-slate-300 px-3 py-2 text-sm bg-stone-50"
              >
                <option value="">Select indexed document...</option>
                {ragDocs.map((d) => (
                  <option key={d.filename} value={d.filename}>{d.filename}</option>
                ))}
              </select>
              <button
                type="button"
                onClick={handleGenerateNotes}
                disabled={notesLoading || !selectedDoc}
                className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#0F1E36] px-4 py-2 text-sm font-bold text-white disabled:opacity-50"
              >
                {notesLoading && <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />}
                Generate Notes
              </button>
            </div>
            {notesError && <p role="alert" className="text-sm text-rose-700">{notesError}</p>}
            {studyNotes && (
              <div className="rounded-xl border border-slate-200 bg-stone-50 p-4 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <h3 className="font-semibold text-sm text-slate-900">Notes: {studyNotes.document}</h3>
                  <button
                    type="button"
                    onClick={() => speak(studyNotes.study_notes)}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium"
                  >
                    <Volume2 className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
                    Read Aloud
                  </button>
                </div>
                <p className="text-sm text-slate-700 whitespace-pre-wrap">{studyNotes.study_notes}</p>
              </div>
            )}
          </section>

          <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
            <h2 className="text-lg font-bold flex items-center gap-2">
              <GitCompare className="h-5 w-5 text-[#4D7C0F]" aria-hidden="true" />
              Compare Two Documents
            </h2>
            <p className="text-sm text-slate-600">
              Compare key concepts and retrieved excerpts across two indexed documents.
            </p>
            <div className="grid sm:grid-cols-2 gap-2">
              <div>
                <label htmlFor="compare-doc-1" className="block text-xs font-medium text-slate-600 mb-1">Document 1</label>
                <select
                  id="compare-doc-1"
                  value={doc1}
                  onChange={(e) => setDoc1(e.target.value)}
                  className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm bg-stone-50"
                >
                  <option value="">Select first document...</option>
                  {ragDocs.map((d) => (
                    <option key={`d1-${d.filename}`} value={d.filename}>{d.filename}</option>
                  ))}
                </select>
              </div>
              <div>
                <label htmlFor="compare-doc-2" className="block text-xs font-medium text-slate-600 mb-1">Document 2</label>
                <select
                  id="compare-doc-2"
                  value={doc2}
                  onChange={(e) => setDoc2(e.target.value)}
                  className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm bg-stone-50"
                >
                  <option value="">Select second document...</option>
                  {ragDocs.map((d) => (
                    <option key={`d2-${d.filename}`} value={d.filename}>{d.filename}</option>
                  ))}
                </select>
              </div>
            </div>
            <button
              type="button"
              onClick={handleCompare}
              disabled={compareLoading || !doc1 || !doc2}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#0D9488] px-4 py-2 text-sm font-bold text-white disabled:opacity-50"
            >
              {compareLoading && <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />}
              Compare Documents
            </button>
            {compareError && <p role="alert" className="text-sm text-rose-700">{compareError}</p>}
            {comparison && (
              <div className="rounded-xl border border-slate-200 bg-stone-50 p-4 space-y-3 text-sm">
                <div>
                  <h3 className="font-semibold text-slate-900">{comparison.doc1}</h3>
                  <p className="text-slate-700 mt-1">{comparison.doc1_summary}</p>
                </div>
                <div className="border-t border-slate-200 pt-3">
                  <h3 className="font-semibold text-slate-900">{comparison.doc2}</h3>
                  <p className="text-slate-700 mt-1">{comparison.doc2_summary}</p>
                </div>
              </div>
            )}
          </section>
        </div>
      </div>
    </AppLayout>
  );
};
