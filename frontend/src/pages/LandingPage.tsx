import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { ArrowRight, BookOpen, FileUp, Globe, Layers, Mic, Search, Sparkles, Volume2 } from 'lucide-react';
import { useAccessibility } from '../context/AccessibilityContext';
import { useAuth } from '../context/AuthContext';

const EXAMPLE_PROMPTS = [
  'Explain transformer self-attention step by step',
  'Search recent research on accessible AI for blind students',
  'Compare mitosis and meiosis in a clear table',
  'Calculate sqrt(144) + 25 * 4',
];

export const LandingPage: React.FC = () => {
  const { speak } = useAccessibility();
  const { user } = useAuth();
  const navigate = useNavigate();

  const [query, setQuery] = useState('');
  const [mode, setMode] = useState<'chat' | 'search' | 'research'>('chat');

  const handleLaunch = (e: React.FormEvent) => {
    e.preventDefault();
    const target = mode === 'search' ? '/search' : mode === 'research' ? '/research' : '/chat';
    const dest = query.trim() ? `${target}?q=${encodeURIComponent(query.trim())}` : target;
    if (user) {
      navigate(dest);
    } else {
      navigate(`/login?next=${encodeURIComponent(dest)}`);
    }
  };

  return (
    <div className="min-h-screen bg-[#FAF8F2] text-[#0F1E36] flex flex-col">
      <a href="#landing-main" className="sr-only-focusable fixed top-2 left-2 z-50 rounded-lg bg-[#0F1E36] px-4 py-2 text-white font-semibold">
        Skip to main content
      </a>

      {/* 1. Clean Navigation Bar */}
      <header className="border-b border-slate-200/80 bg-white/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4">
          <Link to="/" className="flex items-center gap-2.5 font-extrabold text-xl">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#0D9488] text-white">
              <BookOpen className="h-5 w-5" aria-hidden="true" />
            </span>
            <span>VoiceMate AI</span>
          </Link>

          <nav className="flex items-center gap-3" aria-label="Primary navigation">
            <button
              type="button"
              onClick={() => speak('VoiceMate AI. Ask anything, research deeply, understand everything. Enter a question or sign in to start.')}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 px-3.5 py-2 text-sm font-semibold hover:bg-slate-100 cursor-pointer"
              aria-label="Listen to page summary"
            >
              <Volume2 className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
              <span className="hidden sm:inline">Listen</span>
            </button>
            {user ? (
              <Link to="/chat" className="rounded-xl bg-[#0F1E36] px-4 py-2 text-sm font-bold text-white hover:bg-[#1B365D]">
                Open Workspace
              </Link>
            ) : (
              <>
                <Link to="/login" className="rounded-xl border border-slate-300 px-4 py-2 text-sm font-semibold hover:bg-slate-100">
                  Sign In
                </Link>
                <Link to="/register" className="rounded-xl bg-[#0F1E36] px-4 py-2 text-sm font-bold text-white hover:bg-[#1B365D]">
                  Get Started
                </Link>
              </>
            )}
          </nav>
        </div>
      </header>

      <main id="landing-main" className="flex-1 mx-auto w-full max-w-5xl px-6 py-16 space-y-20">
        {/* 2. Strong Hero + 3. Central AI Search/Chat Input */}
        <section className="text-center space-y-8">
          <div className="space-y-4 max-w-3xl mx-auto">
            <span className="inline-flex items-center gap-2 rounded-full bg-[#F3EFE6] border border-slate-300/80 px-4 py-1.5 text-xs font-bold uppercase tracking-wider text-[#0F1E36]">
              <Sparkles className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
              Voice-First AI Research & Study Platform
            </span>
            <h1 className="text-4xl sm:text-5xl font-extrabold tracking-tight leading-tight">
              Ask anything. Research deeply. Understand everything.
            </h1>
            <p className="text-lg text-slate-700 leading-relaxed">
              Learn by listening. Understand by speaking. Search the live web, analyze academic papers, query your own documents, and hear complex diagrams explained clearly.
            </p>
          </div>

          <form onSubmit={handleLaunch} className="max-w-3xl mx-auto rounded-3xl border border-slate-300 bg-white p-3 shadow-md space-y-3">
            <div className="flex items-center gap-2 px-2">
              <Search className="h-5 w-5 text-slate-400 shrink-0" aria-hidden="true" />
              <label htmlFor="hero-search-input" className="sr-only">Ask a question or enter a research topic</label>
              <input
                id="hero-search-input"
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Ask a question, search the web, or start deep research..."
                className="w-full py-2.5 text-base sm:text-lg focus:outline-none bg-transparent"
              />
              <button
                type="submit"
                className="inline-flex items-center gap-1.5 rounded-2xl bg-[#0F1E36] px-5 py-2.5 text-sm font-bold text-white hover:bg-[#1B365D] shrink-0 cursor-pointer"
              >
                <span>Go</span>
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>

            {/* 5. Web-Search, Research & 6. Document Upload Shortcuts */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5 px-2">
              <div className="flex flex-wrap gap-2" role="group" aria-label="Select AI mode">
                {[
                  { id: 'chat', label: 'AI Chat', icon: Sparkles },
                  { id: 'search', label: 'Web Search', icon: Globe },
                  { id: 'research', label: 'Deep Research', icon: Layers },
                ].map((m) => {
                  const Icon = m.icon;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => setMode(m.id as typeof mode)}
                      aria-pressed={mode === m.id}
                      className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-bold cursor-pointer ${
                        mode === m.id ? 'bg-[#0D9488] text-white' : 'bg-[#F3EFE6] text-[#0F1E36] hover:bg-slate-200'
                      }`}
                    >
                      <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                      {m.label}
                    </button>
                  );
                })}
              </div>

              <div className="flex items-center gap-2">
                <Link to={user ? '/documents' : '/login'} className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 px-3 py-1.5 text-xs font-semibold hover:bg-slate-100">
                  <FileUp className="h-3.5 w-3.5 text-[#4D7C0F]" aria-hidden="true" />
                  Upload Document
                </Link>
                <Link to={user ? '/voice' : '/login'} className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 px-3 py-1.5 text-xs font-semibold hover:bg-slate-100">
                  <Mic className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
                  Voice Mode
                </Link>
              </div>
            </div>
          </form>

          {/* 4. Suggested Example Prompts */}
          <div className="flex flex-wrap justify-center gap-2 max-w-3xl mx-auto">
            {EXAMPLE_PROMPTS.map((p) => (
              <button
                key={p}
                type="button"
                onClick={() => setQuery(p)}
                className="rounded-full border border-slate-300 bg-white px-3.5 py-1.5 text-xs font-medium hover:border-[#0D9488] cursor-pointer"
              >
                {p}
              </button>
            ))}
          </div>
        </section>

        {/* 7. Main Capabilities & 8. Accessibility / Voice Features */}
        <section className="grid gap-6 md:grid-cols-3">
          <div className="rounded-2xl border border-slate-200 bg-white p-6 space-y-2">
            <Globe className="h-6 w-6 text-[#0D9488]" aria-hidden="true" />
            <h2 className="text-lg font-bold">Universal Search & Deep Research</h2>
            <p className="text-sm text-slate-600 leading-relaxed">
              Combines live web sources, Wikipedia, arXiv academic papers, and your private documents into source-cited answers.
            </p>
          </div>
          <div className="rounded-2xl border border-slate-200 bg-white p-6 space-y-2">
            <BookOpen className="h-6 w-6 text-[#4D7C0F]" aria-hidden="true" />
            <h2 className="text-lg font-bold">Document & Diagram Intelligence</h2>
            <p className="text-sm text-slate-600 leading-relaxed">
              Upload PDFs, DOCX, CSV, JSON, or diagram images for OCR extraction, logical reading order, study notes, and comparisons.
            </p>
          </div>
          <div className="rounded-2xl border border-slate-200 bg-white p-6 space-y-2">
            <Mic className="h-6 w-6 text-[#0F1E36]" aria-hidden="true" />
            <h2 className="text-lg font-bold">WCAG 2.2 AA Voice-First UX</h2>
            <p className="text-sm text-slate-600 leading-relaxed">
              Full keyboard navigation, screen-reader announcements, speech speed control, high-contrast mode, and offline AI explanations.
            </p>
          </div>
        </section>

        {/* 9. Simple Product Demonstration */}
        <section className="rounded-3xl border border-slate-200 bg-[#F3EFE6] p-8 space-y-4">
          <h2 className="text-xl font-bold">How VoiceMate AI Routes Your Request</h2>
          <div className="grid gap-4 sm:grid-cols-3 text-sm">
            <div className="rounded-2xl bg-white p-4 border border-slate-200">
              <p className="font-bold text-[#0D9488]">1. Ask or Upload</p>
              <p className="mt-1 text-slate-600">Speak a question, type a math problem, or upload a textbook PDF or science diagram.</p>
            </div>
            <div className="rounded-2xl bg-white p-4 border border-slate-200">
              <p className="font-bold text-[#4D7C0F]">2. Intelligent Routing</p>
              <p className="mt-1 text-slate-600">Our engine selects exact math computation, ChromaDB RAG, live Web/arXiv search, or local LLM inference.</p>
            </div>
            <div className="rounded-2xl bg-white p-4 border border-slate-200">
              <p className="font-bold text-[#0F1E36]">3. Listen & Verify</p>
              <p className="mt-1 text-slate-600">Hear structured answers aloud with adjustable speed and inspect real source citations.</p>
            </div>
          </div>
        </section>
      </main>

      {/* 10. Concise Footer */}
      <footer className="border-t border-slate-200 bg-white py-6 px-6 text-center text-xs text-slate-600">
        VoiceMate AI — Accessible Study Companion, Universal Search & Research Platform.
      </footer>
    </div>
  );
};
