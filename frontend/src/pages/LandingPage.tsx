import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  ArrowRight,
  BookOpen,
  Brain,
  Cpu,
  Database,
  FileCode2,
  FileUp,
  Globe,
  Layers,
  Mic,
  Search,
  Server,
  Sparkles,
  Volume2,
} from 'lucide-react';
import { useAccessibility } from '../context/AccessibilityContext';
import { useAuth } from '../context/AuthContext';

const EXAMPLE_PROMPTS = [
  'Explain artificial intelligence simply with a real-world example',
  'Write a Python function to reverse a string and explain each line',
  'Search the latest technology and AI research news',
  'Summarize or answer questions from my uploaded PDF notes',
];

const SIX_MODULES = [
  { num: 'Module I', title: 'GenAI & Tokenization', desc: 'Concepts, model comparison, EN/TE/HI BPE, WordPiece, SentencePiece & token economics.', to: '/labs/module1', icon: Layers },
  { num: 'Module II', title: 'Transformer Foundations', desc: 'Live Q/K/V attention maps, next-token logits, BERT/GPT/T5 comparison & decoding.', to: '/labs/module2', icon: Brain },
  { num: 'Module III', title: 'Embeddings & RAG', desc: 'Multi-format ingestion, BM25/TF-IDF/Dense, HNSW vs IVF benchmark & citations.', to: '/module3', icon: Database },
  { num: 'Module IV', title: 'Prompt Engineering', desc: 'Strategies, versioning diff, Pydantic outputs, safe tools & red-team injection tests.', to: '/labs/module4', icon: FileCode2 },
  { num: 'Module V', title: 'Fine-Tuning & Adaptation', desc: 'OpenFrontier-10K audit, VRAM estimator, DPO math & resumable LoRA proof.', to: '/labs/module5', icon: Cpu },
  { num: 'Module VI', title: 'AI Platform Engineering', desc: 'Model policy router, observability, kill switch, HITL queue, MCP, Docker & Terraform.', to: '/labs/module6', icon: Server },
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
    navigate(user ? dest : `/login?next=${encodeURIComponent(dest)}`);
  };

  return (
    <div className="min-h-screen bg-[#FAF8F2] text-[#0F1E36] flex flex-col">
      <a href="#landing-main" className="sr-only-focusable fixed top-2 left-2 z-50 rounded-lg bg-[#0F1E36] px-4 py-2 text-white font-semibold">
        Skip to main content
      </a>

      <header className="border-b border-[#E2DDD2] bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4">
          <Link to="/" className="flex items-center gap-2.5 font-extrabold text-xl">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#4A6B41] text-white">
              <BookOpen className="h-5 w-5" aria-hidden="true" />
            </span>
            <span>VoiceMate AI</span>
          </Link>

          <nav className="flex items-center gap-2.5" aria-label="Primary navigation">
            <button
              type="button"
              onClick={() => speak('VoiceMate AI. Six-module accessible Generative AI and Platform Engineering workbench. Ask a question, search, explore Transformers, or open any lab.')}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#E2DDD2] px-3 py-1.5 text-sm font-semibold hover:bg-[#F1ECE1] cursor-pointer"
              aria-label="Listen to homepage summary"
            >
              <Volume2 className="h-4 w-4 text-[#0F766E]" aria-hidden="true" />
              <span className="hidden sm:inline">Listen</span>
            </button>
            {user ? (
              <div className="flex items-center gap-2">
                <Link to="/chat" className="rounded-lg bg-[#0F1E36] px-4 py-2 text-sm font-semibold text-white hover:bg-[#1B365D]">
                  Open AI Chat
                </Link>
                <Link to="/labs/module1" className="rounded-lg border border-[#E2DDD2] px-3.5 py-2 text-sm font-semibold hover:bg-[#F1ECE1]">
                  AI Labs
                </Link>
              </div>
            ) : (
              <>
                <Link to="/login" className="rounded-lg border border-[#E2DDD2] px-4 py-2 text-sm font-semibold hover:bg-[#F1ECE1]">
                  Sign In
                </Link>
                <Link to="/register" className="rounded-lg bg-[#0F1E36] px-4 py-2 text-sm font-semibold text-white hover:bg-[#1B365D]">
                  Get Started
                </Link>
              </>
            )}
          </nav>
        </div>
      </header>

      <main id="landing-main" className="flex-1 mx-auto w-full max-w-6xl px-6 py-14 space-y-16">
        <section className="text-center space-y-7 max-w-3xl mx-auto">
          <div className="space-y-3">
            <p className="inline-flex items-center gap-2 rounded-full bg-[#E9EFE6] border border-[#C9D6C5] px-4 py-1 text-xs font-bold uppercase tracking-wider text-[#3F5E36]">
              Accessible Voice-First · Six-Module GenAI Platform
            </p>
            <h1 className="text-4xl sm:text-5xl font-extrabold tracking-tight leading-[1.12]">
              Ask clearly. Explore deeply. Engineer real AI.
            </h1>
            <p className="text-base sm:text-lg text-[#4A5568] leading-relaxed">
              An accessibility-first study companion uniting live search, grounded RAG, voice interaction, custom PyTorch Transformers, Prompt Studio, LoRA fine-tuning, and production platform engineering.
            </p>
          </div>

          <form onSubmit={handleLaunch} className="rounded-2xl border border-[#D4CEC2] bg-white p-3 shadow-sm space-y-3 text-left">
            <div className="flex items-center gap-2 px-1">
              <Search className="h-5 w-5 text-[#4A5568] shrink-0" aria-hidden="true" />
              <label htmlFor="hero-search-input" className="sr-only">Ask a question or search</label>
              <input
                id="hero-search-input"
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Ask a question, search sources, or start deep research..."
                className="w-full py-2 text-base focus:outline-none bg-transparent"
              />
              <button
                type="submit"
                className="inline-flex items-center gap-1.5 rounded-xl bg-[#0F1E36] px-4 py-2 text-sm font-semibold text-white hover:bg-[#1B365D] shrink-0 cursor-pointer"
              >
                <span>Ask</span>
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#F1ECE1] pt-2.5 px-1">
              <div className="flex flex-wrap gap-1.5" role="group" aria-label="Interaction mode">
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
                      className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold cursor-pointer ${
                        mode === m.id ? 'bg-[#0F766E] text-white' : 'bg-[#F1ECE1] text-[#0F1E36] hover:bg-[#E2DDD2]'
                      }`}
                    >
                      <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                      {m.label}
                    </button>
                  );
                })}
              </div>

              <div className="flex items-center gap-2">
                <Link to={user ? '/module3' : '/login'} className="inline-flex items-center gap-1.5 rounded-lg border border-[#E2DDD2] px-3 py-1.5 text-xs font-semibold hover:bg-[#F1ECE1]">
                  <FileUp className="h-3.5 w-3.5 text-[#4A6B41]" aria-hidden="true" />
                  Upload Docs
                </Link>
                <Link to={user ? '/voice' : '/login'} className="inline-flex items-center gap-1.5 rounded-lg border border-[#E2DDD2] px-3 py-1.5 text-xs font-semibold hover:bg-[#F1ECE1]">
                  <Mic className="h-3.5 w-3.5 text-[#0F766E]" aria-hidden="true" />
                  Voice Mode
                </Link>
              </div>
            </div>
          </form>

          <div className="flex flex-wrap justify-center gap-2">
            {EXAMPLE_PROMPTS.map((p) => (
              <button
                key={p}
                type="button"
                onClick={() => setQuery(p)}
                className="rounded-full border border-[#E2DDD2] bg-white px-3.5 py-1.5 text-xs font-medium text-[#0F1E36] hover:border-[#0F766E] cursor-pointer"
              >
                {p}
              </button>
            ))}
          </div>
        </section>

        <section className="space-y-5">
          <div className="flex items-baseline justify-between border-b border-[#E2DDD2] pb-2">
            <h2 className="text-xl font-bold">Six Working Syllabus Laboratories</h2>
            <span className="text-xs font-semibold text-[#4A6B41]">Backed by live APIs & local checkpoints</span>
          </div>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {SIX_MODULES.map((m) => {
              const Icon = m.icon;
              return (
                <Link
                  key={m.num}
                  to={user ? m.to : `/login?next=${encodeURIComponent(m.to)}`}
                  className="group rounded-2xl border border-[#E2DDD2] bg-white p-5 hover:border-[#0F766E] transition-colors flex flex-col justify-between gap-3"
                >
                  <div className="space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold uppercase tracking-wider text-[#4A6B41]">{m.num}</span>
                      <Icon className="h-4 w-4 text-[#0F766E]" aria-hidden="true" />
                    </div>
                    <h3 className="text-base font-bold group-hover:text-[#0F766E]">{m.title}</h3>
                    <p className="text-sm text-[#4A5568] leading-relaxed">{m.desc}</p>
                  </div>
                  <span className="inline-flex items-center gap-1 text-xs font-semibold text-[#0F1E36]">
                    Open lab <ArrowRight className="h-3 w-3" aria-hidden="true" />
                  </span>
                </Link>
              );
            })}
          </div>
        </section>

        <section className="rounded-2xl border border-[#E2DDD2] bg-[#F1ECE1] p-6 grid gap-6 md:grid-cols-3 text-sm">
          <div>
            <p className="font-bold text-[#0F1E36]">Intelligent Routing</p>
            <p className="mt-1 text-[#4A5568]">Math goes to the safe AST parser; private notes go to hybrid RAG; tokenization uses real BPE/WordPiece/Unigram; live web uses Firecrawl.</p>
          </div>
          <div>
            <p className="font-bold text-[#0F1E36]">Honest Hardware Engineering</p>
            <p className="mt-1 text-[#4A5568]">Designed for CPU-only 16 GB laptops with optional Colab GPU configs for QLoRA and zero invented prices or fake metrics.</p>
          </div>
          <div>
            <p className="font-bold text-[#0F1E36]">WCAG-Conscious Accessibility</p>
            <p className="mt-1 text-[#4A5568]">Keyboard skip links, focus rings, screen-reader live regions, speech speed controls, high contrast, and reduced-motion support.</p>
          </div>
        </section>
      </main>

      <footer className="border-t border-[#E2DDD2] bg-white py-5 px-6 text-center text-xs text-[#4A5568]">
        VoiceMate AI — Accessible Study Companion & Six-Module Generative AI Platform Engineering Project.
      </footer>
    </div>
  );
};
