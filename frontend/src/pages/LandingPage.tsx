import React from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { BookOpen, Brain, Cpu, Database, Image, Mic, ShieldCheck, Sparkles, Volume2 } from 'lucide-react';
import { useAccessibility } from '../context/AccessibilityContext';

export const LandingPage: React.FC = () => {
  const { speak } = useAccessibility();

  const introText =
    'Welcome to VoiceMate AI, your voice-first study companion for visually impaired learners. Upload notes, diagrams, audio questions, or lecture videos, and listen to clear, structured explanations.';

  return (
    <div className="min-h-screen bg-[#FAF8F2] text-[#0F1E36]">
      <a
        href="#landing-main"
        className="sr-only-focusable fixed top-2 left-2 z-50 rounded-lg bg-[#0F1E36] px-4 py-2 text-white font-semibold"
      >
        Skip to main content
      </a>

      <header className="border-b border-slate-200 bg-white/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-2.5 font-extrabold text-xl">
            <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#0D9488] text-white">
              <BookOpen className="h-6 w-6" aria-hidden="true" />
            </span>
            <span>VoiceMate AI</span>
          </div>
          <nav className="flex items-center gap-3" aria-label="Landing navigation">
            <button
              type="button"
              onClick={() => speak(introText)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 px-4 py-2 text-sm font-semibold hover:bg-slate-100 cursor-pointer"
            >
              <Volume2 className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
              <span>Listen</span>
            </button>
            <Link
              to="/login"
              className="rounded-xl border border-[#0F1E36] px-4 py-2 text-sm font-semibold hover:bg-slate-100"
            >
              Sign In
            </Link>
            <Link
              to="/register"
              className="rounded-xl bg-[#0F1E36] px-4 py-2 text-sm font-semibold text-white hover:bg-[#1B365D]"
            >
              Get Started
            </Link>
          </nav>
        </div>
      </header>

      <main id="landing-main" className="mx-auto max-w-7xl px-6 py-14 space-y-16">
        <motion.section
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.4 }}
          className="grid gap-10 lg:grid-cols-2 items-center"
        >
          <div className="space-y-6">
            <span className="inline-flex items-center gap-2 rounded-full bg-teal-50 border border-teal-200 px-4 py-1.5 text-sm font-semibold text-[#0D9488]">
              <Sparkles className="h-4 w-4" aria-hidden="true" />
              Accessibility-First Educational AI
            </span>
            <h1 className="text-4xl sm:text-5xl font-extrabold leading-tight tracking-tight">
              Your Voice-First Study Companion for Notes, Diagrams & Lectures
            </h1>
            <p className="text-lg text-slate-700 leading-relaxed">
              Designed for visually impaired learners. Ask questions by voice, hear step-by-step diagram descriptions,
              summarize lecture videos, query textbooks with source citations, and study offline.
            </p>
            <div className="flex flex-wrap gap-4">
              <Link
                to="/login"
                className="inline-flex items-center gap-2 rounded-xl bg-[#0D9488] px-6 py-3.5 text-base font-bold text-white shadow-md hover:bg-[#0F766E]"
              >
                <Mic className="h-5 w-5" aria-hidden="true" />
                <span>Launch Study Companion</span>
              </Link>
              <Link
                to="/register"
                className="inline-flex items-center gap-2 rounded-xl border-2 border-[#0F1E36] px-6 py-3.5 text-base font-bold hover:bg-slate-100"
              >
                <span>Create Free Account</span>
              </Link>
            </div>
          </div>

          <div className="vm-card rounded-3xl border border-slate-200 bg-white p-8 shadow-lg space-y-5">
            <h2 className="text-xl font-bold flex items-center gap-2">
              <ShieldCheck className="h-6 w-6 text-[#0D9488]" aria-hidden="true" />
              4 Real AI Modules + Screen-Reader Ready
            </h2>
            <ul className="space-y-4 text-base">
              <li className="flex items-start gap-3">
                <Image className="h-5 w-5 text-[#0D9488] mt-1 shrink-0" aria-hidden="true" />
                <div>
                  <strong>Module 1 – Multimodal AI:</strong> Text, spoken audio, lecture video, and diagram OCR + narration.
                </div>
              </li>
              <li className="flex items-start gap-3">
                <Brain className="h-5 w-5 text-[#0D9488] mt-1 shrink-0" aria-hidden="true" />
                <div>
                  <strong>Module 2 – Custom PyTorch Transformers:</strong> Encoder-only classifier, Decoder-only generator, and Encoder-Decoder simplifier.
                </div>
              </li>
              <li className="flex items-start gap-3">
                <Database className="h-5 w-5 text-[#0D9488] mt-1 shrink-0" aria-hidden="true" />
                <div>
                  <strong>Module 3 – Grounded RAG Hub:</strong> ChromaDB retrieval from PDF, DOCX, TXT, CSV, and JSON with strict citations.
                </div>
              </li>
              <li className="flex items-start gap-3">
                <Cpu className="h-5 w-5 text-[#0D9488] mt-1 shrink-0" aria-hidden="true" />
                <div>
                  <strong>Module 4 – Offline AI & Fine-Tuning:</strong> Local Qwen2.5-0.5B inference + LoRA fine-tuning without internet.
                </div>
              </li>
            </ul>
          </div>
        </motion.section>
      </main>
    </div>
  );
};
