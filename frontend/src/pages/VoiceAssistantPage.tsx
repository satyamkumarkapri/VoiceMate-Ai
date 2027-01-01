import React, { useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Mic, MicOff, Send, Sparkles, Volume2 } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { SpeechControls } from '../components/SpeechControls';
import { StatusBadge } from '../components/ui';
import { useAccessibility } from '../context/AccessibilityContext';
import { apiFetch, apiRootFetch, ApiError } from '../services/apiClient';
import { Module1AudioResponse, Module1TextResponse, RAGQueryResponse } from '../types/api';

interface Message {
  role: 'user' | 'assistant';
  text: string;
  details?: string[];
}

const VOICE_COMMANDS = [
  'Read my notes',
  'Explain this diagram',
  'Summarize this lecture',
  'Explain this in simple language',
  'Pause speaking',
  'Continue reading',
  'Repeat the previous explanation',
  'Ask questions from this document',
];

export const VoiceAssistantPage: React.FC = () => {
  const { prefs, isSpeaking, speak, pauseSpeech, resumeSpeech, replaySpeech, announce } = useAccessibility();
  const navigate = useNavigate();

  const [question, setQuestion] = useState('');
  const [mode, setMode] = useState<'module1' | 'rag' | 'offline'>('module1');
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [listening, setListening] = useState(false);
  const [recordingAudio, setRecordingAudio] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  const handleVoiceCommand = (raw: string): boolean => {
    const cmd = raw.toLowerCase().trim();
    if (cmd.includes('read my notes') || cmd.includes('read the next paragraph')) {
      announce('Opening Document Reader.');
      speak('Opening Document Reader.');
      navigate('/reader');
      return true;
    }
    if (cmd.includes('explain this diagram')) {
      announce('Opening Diagram Description.');
      speak('Opening Diagram Description.');
      navigate('/diagrams');
      return true;
    }
    if (cmd.includes('summarize this lecture')) {
      announce('Opening Lecture Summarizer.');
      speak('Opening Lecture Summarizer.');
      navigate('/lectures');
      return true;
    }
    if (cmd.includes('pause speaking')) {
      pauseSpeech();
      announce('Speech paused.');
      return true;
    }
    if (cmd.includes('continue reading') || cmd.includes('resume')) {
      resumeSpeech();
      announce('Speech resumed.');
      return true;
    }
    if (cmd.includes('repeat the previous explanation') || cmd === 'repeat') {
      replaySpeech();
      return true;
    }
    if (cmd.includes('explain this in simple language')) {
      setMode('offline');
      announce('Switched to Offline Simple Language mode.');
      speak('Switched to simple language mode. Please state your topic.');
      return true;
    }
    if (cmd.includes('ask questions from this document')) {
      setMode('rag');
      announce('Switched to Document RAG Knowledge Hub mode.');
      speak('Switched to document question mode. Ask your question.');
      return true;
    }
    return false;
  };

  const askTextQuestion = async (q: string) => {
    if (!q.trim()) return;
    if (handleVoiceCommand(q)) {
      setQuestion('');
      return;
    }
    setError('');
    setLoading(true);
    setMessages((prev) => [...prev, { role: 'user', text: q }]);
    setQuestion('');

    try {
      let spoken = '';
      let details: string[] = [];

      if (mode === 'module1') {
        const res = await apiRootFetch<{
          conversation_id?: string;
          message: {
            content: string;
            citations?: { title: string; domain: string; url: string }[];
            uncertainty_notice?: string | null;
          };
        }>('/chat', {
          method: 'POST',
          body: JSON.stringify({
            conversation_id: conversationId,
            message: q,
            mode: 'auto',
            concise: true,
          }),
        });
        if (res.conversation_id) {
          setConversationId(res.conversation_id);
        }
        const msgText = res.message.content;
        spoken = msgText;
        details = [
          ...(res.message.uncertainty_notice ? [`Note: ${res.message.uncertainty_notice}`] : []),
          ...(res.message.citations || []).map((c, idx) => `[${idx + 1}] ${c.title} (${c.domain})${c.url ? ` — ${c.url}` : ''}`),
        ];
        setMessages((prev) => [...prev, { role: 'assistant', text: msgText, details }]);
      } else if (mode === 'rag') {
        const res = await apiFetch<RAGQueryResponse>('/module3/query', {
          method: 'POST',
          body: JSON.stringify({ question: q }),
        });
        spoken = res.answer;
        details = res.sources.map((s) => `Source: ${s.document} (Page ${s.page})`);
        setMessages((prev) => [...prev, { role: 'assistant', text: res.answer, details }]);
      } else {
        const res = await apiFetch<{ simplified_explanation: string }>('/module4/explain', {
          method: 'POST',
          body: JSON.stringify({ text: q }),
        });
        spoken = res.simplified_explanation;
        setMessages((prev) => [...prev, { role: 'assistant', text: res.simplified_explanation }]);
      }

      if (prefs.auto_speak_answers) speak(spoken, true);
      announce('Answer ready.');
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : 'Failed to process question.';
      setError(msg);
      announce(`Error: ${msg}`);
    } finally {
      setLoading(false);
    }
  };

  const toggleSpeechRecognition = () => {
    const SpeechRec =
      (window as unknown as { SpeechRecognition?: new () => any; webkitSpeechRecognition?: new () => any })
        .SpeechRecognition ||
      (window as unknown as { webkitSpeechRecognition?: new () => any }).webkitSpeechRecognition;

    if (!SpeechRec) {
      setError('Web SpeechRecognition is unavailable in this browser. Use Audio Recording below.');
      return;
    }
    if (listening) {
      setListening(false);
      return;
    }

    const rec = new SpeechRec();
    rec.lang = 'en-US';
    rec.interimResults = false;
    setListening(true);
    announce('Listening for your spoken question.');

    rec.onresult = (event: any) => {
      const transcript = event.results[0][0].transcript;
      setListening(false);
      setQuestion(transcript);
      askTextQuestion(transcript);
    };
    rec.onerror = () => {
      setListening(false);
      setError('Microphone recognition could not capture speech.');
    };
    rec.onend = () => setListening(false);
    rec.start();
  };

  const toggleAudioRecording = async () => {
    if (recordingAudio && mediaRecorderRef.current) {
      mediaRecorderRef.current.stop();
      setRecordingAudio(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];
      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunksRef.current, { type: 'audio/webm' });
        const formData = new FormData();
        formData.append('file', blob, 'voice_question.webm');
        setLoading(true);
        setError('');
        try {
          const res = await apiFetch<Module1AudioResponse>('/module1/audio', { method: 'POST', body: formData });
          setMessages((prev) => [
            ...prev,
            { role: 'user', text: `Spoken: "${res.transcript}"` },
            { role: 'assistant', text: res.answer },
          ]);
          if (prefs.auto_speak_answers) speak(res.answer, true);
        } catch (err) {
          setError(err instanceof ApiError ? err.message : 'Audio transcription failed.');
        } finally {
          setLoading(false);
        }
      };
      mediaRecorderRef.current = recorder;
      recorder.start();
      setRecordingAudio(true);
      announce('Recording audio question. Click again to stop.');
    } catch {
      setError('Microphone permission denied or unavailable.');
    }
  };

  const lastAssistantMsg = [...messages].reverse().find((m) => m.role === 'assistant');
  const statusLabel = listening || recordingAudio ? 'Listening' : loading ? 'Processing' : isSpeaking ? 'Speaking' : 'Ready';

  return (
    <AppLayout title="Voice-First Study Assistant">
      <div className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <Sparkles className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
            <div>
              <h2 className="text-lg font-bold">Conversational Voice Workspace</h2>
              <p className="vm-muted text-sm text-slate-600">Learn by listening. Understand by speaking.</p>
            </div>
            <StatusBadge
              label={statusLabel}
              tone={statusLabel === 'Listening' ? 'rose' : statusLabel === 'Processing' ? 'amber' : statusLabel === 'Speaking' ? 'olive' : 'teal'}
            />
          </div>

          <label className="flex items-center gap-2 text-sm font-semibold">
            <span>AI Mode:</span>
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as 'module1' | 'rag' | 'offline')}
              className="rounded-xl border border-slate-300 px-3 py-2 bg-white"
              aria-label="Select AI assistant mode"
            >
              <option value="module1">Module 1: Multimodal AI</option>
              <option value="rag">Module 3: Grounded RAG</option>
              <option value="offline">Module 4: Offline Simple AI</option>
            </select>
          </label>
        </div>

        {/* Accessible Animated Waveform */}
        <div
          className="flex items-center justify-center gap-1.5 h-14 rounded-2xl bg-[#FAF8F2] border border-slate-200 px-4"
          aria-hidden="true"
        >
          {[0.4, 0.8, 1.0, 0.6, 0.9, 0.5, 0.85, 0.7, 0.45].map((h, idx) => (
            <div
              key={idx}
              className={`w-2 rounded-full transition-all duration-200 ${
                listening || recordingAudio
                  ? 'bg-rose-500 animate-pulse'
                  : isSpeaking
                  ? 'bg-[#0D9488] animate-bounce'
                  : loading
                  ? 'bg-amber-500 animate-pulse'
                  : 'bg-slate-300'
              }`}
              style={{
                height: listening || recordingAudio || isSpeaking ? `${Math.round(h * 40)}px` : '10px',
              }}
            />
          ))}
        </div>

        <div className="flex flex-wrap gap-3">
          <button
            type="button"
            onClick={toggleSpeechRecognition}
            className={`inline-flex items-center gap-2 rounded-xl px-5 py-3 font-bold text-white cursor-pointer ${
              listening ? 'bg-rose-600 hover:bg-rose-700' : 'bg-[#0D9488] hover:bg-[#0F766E]'
            }`}
          >
            {listening ? <MicOff className="h-5 w-5" /> : <Mic className="h-5 w-5" />}
            <span>{listening ? 'Stop Listening' : 'Speak Question'}</span>
          </button>

          <button
            type="button"
            onClick={toggleAudioRecording}
            className={`inline-flex items-center gap-2 rounded-xl border-2 px-5 py-3 font-bold cursor-pointer ${
              recordingAudio ? 'border-rose-600 bg-rose-50 text-rose-700' : 'border-[#0F1E36] hover:bg-slate-100'
            }`}
          >
            <Mic className="h-5 w-5" aria-hidden="true" />
            <span>{recordingAudio ? 'Stop & Send to Whisper' : 'Record Audio (Whisper)'}</span>
          </button>
        </div>

        {/* Quick Voice Command Chips */}
        <div className="space-y-1.5">
          <p className="text-xs font-bold uppercase tracking-wider text-slate-500">Supported Voice Commands</p>
          <div className="flex flex-wrap gap-2">
            {VOICE_COMMANDS.map((cmd) => (
              <button
                key={cmd}
                type="button"
                onClick={() => askTextQuestion(cmd)}
                className="rounded-full border border-slate-300 px-3 py-1 text-xs font-semibold hover:bg-slate-100 cursor-pointer"
              >
                "{cmd}"
              </button>
            ))}
          </div>
        </div>

        {error && (
          <div role="alert" className="rounded-xl border border-rose-300 bg-rose-50 p-3 text-sm text-rose-800 font-medium">
            {error}
          </div>
        )}

        <form
          onSubmit={(e) => {
            e.preventDefault();
            askTextQuestion(question);
          }}
          className="flex gap-3"
        >
          <input
            id="voice-question-input"
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Speak or type a question or voice command..."
            aria-label="Type your study question or voice command"
            className="flex-1 rounded-xl border border-slate-300 px-4 py-3 text-base"
          />
          <button
            type="submit"
            disabled={loading || !question.trim()}
            className="inline-flex items-center gap-2 rounded-xl bg-[#0F1E36] px-5 py-3 font-bold text-white hover:bg-[#1B365D] disabled:opacity-50 cursor-pointer"
          >
            <Send className="h-4 w-4" aria-hidden="true" />
            <span>{loading ? 'Processing...' : 'Ask'}</span>
          </button>
        </form>

        {lastAssistantMsg && <SpeechControls textToRead={lastAssistantMsg.text} label="Speak Latest Answer" />}

        <div className="space-y-4 pt-2" aria-live="polite">
          {messages.map((m, i) => (
            <div
              key={i}
              className={`rounded-2xl p-4 ${
                m.role === 'user' ? 'bg-[#FAF8F2] border border-slate-200 ml-8' : 'bg-teal-50/60 border border-teal-200 mr-8'
              }`}
            >
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-600">
                  {m.role === 'user' ? 'Transcription / You' : 'VoiceMate AI Response'}
                </span>
                {m.role === 'assistant' && (
                  <button
                    type="button"
                    onClick={() => speak(m.text)}
                    className="inline-flex items-center gap-1 text-xs font-semibold text-[#0D9488] hover:underline cursor-pointer"
                  >
                    <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
                    Read
                  </button>
                )}
              </div>
              <p className="text-base leading-relaxed whitespace-pre-wrap">{m.text}</p>
              {m.details && m.details.length > 0 && (
                <ul className="mt-2 list-disc pl-5 text-sm space-y-1">
                  {m.details.map((d, idx) => (
                    <li key={idx}>{d}</li>
                  ))}
                </ul>
              )}
            </div>
          ))}
        </div>
      </div>
    </AppLayout>
  );
};
