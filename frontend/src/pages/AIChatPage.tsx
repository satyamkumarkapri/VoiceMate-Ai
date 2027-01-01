import React, { useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  Check,
  Copy,
  Download,
  Edit3,
  History,
  Mic,
  Paperclip,
  Pin,
  Plus,
  RefreshCw,
  Search,
  Send,
  Square,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  Volume2,
  X,
} from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { StatusBadge } from '../components/ui';
import { useAccessibility } from '../context/AccessibilityContext';
import { API_ROOT, apiRootFetch, getStoredTokens } from '../services/apiClient';

interface Citation {
  index: number;
  title: string;
  url: string;
  domain: string;
  snippet: string;
  source_type: string;
}

interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  citations?: Citation[];
  tools_used?: string[];
  route?: string;
  model_used?: string;
}

interface ModelOption {
  provider: string;
  model_id: string;
  label: string;
  role: string;
  purpose: string;
  configured: boolean;
}

interface ConvSummary {
  id: string;
  title: string;
  pinned: boolean;
  mode: string;
}

export const AIChatPage: React.FC = () => {
  const { prefs, speak, announce } = useAccessibility();
  const [searchParams] = useSearchParams();

  const [conversations, setConversations] = useState<ConvSummary[]>([]);
  const [convSearch, setConvSearch] = useState('');
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState(searchParams.get('q') || '');
  const [mode, setMode] = useState<'auto' | 'general' | 'web' | 'deep_research' | 'documents'>('auto');
  const [selectedModel, setSelectedModel] = useState<string>(() => localStorage.getItem('vm_selected_model') || 'auto');
  const [modelsList, setModelsList] = useState<ModelOption[]>([]);
  const [concise, setConcise] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [editingMsgId, setEditingMsgId] = useState<string | null>(null);
  const [attachedFile, setAttachedFile] = useState<File | null>(null);
  const [feedbackGiven, setFeedbackGiven] = useState<Record<string, 'up' | 'down'>>({});
  const [historyOpen, setHistoryOpen] = useState(false);
  const [error, setError] = useState('');
  const abortRef = useRef<AbortController | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadConversations = async (q = '') => {
    try {
      const res = await apiRootFetch<{ conversations: ConvSummary[] }>(`/conversations?q=${encodeURIComponent(q)}`);
      setConversations(res.conversations || []);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadConversations();
    apiRootFetch<{ models: ModelOption[] }>('/chat/models')
      .then((res) => setModelsList(res.models || []))
      .catch(() => null);
  }, []);

  const openConversation = async (id: string) => {
    try {
      const doc = await apiRootFetch<{ id: string; messages: ChatMessage[] }>(`/conversations/${id}`);
      setActiveConvId(doc.id);
      setMessages(doc.messages || []);
      setHistoryOpen(false);
    } catch {
      setError('Could not load conversation.');
    }
  };

  const startNewChat = () => {
    setActiveConvId(null);
    setMessages([]);
    setEditingMsgId(null);
    setHistoryOpen(false);
    announce('Started a new conversation.');
  };

  const sendMessage = async (textOverride?: string, editId?: string | null) => {
    const text = (textOverride ?? input).trim();
    if (!text || streaming) return;
    setError('');
    setInput('');
    setEditingMsgId(null);

    const tempUserId = `u_${Date.now()}`;
    const tempAsstId = `a_${Date.now()}`;
    setMessages((prev) => [
      ...(editId ? prev.slice(0, prev.findIndex((m) => m.id === editId)) : prev),
      { id: tempUserId, role: 'user', content: text },
      { id: tempAsstId, role: 'assistant', content: '' },
    ]);

    setStreaming(true);
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const { accessToken } = getStoredTokens();
      const res = await fetch(`${API_ROOT}/chat/stream`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(accessToken ? { Authorization: `Bearer ${accessToken}` } : {}),
        },
        credentials: 'include',
        signal: controller.signal,
        body: JSON.stringify({
          conversation_id: activeConvId,
          message: text,
          mode,
          selected_model: selectedModel,
          concise,
          edit_message_id: editId || null,
        }),
      });

      if (!res.ok || !res.body) {
        throw new Error(`Chat request failed (${res.status})`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let finalAnswer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n\n');
        buffer = lines.pop() || '';
        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const payload = JSON.parse(line.slice(6));
          if (payload.type === 'meta' && payload.conversation_id) {
            setActiveConvId(payload.conversation_id);
          } else if (payload.type === 'token') {
            finalAnswer += payload.text;
            setMessages((prev) =>
              prev.map((m) => (m.id === tempAsstId ? { ...m, content: finalAnswer } : m))
            );
          } else if (payload.type === 'done') {
            const finalMsg = payload.message as ChatMessage;
            finalAnswer = finalMsg.content;
            setMessages((prev) =>
              prev.map((m) => (m.id === tempAsstId ? finalMsg : m))
            );
            setActiveConvId(payload.conversation_id);
            loadConversations(convSearch);
            if (prefs.auto_speak_answers) speak(finalAnswer, true);
          }
        }
      }
    } catch (err: unknown) {
      if ((err as { name?: string }).name === 'AbortError') {
        announce('Generation stopped.');
      } else {
        setError('Unable to complete chat response. Please try again.');
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
    }
  };

  const stopGeneration = () => {
    abortRef.current?.abort();
    setStreaming(false);
  };

  const regenerateLast = () => {
    const lastUser = [...messages].reverse().find((m) => m.role === 'user');
    if (lastUser) sendMessage(lastUser.content, lastUser.id);
  };

  const continueGeneration = () => {
    if (!streaming && messages.length > 0) {
      sendMessage('Please continue from where you left off.');
    }
  };

  const sendFeedback = async (msgId: string, rating: 'up' | 'down') => {
    if (!activeConvId) return;
    setFeedbackGiven((prev) => ({ ...prev, [msgId]: rating }));
    try {
      await apiRootFetch('/chat/feedback', {
        method: 'POST',
        body: JSON.stringify({ conversation_id: activeConvId, message_id: msgId, rating }),
      });
    } catch {
      // non-blocking
    }
  };

  const handleAttachmentSubmit = async (questionText: string) => {
    if (!attachedFile) return false;
    const ext = attachedFile.name.split('.').pop()?.toLowerCase() || '';
    const isImage = ['png', 'jpg', 'jpeg', 'webp'].includes(ext);
    const { accessToken } = getStoredTokens();
    setStreaming(true);
    setError('');
    try {
      if (isImage) {
        const fd = new FormData();
        fd.append('file', attachedFile);
        fd.append('message', questionText || 'Describe this image and answer any questions.');
        if (activeConvId) fd.append('conversation_id', activeConvId);
        const res = await fetch(`${API_ROOT}/chat/vision`, {
          method: 'POST',
          headers: accessToken ? { Authorization: `Bearer ${accessToken}` } : {},
          body: fd,
          credentials: 'include',
        });
        if (!res.ok) throw new Error(`Image analysis failed (${res.status})`);
        const data = await res.json();
        setActiveConvId(data.conversation_id);
        setMessages((prev) => [...prev, data.user_message, data.message]);
        if (prefs.auto_speak_answers) speak(data.message.content, true);
      } else {
        const fd = new FormData();
        fd.append('file', attachedFile);
        const upRes = await fetch(`${API_ROOT}/rag/upload`, {
          method: 'POST',
          headers: accessToken ? { Authorization: `Bearer ${accessToken}` } : {},
          body: fd,
          credentials: 'include',
        });
        if (!upRes.ok) throw new Error(`Document upload failed (${upRes.status})`);
        setAttachedFile(null);
        setMode('documents');
        setStreaming(false);
        await sendMessage(questionText || `Summarize ${attachedFile.name}`, null);
        return true;
      }
      setAttachedFile(null);
      setInput('');
      loadConversations(convSearch);
      return true;
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Attachment processing failed.');
      return true;
    } finally {
      setStreaming(false);
    }
  };

  const renameConv = async (id: string, currentTitle: string) => {
    const next = window.prompt('Rename conversation:', currentTitle);
    if (!next?.trim()) return;
    await apiRootFetch(`/conversations/${id}`, { method: 'PATCH', body: JSON.stringify({ title: next.trim() }) });
    loadConversations(convSearch);
  };

  const togglePin = async (c: ConvSummary) => {
    await apiRootFetch(`/conversations/${c.id}`, { method: 'PATCH', body: JSON.stringify({ pinned: !c.pinned }) });
    loadConversations(convSearch);
  };

  const deleteConv = async (id: string) => {
    if (!window.confirm('Delete this conversation?')) return;
    await apiRootFetch(`/conversations/${id}`, { method: 'DELETE' });
    if (activeConvId === id) startNewChat();
    loadConversations(convSearch);
  };

  const exportMarkdown = async () => {
    if (!activeConvId) return;
    const { accessToken } = getStoredTokens();
    const res = await fetch(`${API_ROOT}/conversations/${activeConvId}/export`, {
      headers: accessToken ? { Authorization: `Bearer ${accessToken}` } : {},
      credentials: 'include',
    });
    const text = await res.text();
    const blob = new Blob([text], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `voicemate_chat_${activeConvId.slice(0, 8)}.md`;
    a.click();
  };

  const startVoiceInput = () => {
    const SpeechRec =
      (window as unknown as { SpeechRecognition?: new () => any; webkitSpeechRecognition?: new () => any })
        .SpeechRecognition ||
      (window as unknown as { webkitSpeechRecognition?: new () => any }).webkitSpeechRecognition;
    if (!SpeechRec) return;
    const rec = new SpeechRec();
    rec.lang = 'en-US';
    rec.onresult = (e: any) => {
      const tr = e.results[0][0].transcript;
      setInput(tr);
      sendMessage(tr);
    };
    rec.start();
  };

  return (
    <AppLayout title="AI Chat">
      {historyOpen && (
        <div
          className="fixed inset-0 z-30 bg-slate-900/40 lg:hidden"
          onClick={() => setHistoryOpen(false)}
          aria-hidden="true"
        />
      )}
      <div className="flex flex-col lg:flex-row gap-4 lg:gap-5 items-stretch">
        {/* Conversation History Sidebar (Off-canvas drawer on <lg, compact column on lg+) */}
        <aside
          className={`vm-card ${
            historyOpen ? 'fixed inset-y-0 right-0 z-40 w-80 max-w-[85vw] overflow-y-auto shadow-2xl rounded-none' : 'hidden'
          } lg:block lg:w-64 xl:w-72 lg:shrink-0 lg:rounded-2xl border border-[#E2DDD2] bg-white p-4 shadow-sm space-y-3 h-fit lg:sticky lg:top-20`}
          aria-label="Conversation history"
        >
          <div className="flex items-center justify-between lg:hidden pb-2 border-b border-[#E2DDD2]">
            <span className="font-bold text-sm text-[#0F1E36]">Chat History</span>
            <button
              type="button"
              onClick={() => setHistoryOpen(false)}
              className="rounded-lg p-1.5 hover:bg-[#F1ECE1] cursor-pointer"
              aria-label="Close chat history"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          <button
            type="button"
            onClick={startNewChat}
            className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-[#0F1E36] px-4 py-2.5 text-sm font-bold text-white cursor-pointer min-h-[44px]"
          >
            <Plus className="h-4 w-4" /> New Conversation
          </button>

          <div className="flex items-center gap-2 rounded-xl border border-slate-300 px-2.5 py-1.5">
            <Search className="h-4 w-4 text-slate-400" />
            <input
              type="text"
              value={convSearch}
              onChange={(e) => {
                setConvSearch(e.target.value);
                loadConversations(e.target.value);
              }}
              placeholder="Search chats..."
              aria-label="Search conversations"
              className="w-full text-xs focus:outline-none bg-transparent"
            />
          </div>

          <ul className="space-y-1.5 max-h-96 overflow-y-auto text-xs">
            {conversations.map((c) => (
              <li
                key={c.id}
                className={`rounded-xl border p-2.5 space-y-1 ${
                  activeConvId === c.id ? 'border-[#0D9488] bg-teal-50/40' : 'border-slate-200'
                }`}
              >
                <button
                  type="button"
                  onClick={() => openConversation(c.id)}
                  className="w-full text-left font-semibold truncate cursor-pointer"
                >
                  {c.pinned ? '📌 ' : ''}
                  {c.title}
                </button>
                <div className="flex items-center gap-2 text-slate-500">
                  <button type="button" onClick={() => togglePin(c)} aria-label="Pin conversation" className="hover:text-[#0D9488] cursor-pointer">
                    <Pin className="h-3 w-3" />
                  </button>
                  <button type="button" onClick={() => renameConv(c.id, c.title)} aria-label="Rename conversation" className="hover:text-[#0F1E36] cursor-pointer">
                    <Edit3 className="h-3 w-3" />
                  </button>
                  <button type="button" onClick={() => deleteConv(c.id)} aria-label="Delete conversation" className="hover:text-rose-600 cursor-pointer ml-auto">
                    <Trash2 className="h-3 w-3" />
                  </button>
                </div>
              </li>
            ))}
          </ul>
        </aside>

        {/* Chat Workspace */}
        <section className="flex-1 min-w-0 vm-card rounded-2xl border border-[#E2DDD2] bg-white p-3 sm:p-5 shadow-sm flex flex-col gap-4 min-h-[calc(100vh-12rem)]">
          <div className="flex flex-col gap-2.5 border-b border-[#E2DDD2] pb-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap gap-1.5">
                {[
                  { id: 'auto', label: 'Smart Route' },
                  { id: 'general', label: 'General AI' },
                  { id: 'web', label: 'Web Research' },
                  { id: 'deep_research', label: 'Deep Research' },
                  { id: 'documents', label: 'Documents Only' },
                ].map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setMode(m.id as typeof mode)}
                    className={`rounded-xl px-2.5 sm:px-3 py-1.5 text-xs font-bold cursor-pointer min-h-[34px] ${
                      mode === m.id ? 'bg-[#0D9488] text-white' : 'bg-[#FAF8F2] border border-[#E2DDD2]'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() => setHistoryOpen(true)}
                className="lg:hidden inline-flex items-center gap-1.5 rounded-xl border border-[#E2DDD2] bg-[#FAF8F2] px-3 py-1.5 text-xs font-bold text-[#0F1E36] cursor-pointer min-h-[34px]"
                aria-label="Open conversation history"
              >
                <History className="h-3.5 w-3.5" /> History
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <label htmlFor="chat-model-select" className="sr-only">Select AI Model</label>
              <select
                id="chat-model-select"
                value={selectedModel}
                onChange={(e) => {
                  setSelectedModel(e.target.value);
                  localStorage.setItem('vm_selected_model', e.target.value);
                }}
                aria-label="AI Model Selector"
                className="w-full sm:w-auto sm:max-w-xs rounded-xl border border-slate-300 bg-[#FAF8F2] px-3 py-1.5 text-xs font-semibold text-[#0F1E36] min-h-[36px]"
              >
                <option value="auto">Model: Auto (Smart Routing)</option>
                {modelsList.map((m) => (
                  <option key={`${m.provider}:${m.model_id}`} value={`${m.provider}:${m.model_id}`} disabled={!m.configured}>
                    [{m.provider.toUpperCase()}] {m.label}{m.configured ? '' : ' (Not configured)'}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={() => setConcise((v) => !v)}
                className="rounded-xl border border-slate-300 px-3 py-1.5 text-xs font-semibold cursor-pointer"
              >
                Style: {concise ? 'Concise' : 'Detailed'}
              </button>
              {activeConvId && (
                <button type="button" onClick={exportMarkdown} className="inline-flex items-center gap-1 rounded-xl border border-slate-300 px-3 py-1.5 text-xs font-semibold cursor-pointer">
                  <Download className="h-3.5 w-3.5" /> Export
                </button>
              )}
            </div>
          </div>

          {error && <div role="alert" className="rounded-xl bg-rose-50 border border-rose-200 p-3 text-sm text-rose-800">{error}</div>}

          {/* Messages */}
          <div className="flex-1 space-y-4 overflow-y-auto pr-0.5 max-w-4xl mx-auto w-full" aria-live="polite">
            {messages.length === 0 && (
              <div className="text-center py-12 sm:py-16 space-y-2 text-slate-500 px-2">
                <p className="text-lg font-bold text-[#0F1E36]">Ask anything. Research deeply.</p>
                <p className="text-sm">Switch modes above or just type — VoiceMate automatically routes math, documents, web search, and general questions.</p>
              </div>
            )}

            {messages.map((m) => (
              <div
                key={m.id}
                className={`rounded-2xl p-3.5 sm:p-4 space-y-2 break-words overflow-hidden ${
                  m.role === 'user' ? 'bg-[#FAF8F2] border border-[#E2DDD2] ml-0 sm:ml-10' : 'bg-white border border-[#E2DDD2] mr-0 sm:mr-4 shadow-sm'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
                      {m.role === 'user' ? 'You' : 'VoiceMate AI'}
                    </span>
                    {m.route && <StatusBadge label={m.route} tone="teal" />}
                  </div>

                  <div className="flex items-center gap-2 text-xs">
                    {m.role === 'user' && (
                      <button
                        type="button"
                        onClick={() => {
                          setEditingMsgId(m.id);
                          setInput(m.content);
                        }}
                        className="inline-flex items-center gap-1 text-slate-500 hover:text-[#0F1E36] cursor-pointer"
                      >
                        <Edit3 className="h-3.5 w-3.5" /> Edit
                      </button>
                    )}
                    {m.role === 'assistant' && m.content && (
                      <>
                        <button type="button" onClick={() => speak(m.content, true)} className="inline-flex items-center gap-1 text-[#0D9488] font-semibold cursor-pointer">
                          <Volume2 className="h-3.5 w-3.5" /> Speak
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            navigator.clipboard.writeText(m.content);
                            setCopiedId(m.id);
                            setTimeout(() => setCopiedId(null), 1500);
                          }}
                          className="inline-flex items-center gap-1 text-slate-600 cursor-pointer"
                        >
                          {copiedId === m.id ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
                          {copiedId === m.id ? 'Copied' : 'Copy'}
                        </button>
                        <button
                          type="button"
                          aria-label="Helpful answer"
                          onClick={() => sendFeedback(m.id, 'up')}
                          className={`p-1 rounded cursor-pointer ${feedbackGiven[m.id] === 'up' ? 'text-emerald-700' : 'text-slate-400 hover:text-slate-700'}`}
                        >
                          <ThumbsUp className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          aria-label="Unhelpful answer"
                          onClick={() => sendFeedback(m.id, 'down')}
                          className={`p-1 rounded cursor-pointer ${feedbackGiven[m.id] === 'down' ? 'text-rose-700' : 'text-slate-400 hover:text-slate-700'}`}
                        >
                          <ThumbsDown className="h-3.5 w-3.5" />
                        </button>
                      </>
                    )}
                  </div>
                </div>

                <div className="prose prose-sm max-w-none leading-relaxed overflow-x-auto">
                  <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content || '...'}</ReactMarkdown>
                </div>

                {m.citations && m.citations.length > 0 && (
                  <div className="border-t border-slate-100 pt-2 space-y-1">
                    <p className="text-xs font-bold text-slate-500">Sources</p>
                    <div className="flex flex-wrap gap-2">
                      {m.citations.map((c) =>
                        c.url ? (
                          <a
                            key={c.index}
                            href={c.url}
                            target="_blank"
                            rel="noreferrer"
                            className="rounded-lg border border-slate-200 bg-[#FAF8F2] px-2.5 py-1 text-xs font-medium text-[#0D9488] hover:underline"
                          >
                            [{c.index}] {c.title} ({c.domain})
                          </a>
                        ) : (
                          <span key={c.index} className="rounded-lg border border-slate-200 bg-[#FAF8F2] px-2.5 py-1 text-xs font-medium">
                            [{c.index}] {c.title}
                          </span>
                        )
                      )}
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>

          {/* Attachment preview & Input Bar */}
          {attachedFile && (
            <div className="flex items-center justify-between rounded-xl border border-teal-200 bg-teal-50 px-3 py-1.5 text-xs text-teal-900">
              <span>Attached: <strong>{attachedFile.name}</strong></span>
              <button type="button" onClick={() => setAttachedFile(null)} className="text-rose-700 font-semibold cursor-pointer">
                Remove
              </button>
            </div>
          )}
          <form
            onSubmit={async (e) => {
              e.preventDefault();
              if (attachedFile) {
                await handleAttachmentSubmit(input.trim());
              } else {
                sendMessage(undefined, editingMsgId);
              }
            }}
            className="max-w-4xl mx-auto w-full flex flex-wrap sm:flex-nowrap items-end gap-2 border-t border-[#E2DDD2] pt-3 pb-[env(safe-area-inset-bottom)]"
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.docx,.txt,.csv,.json,.png,.jpg,.jpeg,.webp"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) setAttachedFile(f);
              }}
            />
            <div className="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                aria-label="Attach file or image"
                className="rounded-xl border border-slate-300 p-2.5 hover:bg-slate-100 cursor-pointer min-h-[44px] min-w-[44px] flex items-center justify-center"
              >
                <Paperclip className="h-5 w-5 text-slate-600" />
              </button>
              <button type="button" onClick={startVoiceInput} aria-label="Voice input" className="rounded-xl border border-slate-300 p-2.5 hover:bg-slate-100 cursor-pointer min-h-[44px] min-w-[44px] flex items-center justify-center">
                <Mic className="h-5 w-5 text-[#0D9488]" />
              </button>
            </div>
            <textarea
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  if (attachedFile) {
                    handleAttachmentSubmit(input.trim());
                  } else {
                    sendMessage(undefined, editingMsgId);
                  }
                }
              }}
              placeholder={editingMsgId ? 'Edit your previous message...' : 'Message VoiceMate AI...'}
              aria-label="Chat message input"
              className="flex-1 min-w-[160px] resize-none rounded-xl border border-slate-300 px-3.5 py-2.5 text-base min-h-[44px] max-h-36"
            />
            <div className="flex items-center gap-1.5 shrink-0 ml-auto">
              {streaming ? (
                <button type="button" onClick={stopGeneration} className="inline-flex items-center gap-1.5 rounded-xl bg-rose-600 px-4 py-2.5 text-sm font-bold text-white cursor-pointer min-h-[44px]">
                  <Square className="h-4 w-4" /> Stop
                </button>
              ) : (
                <>
                  {messages.length >= 2 && (
                    <>
                      <button type="button" onClick={continueGeneration} className="rounded-xl border border-slate-300 px-3 py-2 text-xs font-semibold hover:bg-slate-100 cursor-pointer min-h-[44px]">
                        Continue
                      </button>
                      <button type="button" onClick={regenerateLast} aria-label="Regenerate response" className="rounded-xl border border-slate-300 p-2.5 hover:bg-slate-100 cursor-pointer min-h-[44px] min-w-[44px] flex items-center justify-center">
                        <RefreshCw className="h-4 w-4" />
                      </button>
                    </>
                  )}
                  <button type="submit" disabled={!input.trim() && !attachedFile} className="inline-flex items-center gap-1.5 rounded-xl bg-[#0F1E36] px-4 sm:px-5 py-2.5 text-sm font-bold text-white disabled:opacity-50 cursor-pointer min-h-[44px]">
                    <Send className="h-4 w-4" /> Send
                  </button>
                </>
              )}
            </div>
          </form>
        </section>
      </div>
    </AppLayout>
  );
};
