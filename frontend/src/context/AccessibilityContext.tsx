import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import {
  chunkSpeechText,
  detectTextLanguage,
  selectVoiceForLanguage,
} from '../services/speech/speechService';
import { AccessibilityPreferences } from '../types/api';

interface AccessibilityContextValue {
  prefs: AccessibilityPreferences;
  updatePrefs: (partial: Partial<AccessibilityPreferences>) => void;
  availableVoices: SpeechSynthesisVoice[];
  isSpeaking: boolean;
  isPaused: boolean;
  lastSpokenText: string;
  speak: (text: string, interrupt?: boolean) => void;
  pauseSpeech: () => void;
  resumeSpeech: () => void;
  stopSpeech: () => void;
  replaySpeech: () => void;
  announce: (message: string) => void;
  announcement: string;
}

const DEFAULT_PREFS: AccessibilityPreferences = {
  font_size: 'large',
  high_contrast: false,
  theme: 'light',
  reduced_motion: false,
  tts_enabled: true,
  speech_rate: 1.0,
  preferred_voice: '',
  keyboard_hints: true,
  auto_speak_answers: true,
};

const AccessibilityContext = createContext<AccessibilityContextValue | null>(null);

export const AccessibilityProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [prefs, setPrefs] = useState<AccessibilityPreferences>(() => {
    try {
      const saved = localStorage.getItem('vm_a11y_prefs');
      return saved ? { ...DEFAULT_PREFS, ...JSON.parse(saved) } : DEFAULT_PREFS;
    } catch {
      return DEFAULT_PREFS;
    }
  });
  const [availableVoices, setAvailableVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [isPaused, setIsPaused] = useState(false);
  const [lastSpokenText, setLastSpokenText] = useState('');
  const [announcement, setAnnouncement] = useState('');
  const lastTextRef = useRef('');

  useEffect(() => {
    localStorage.setItem('vm_a11y_prefs', JSON.stringify(prefs));
    const html = document.documentElement;
    html.classList.remove('font-normal', 'font-large', 'font-xlarge');
    html.classList.add(`font-${prefs.font_size}`);
    if (prefs.high_contrast) {
      html.classList.add('high-contrast');
    } else {
      html.classList.remove('high-contrast');
    }
    if (prefs.theme === 'dark' && !prefs.high_contrast) {
      html.classList.add('dark-theme');
    } else {
      html.classList.remove('dark-theme');
    }
    if (prefs.reduced_motion) {
      html.classList.add('reduced-motion');
    } else {
      html.classList.remove('reduced-motion');
    }
  }, [prefs]);

  useEffect(() => {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    const loadVoices = () => {
      const v = window.speechSynthesis.getVoices();
      setAvailableVoices(v);
    };
    loadVoices();
    window.speechSynthesis.onvoiceschanged = loadVoices;
  }, []);

  const updatePrefs = useCallback((partial: Partial<AccessibilityPreferences>) => {
    setPrefs((prev) => ({ ...prev, ...partial }));
  }, []);

  const announce = useCallback((message: string) => {
    setAnnouncement('');
    setTimeout(() => setAnnouncement(message), 30);
  }, []);

  const speak = useCallback(
    (text: string, interrupt = true) => {
      if (!prefs.tts_enabled || !text.trim()) return;
      if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
      if (interrupt) {
        window.speechSynthesis.cancel();
      }
      lastTextRef.current = text;
      setLastSpokenText(text);
      const lang = detectTextLanguage(text);
      const { voice, fallbackNotice } = selectVoiceForLanguage(availableVoices, lang, prefs.preferred_voice);
      if (fallbackNotice) announce(fallbackNotice);

      const chunks = chunkSpeechText(text, 220);
      if (!chunks.length) return;

      const speakChunk = (idx: number) => {
        if (idx >= chunks.length) {
          setIsSpeaking(false);
          setIsPaused(false);
          return;
        }
        const utterance = new SpeechSynthesisUtterance(chunks[idx]);
        utterance.rate = prefs.speech_rate;
        utterance.lang = voice?.lang || (lang === 'hi' ? 'hi-IN' : lang === 'te' ? 'te-IN' : 'en-US');
        if (voice) utterance.voice = voice;
        utterance.onstart = () => {
          setIsSpeaking(true);
          setIsPaused(false);
        };
        utterance.onend = () => speakChunk(idx + 1);
        utterance.onerror = () => {
          setIsSpeaking(false);
          setIsPaused(false);
        };
        window.speechSynthesis.speak(utterance);
      };
      speakChunk(0);
    },
    [prefs.tts_enabled, prefs.speech_rate, prefs.preferred_voice, availableVoices, announce]
  );

  const pauseSpeech = useCallback(() => {
    if ('speechSynthesis' in window && window.speechSynthesis.speaking) {
      window.speechSynthesis.pause();
      setIsPaused(true);
    }
  }, []);

  const resumeSpeech = useCallback(() => {
    if ('speechSynthesis' in window && window.speechSynthesis.paused) {
      window.speechSynthesis.resume();
      setIsPaused(false);
    }
  }, []);

  const stopSpeech = useCallback(() => {
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
      setIsSpeaking(false);
      setIsPaused(false);
    }
  }, []);

  const replaySpeech = useCallback(() => {
    if (lastTextRef.current) {
      speak(lastTextRef.current, true);
    }
  }, [speak]);

  // Global keyboard shortcuts: Alt+S (stop/pause), Alt+R (replay)
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (e.altKey && e.key.toLowerCase() === 's') {
        e.preventDefault();
        stopSpeech();
        announce('Speech stopped.');
      } else if (e.altKey && e.key.toLowerCase() === 'r') {
        e.preventDefault();
        replaySpeech();
      }
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, [stopSpeech, replaySpeech, announce]);

  return (
    <AccessibilityContext.Provider
      value={{
        prefs,
        updatePrefs,
        availableVoices,
        isSpeaking,
        isPaused,
        lastSpokenText,
        speak,
        pauseSpeech,
        resumeSpeech,
        stopSpeech,
        replaySpeech,
        announce,
        announcement,
      }}
    >
      <div className="sr-only" aria-live="polite" aria-atomic="true">
        {announcement}
      </div>
      {children}
    </AccessibilityContext.Provider>
  );
};

export function useAccessibility() {
  const ctx = useContext(AccessibilityContext);
  if (!ctx) throw new Error('useAccessibility must be used inside AccessibilityProvider');
  return ctx;
}
