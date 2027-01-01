import { useCallback, useRef, useState } from 'react';
import { useAccessibility } from '../context/AccessibilityContext';
import {
  extractReadablePageSections,
  ReadableSection,
  selectVoiceForLanguage,
} from '../services/speech/speechService';

export function useReadAloud() {
  const { prefs, availableVoices, speak, pauseSpeech, resumeSpeech, stopSpeech, isSpeaking, isPaused, announce } =
    useAccessibility();
  const [sections, setSections] = useState<ReadableSection[]>([]);
  const [sectionIdx, setSectionIdx] = useState(0);
  const [notice, setNotice] = useState<string | null>(null);
  const activeRef = useRef(false);

  const speakSectionAt = useCallback(
    (list: ReadableSection[], idx: number) => {
      if (!list[idx]) {
        activeRef.current = false;
        return;
      }
      setSectionIdx(idx);
      const sec = list[idx];
      const { fallbackNotice } = selectVoiceForLanguage(availableVoices, sec.lang, prefs.preferred_voice);
      setNotice(fallbackNotice);
      announce(`Reading ${sec.label}`);
      speak(sec.text, true);
    },
    [availableVoices, prefs.preferred_voice, speak, announce]
  );

  const readPage = useCallback(() => {
    const extracted = extractReadablePageSections('#main-content');
    if (!extracted.length) {
      announce('No readable content found on this page.');
      return;
    }
    setSections(extracted);
    activeRef.current = true;
    speakSectionAt(extracted, 0);
  }, [speakSectionAt, announce]);

  const nextSection = useCallback(() => {
    if (sections.length === 0) return;
    const next = Math.min(sections.length - 1, sectionIdx + 1);
    speakSectionAt(sections, next);
  }, [sections, sectionIdx, speakSectionAt]);

  const prevSection = useCallback(() => {
    if (sections.length === 0) return;
    const prev = Math.max(0, sectionIdx - 1);
    speakSectionAt(sections, prev);
  }, [sections, sectionIdx, speakSectionAt]);

  const stopAll = useCallback(() => {
    activeRef.current = false;
    stopSpeech();
    setNotice(null);
  }, [stopSpeech]);

  return {
    readPage,
    nextSection,
    prevSection,
    stopAll,
    pauseSpeech,
    resumeSpeech,
    isSpeaking,
    isPaused,
    sections,
    sectionIdx,
    currentSection: sections[sectionIdx] || null,
    notice,
  };
}
