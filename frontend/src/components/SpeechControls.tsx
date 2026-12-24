import React from 'react';
import { Pause, Play, RotateCcw, Square, Volume2 } from 'lucide-react';
import { useAccessibility } from '../context/AccessibilityContext';

interface SpeechControlsProps {
  textToRead?: string;
  label?: string;
  compact?: boolean;
}

export const SpeechControls: React.FC<SpeechControlsProps> = ({
  textToRead,
  label = 'Read aloud',
  compact = false,
}) => {
  const { prefs, updatePrefs, isSpeaking, isPaused, speak, pauseSpeech, resumeSpeech, stopSpeech, replaySpeech } =
    useAccessibility();

  return (
    <div
      className={`vm-card flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-white ${
        compact ? 'px-3 py-2' : 'px-4 py-3 shadow-sm'
      }`}
      role="region"
      aria-label="Audio playback controls"
    >
      <Volume2 className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />

      {textToRead && (
        <button
          type="button"
          onClick={() => speak(textToRead, true)}
          className="inline-flex items-center gap-1.5 rounded-lg bg-[#0F1E36] px-3 py-1.5 text-sm font-semibold text-white hover:bg-[#1B365D] transition-colors cursor-pointer"
          aria-label={label}
        >
          <Play className="h-4 w-4" aria-hidden="true" />
          <span>{label}</span>
        </button>
      )}

      {isSpeaking && !isPaused && (
        <button
          type="button"
          onClick={pauseSpeech}
          className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-3 py-1.5 text-sm font-medium hover:bg-slate-100 cursor-pointer"
          aria-label="Pause speech"
        >
          <Pause className="h-4 w-4" aria-hidden="true" />
          <span>Pause</span>
        </button>
      )}

      {isPaused && (
        <button
          type="button"
          onClick={resumeSpeech}
          className="inline-flex items-center gap-1 rounded-lg bg-[#0D9488] px-3 py-1.5 text-sm font-medium text-white hover:bg-[#0F766E] cursor-pointer"
          aria-label="Resume speech"
        >
          <Play className="h-4 w-4" aria-hidden="true" />
          <span>Resume</span>
        </button>
      )}

      {(isSpeaking || isPaused) && (
        <button
          type="button"
          onClick={stopSpeech}
          className="inline-flex items-center gap-1 rounded-lg border border-rose-300 px-3 py-1.5 text-sm font-medium text-rose-700 hover:bg-rose-50 cursor-pointer"
          aria-label="Stop speech (Alt+S)"
        >
          <Square className="h-4 w-4" aria-hidden="true" />
          <span>Stop</span>
        </button>
      )}

      <button
        type="button"
        onClick={replaySpeech}
        className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-3 py-1.5 text-sm font-medium hover:bg-slate-100 cursor-pointer"
        aria-label="Replay last spoken text (Alt+R)"
        title="Replay (Alt+R)"
      >
        <RotateCcw className="h-4 w-4" aria-hidden="true" />
        <span>Replay</span>
      </button>

      <label className="ml-auto flex items-center gap-2 text-sm font-medium">
        <span>Speed: {prefs.speech_rate.toFixed(1)}x</span>
        <input
          type="range"
          min="0.5"
          max="2.0"
          step="0.1"
          value={prefs.speech_rate}
          onChange={(e) => updatePrefs({ speech_rate: parseFloat(e.target.value) })}
          aria-label="Speech playback speed"
          className="w-24 accent-[#0D9488]"
        />
      </label>
    </div>
  );
};
