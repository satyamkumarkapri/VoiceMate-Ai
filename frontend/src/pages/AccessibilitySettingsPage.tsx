import React, { useState } from 'react';
import { Accessibility, Save, Volume2 } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { useAccessibility } from '../context/AccessibilityContext';
import { apiFetch } from '../services/apiClient';

export const AccessibilitySettingsPage: React.FC = () => {
  const { prefs, updatePrefs, availableVoices, speak, announce } = useAccessibility();
  const [savedMsg, setSavedMsg] = useState('');

  const persistToProfile = async () => {
    try {
      await apiFetch('/auth/profile', {
        method: 'PUT',
        body: JSON.stringify({ accessibility: prefs }),
      });
      setSavedMsg('Accessibility preferences saved to your profile.');
      announce('Accessibility preferences saved.');
    } catch {
      setSavedMsg('Saved locally in browser.');
    }
  };

  return (
    <AppLayout title="Accessibility Settings">
      <div className="vm-card max-w-2xl rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-6">
        <h2 className="text-lg font-bold flex items-center gap-2">
          <Accessibility className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
          Visual, Audio & Keyboard Preferences
        </h2>

        {savedMsg && (
          <div role="status" className="rounded-xl bg-emerald-50 border border-emerald-200 p-3 text-sm text-emerald-800">
            {savedMsg}
          </div>
        )}

        <div className="space-y-4">
          <div>
            <label htmlFor="a11y-font-size" className="block text-sm font-semibold mb-1">
              Text Size
            </label>
            <select
              id="a11y-font-size"
              value={prefs.font_size}
              onChange={(e) => updatePrefs({ font_size: e.target.value as 'normal' | 'large' | 'xlarge' })}
              className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 bg-white"
            >
              <option value="normal">Normal (16px)</option>
              <option value="large">Large (18px - Recommended)</option>
              <option value="xlarge">Extra Large (21px)</option>
            </select>
          </div>

          <div>
            <label htmlFor="a11y-theme" className="block text-sm font-semibold mb-1">
              Color Theme
            </label>
            <select
              id="a11y-theme"
              value={prefs.theme || 'light'}
              onChange={(e) => updatePrefs({ theme: e.target.value as 'light' | 'dark' })}
              className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 bg-white"
            >
              <option value="light">Cream & Navy Light Theme (Default)</option>
              <option value="dark">Accessible Dark Theme</option>
            </select>
          </div>

          <label className="flex items-center gap-3 text-sm font-semibold">
            <input
              type="checkbox"
              checked={Boolean(prefs.reduced_motion)}
              onChange={(e) => updatePrefs({ reduced_motion: e.target.checked })}
              className="h-4 w-4 accent-[#0D9488]"
            />
            Reduced Motion (Disable animations & transitions)
          </label>

          <label className="flex items-center gap-3 text-sm font-semibold">
            <input
              type="checkbox"
              checked={prefs.high_contrast}
              onChange={(e) => updatePrefs({ high_contrast: e.target.checked })}
              className="h-4 w-4 accent-[#0D9488]"
            />
            High Contrast Mode (Black background, white text, bright focus rings)
          </label>

          <label className="flex items-center gap-3 text-sm font-semibold">
            <input
              type="checkbox"
              checked={prefs.tts_enabled}
              onChange={(e) => updatePrefs({ tts_enabled: e.target.checked })}
              className="h-4 w-4 accent-[#0D9488]"
            />
            Enable Text-to-Speech (TTS)
          </label>

          <label className="flex items-center gap-3 text-sm font-semibold">
            <input
              type="checkbox"
              checked={prefs.auto_speak_answers}
              onChange={(e) => updatePrefs({ auto_speak_answers: e.target.checked })}
              className="h-4 w-4 accent-[#0D9488]"
            />
            Automatically speak AI answers aloud
          </label>

          <div>
            <label htmlFor="a11y-rate" className="block text-sm font-semibold mb-1">
              Speech Playback Speed: {prefs.speech_rate.toFixed(1)}x
            </label>
            <input
              id="a11y-rate"
              type="range"
              min="0.5"
              max="2.0"
              step="0.1"
              value={prefs.speech_rate}
              onChange={(e) => updatePrefs({ speech_rate: parseFloat(e.target.value) })}
              className="w-full accent-[#0D9488]"
            />
          </div>

          <div>
            <label htmlFor="a11y-voice" className="block text-sm font-semibold mb-1">
              Preferred Speech Voice ({availableVoices.length} available)
            </label>
            <select
              id="a11y-voice"
              value={prefs.preferred_voice}
              onChange={(e) => updatePrefs({ preferred_voice: e.target.value })}
              className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 bg-white"
            >
              <option value="">System Default</option>
              {availableVoices.map((v) => (
                <option key={v.name} value={v.name}>
                  {v.name} ({v.lang})
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="rounded-xl bg-[#FAF8F2] border border-slate-200 p-4 text-sm space-y-1">
          <p className="font-bold">Keyboard Shortcuts</p>
          <p><code>Alt + S</code> — Stop speech immediately</p>
          <p><code>Alt + R</code> — Replay last spoken explanation</p>
          <p><code>Tab / Shift+Tab</code> — Navigate all controls with visible focus rings</p>
        </div>

        <div className="flex flex-wrap gap-3">
          <button
            type="button"
            onClick={() => speak('This is a sample of your VoiceMate AI speech settings.')}
            className="inline-flex items-center gap-2 rounded-xl border border-slate-300 px-4 py-2.5 font-semibold cursor-pointer"
          >
            <Volume2 className="h-4 w-4" /> Test Voice
          </button>
          <button
            type="button"
            onClick={persistToProfile}
            className="inline-flex items-center gap-2 rounded-xl bg-[#0F1E36] px-5 py-2.5 font-bold text-white cursor-pointer"
          >
            <Save className="h-4 w-4" /> Save Preferences
          </button>
        </div>
      </div>
    </AppLayout>
  );
};
