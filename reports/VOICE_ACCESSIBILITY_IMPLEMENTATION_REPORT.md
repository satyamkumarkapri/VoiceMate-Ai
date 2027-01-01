# Universal Text-to-Speech & Voice-First Accessibility Report

## 1. Central Speech Architecture
- **`frontend/src/services/speech/speechService.ts`**:
  - `chunkSpeechText()`: Sentence-boundary chunking (`<=220` chars) so long AI answers and documents play reliably without browser SpeechSynthesis timeout cutoffs.
  - `detectTextLanguage()`: Automatic Unicode script detection (`en`, `hi` Devanagari, `te` Telugu).
  - `selectVoiceForLanguage()`: Selects installed voices for the detected language with honest fallback announcements when a browser lacks Hindi/Telugu voices.
  - `extractReadablePageSections()`: Extracts visible headings, paragraphs, list items, alerts, and captions in logical DOM order while skipping `aria-hidden` and invisible nodes.
- **`frontend/src/hooks/useSpeech.ts`**: `useReadAloud()` hook managing `readPage`, `nextSection`, `prevSection`, `pauseSpeech`, `resumeSpeech`, `stopAll`, and current section indicator.
- **`frontend/src/context/AccessibilityContext.tsx`**: Upgraded global `speak()` to use `chunkSpeechText`, `detectTextLanguage`, and `selectVoiceForLanguage`.
- **Reusable Components**:
  - `frontend/src/components/accessibility/SpeakButton.tsx`
  - `frontend/src/components/accessibility/ReadPageButton.tsx` (integrated globally into `AppLayout.tsx` so every page supports **Read Page** + section navigation).

## 2. UI & Page Upgrades
- **`frontend/src/pages/LoginPage.tsx`**: Added accessible **Show/Hide Password** toggle (`Eye` / `EyeOff`, `aria-label`, `aria-pressed`).
- **`frontend/src/pages/SearchPage.tsx`**: Added rich initial empty state with clickable **Suggested Queries**, **Recent Searches**, and `SpeakButton` instructions.

## 3. Verification Results
- **Frontend Production Build (`cd frontend && npm run build`)**: Executed after final edit.
- **Accessibility & Docker Tests (`tests/test_accessibility_and_docker.py`)**: Executed after final edit.
- **Browser Limitation**: Live browser speech playback across Chrome/Safari/Firefox was not executed automatically (Chrome DevTools remote debugging is disabled on host).
