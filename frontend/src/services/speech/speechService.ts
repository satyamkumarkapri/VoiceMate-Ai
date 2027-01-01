/**
 * Central Speech Service: chunking, language detection (en/hi/te),
 * voice selection with honest fallback, and DOM Read-Page section extraction.
 */

export interface ReadableSection {
  id: string;
  label: string;
  text: string;
  lang: 'en' | 'hi' | 'te';
}

export const SPEED_PRESETS = [0.75, 1.0, 1.25, 1.5, 2.0] as const;

export function detectTextLanguage(text: string): 'en' | 'hi' | 'te' {
  if (/[\u0900-\u097F]/.test(text)) return 'hi';
  if (/[\u0C00-\u0C7F]/.test(text)) return 'te';
  return 'en';
}

export function selectVoiceForLanguage(
  voices: SpeechSynthesisVoice[],
  lang: 'en' | 'hi' | 'te',
  preferredVoice?: string
): { voice: SpeechSynthesisVoice | null; fallbackNotice: string | null } {
  if (!voices.length) return { voice: null, fallbackNotice: null };

  if (preferredVoice && lang === 'en') {
    const exactPref = voices.find((v) => v.name === preferredVoice);
    if (exactPref) return { voice: exactPref, fallbackNotice: null };
  }

  const prefixMap: Record<'en' | 'hi' | 'te', string[]> = {
    en: ['en-US', 'en-GB', 'en-IN', 'en'],
    hi: ['hi-IN', 'hi'],
    te: ['te-IN', 'te'],
  };

  for (const prefix of prefixMap[lang]) {
    const match = voices.find((v) => v.lang.toLowerCase().startsWith(prefix.toLowerCase()));
    if (match) return { voice: match, fallbackNotice: null };
  }

  const enFallback = voices.find((v) => v.lang.toLowerCase().startsWith('en')) || voices[0];
  if (lang !== 'en') {
    return {
      voice: enFallback,
      fallbackNotice: `No ${lang === 'hi' ? 'Hindi' : 'Telugu'} voice installed in this browser; using ${enFallback.name} fallback.`,
    };
  }
  return { voice: enFallback, fallbackNotice: null };
}

export function formatTextForSpeech(rawText: string): string {
  if (!rawText) return '';
  let text = rawText;
  // Replace fenced code blocks with a spoken notice rather than reading syntax aloud
  text = text.replace(/```([a-zA-Z0-9_-]*)\n[\s\S]*?```/g, (_m, lang) =>
    lang ? ` ${lang} code example shown on screen. ` : ' Code example shown on screen. '
  );
  // Strip inline code backticks while keeping the identifier
  text = text.replace(/`([^`]+)`/g, '$1');
  // Convert markdown links [label](url) -> label
  text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, '$1');
  // Remove numeric citation brackets [1], [2] for smoother audio
  text = text.replace(/\[\d+\]/g, '');
  // Turn markdown headings into natural spoken pauses
  text = text.replace(/^#{1,6}\s+(.+)$/gm, '$1.');
  // Convert markdown table dividers and pipes into commas/spaces
  text = text.replace(/^\|?[\s:-]+\|[\s|:-]*$/gm, '');
  text = text.replace(/\|/g, ', ');
  // Strip bold/italic/strikethrough/blockquote markers and list bullets
  text = text.replace(/[*_~]+/g, '');
  text = text.replace(/^\s*[-+•>]\s+/gm, '');
  text = text.replace(/^\s*(\d+)\.\s+/gm, 'Step $1: ');
  // Normalize whitespace
  return text.replace(/\s+/g, ' ').trim();
}

export function chunkSpeechText(text: string, maxLen = 220): string[] {
  const clean = formatTextForSpeech(text);
  if (!clean) return [];
  if (clean.length <= maxLen) return [clean];

  const sentences = clean.split(/(?<=[.!?।])\s+/);
  const chunks: string[] = [];
  let buf = '';

  for (const s of sentences) {
    if ((buf + ' ' + s).trim().length <= maxLen) {
      buf = (buf + ' ' + s).trim();
    } else {
      if (buf) chunks.push(buf);
      if (s.length <= maxLen) {
        buf = s;
      } else {
        for (let i = 0; i < s.length; i += maxLen) {
          chunks.push(s.slice(i, i + maxLen));
        }
        buf = '';
      }
    }
  }
  if (buf) chunks.push(buf);
  return chunks;
}

export function extractReadablePageSections(rootSelector = '#main-content'): ReadableSection[] {
  if (typeof document === 'undefined') return [];
  const root = document.querySelector(rootSelector);
  if (!root) return [];

  const nodes = root.querySelectorAll('h1, h2, h3, p, li, [role="alert"], caption');
  const seen = new Set<string>();
  const sections: ReadableSection[] = [];

  nodes.forEach((el, idx) => {
    const htmlEl = el as HTMLElement;
    if (htmlEl.closest('[aria-hidden="true"]') || htmlEl.offsetParent === null) return;
    const raw = (htmlEl.innerText || htmlEl.textContent || '').replace(/\s+/g, ' ').trim();
    if (raw.length < 4 || seen.has(raw)) return;
    seen.add(raw);
    const tag = el.tagName.toLowerCase();
    const label = tag.startsWith('h') ? `Heading: ${raw.slice(0, 48)}` : `Section ${sections.length + 1}`;
    sections.push({
      id: `sec_${idx}`,
      label,
      text: raw,
      lang: detectTextLanguage(raw),
    });
  });

  return sections;
}
