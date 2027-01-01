import React from 'react';
import { Volume2 } from 'lucide-react';
import { useAccessibility } from '../../context/AccessibilityContext';

interface SpeakButtonProps {
  text: string;
  label?: string;
  className?: string;
}

export const SpeakButton: React.FC<SpeakButtonProps> = ({
  text,
  label = 'Read aloud',
  className = '',
}) => {
  const { speak } = useAccessibility();
  if (!text.trim()) return null;

  return (
    <button
      type="button"
      onClick={() => speak(text, true)}
      aria-label={label}
      title={label}
      className={`inline-flex items-center gap-1 rounded-lg border border-[#E2DDD2] bg-[#FAF8F2] px-2.5 py-1 text-xs font-semibold text-[#0D9488] hover:bg-[#F1ECE1] cursor-pointer ${className}`}
    >
      <Volume2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
      <span>Listen</span>
    </button>
  );
};
