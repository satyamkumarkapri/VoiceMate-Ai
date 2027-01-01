import React from 'react';
import { ChevronLeft, ChevronRight, Pause, Play, Square, Volume2 } from 'lucide-react';
import { useReadAloud } from '../../hooks/useSpeech';

export const ReadPageButton: React.FC = () => {
  const {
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
    currentSection,
    notice,
  } = useReadAloud();

  return (
    <div className="flex flex-wrap items-center gap-1.5" role="region" aria-label="Page reader controls">
      <button
        type="button"
        onClick={readPage}
        className="inline-flex items-center gap-1.5 rounded-lg bg-[#0F1E36] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1B365D] cursor-pointer min-h-[34px]"
        aria-label="Read entire page aloud"
      >
        <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
        <span>Read Page</span>
      </button>

      {sections.length > 0 && (
        <>
          <button
            type="button"
            onClick={prevSection}
            disabled={sectionIdx <= 0}
            aria-label="Previous section"
            className="rounded-lg border border-[#E2DDD2] p-1.5 hover:bg-[#F1ECE1] disabled:opacity-40 cursor-pointer"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={nextSection}
            disabled={sectionIdx >= sections.length - 1}
            aria-label="Next section"
            className="rounded-lg border border-[#E2DDD2] p-1.5 hover:bg-[#F1ECE1] disabled:opacity-40 cursor-pointer"
          >
            <ChevronRight className="h-3.5 w-3.5" />
          </button>
          {isSpeaking && !isPaused && (
            <button
              type="button"
              onClick={pauseSpeech}
              aria-label="Pause page reading"
              className="rounded-lg border border-[#E2DDD2] p-1.5 hover:bg-[#F1ECE1] cursor-pointer"
            >
              <Pause className="h-3.5 w-3.5" />
            </button>
          )}
          {isPaused && (
            <button
              type="button"
              onClick={resumeSpeech}
              aria-label="Resume page reading"
              className="rounded-lg bg-[#0D9488] p-1.5 text-white cursor-pointer"
            >
              <Play className="h-3.5 w-3.5" />
            </button>
          )}
          <button
            type="button"
            onClick={stopAll}
            aria-label="Stop page reading"
            className="rounded-lg border border-rose-300 p-1.5 text-rose-700 hover:bg-rose-50 cursor-pointer"
          >
            <Square className="h-3.5 w-3.5" />
          </button>
          {currentSection && (
            <span className="vm-muted text-[11px] font-medium max-w-[180px] truncate" title={currentSection.label}>
              {sectionIdx + 1}/{sections.length}: {currentSection.label}
            </span>
          )}
        </>
      )}

      {notice && (
        <span className="text-[11px] text-amber-700 font-medium" role="status">
          {notice}
        </span>
      )}
    </div>
  );
};
