import { useMemo, useState } from 'react';
import {
  ArrowUpRight,
  Check,
  Copy,
  Download,
  Image as ImageIcon,
  Search,
  Trash2,
  X,
} from 'lucide-react';
import { TARGET_MODELS } from '../lib/storage';
import { stripRedundantIntroFromPrompt } from '../lib/specSchema';
import type { PromptHistoryEntry, TargetModel } from '../types/promptvision';

interface HistoryPageProps {
  entries: PromptHistoryEntry[];
  isLoading: boolean;
  onDeleteEntry: (id: string) => Promise<void>;
  onLoadInStudio: (entry: PromptHistoryEntry) => void;
  onNavigateGenerate: () => void;
}

export function HistoryPage({
  entries,
  isLoading,
  onDeleteEntry,
  onLoadInStudio,
  onNavigateGenerate,
}: HistoryPageProps) {
  const [searchQuery, setSearchQuery] = useState('');
  const [modelFilter, setModelFilter] = useState<'All' | TargetModel>('All');
  const [sortOrder, setSortOrder] = useState<'newest' | 'oldest'>('newest');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [selectedEntry, setSelectedEntry] = useState<PromptHistoryEntry | null>(null);

  const filteredEntries = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    const list = entries.filter((item) => {
      if (modelFilter !== 'All' && item.targetModel !== modelFilter) {
        return false;
      }
      if (!query) return true;
      return (
        item.title.toLowerCase().includes(query) ||
        item.masterPrompt.toLowerCase().includes(query) ||
        item.imageName.toLowerCase().includes(query) ||
        item.keywords?.some((kw) => kw.toLowerCase().includes(query))
      );
    });
    if (sortOrder === 'oldest') {
      return [...list].reverse();
    }
    return list;
  }, [entries, modelFilter, searchQuery, sortOrder]);

  const handleCopy = async (text: string, id: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => {
        setCopiedId((curr) => (curr === id ? null : curr));
      }, 2000);
    } catch {
      // Clipboard blocked
    }
  };

  const handleExportAll = () => {
    const exportPayload = filteredEntries.map(
      ({
        previewDataUrl: _p,
        originalDataUrl: _o,
        reconstructedImageUrl: _r,
        ...meta
      }) => meta
    );
    const blob = new Blob([JSON.stringify(exportPayload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'promptvision-history.json';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  return (
    <main className="flex-1 max-w-[1200px] w-full mx-auto px-6 py-8 flex flex-col gap-6">
      <section className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-col gap-1">
          <h1 className="font-headline text-[28px] leading-[34px] tracking-[-0.25px] font-bold text-on-surface">
            Prompt History
          </h1>
          <p className="text-[14px] text-on-surface-variant tabular-nums">
            {entries.length} saved {entries.length === 1 ? 'analysis' : 'analyses'} stored locally in IndexedDB.
          </p>
        </div>

        {entries.length > 0 && (
          <button
            type="button"
            onClick={handleExportAll}
            className="inline-flex items-center gap-2 px-4 py-2 rounded bg-surface-container-high border border-outline-variant text-[13px] font-semibold text-on-surface hover:border-primary transition-colors whitespace-nowrap"
          >
            <Download className="w-4 h-4" aria-hidden="true" />
            <span>Export JSON</span>
          </button>
        )}
      </section>

      {/* Filter & Search Toolbar */}
      <section className="rounded-lg bg-surface-container/80 border border-outline-variant p-4 flex flex-col gap-4">
        <div className="flex flex-col sm:flex-row gap-3">
          <label className="relative flex-1">
            <Search
              className="w-4 h-4 text-outline absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none"
              aria-hidden="true"
            />
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search titles, prompts, or keywords..."
              className="w-full rounded bg-surface-container-lowest border border-outline-variant pl-10 pr-4 py-2.5 text-[14px] text-on-surface placeholder:text-outline focus:border-primary focus:outline-none"
            />
          </label>

          <select
            aria-label="Sort order"
            value={sortOrder}
            onChange={(e) => setSortOrder(e.target.value as 'newest' | 'oldest')}
            className="rounded bg-surface-container-lowest border border-outline-variant px-4 py-2.5 text-[13px] text-on-surface focus:border-primary focus:outline-none"
          >
            <option value="newest">Newest first</option>
            <option value="oldest">Oldest first</option>
          </select>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setModelFilter('All')}
            className={`px-3 py-1.5 rounded text-[12px] font-semibold transition-colors whitespace-nowrap ${
              modelFilter === 'All'
                ? 'bg-surface-container-high text-primary border border-outline-variant'
                : 'text-on-surface-variant hover:text-on-surface hover:bg-surface-container-high/50 border border-transparent'
            }`}
          >
            All Models
          </button>
          {TARGET_MODELS.map((model) => (
            <button
              key={model}
              type="button"
              onClick={() => setModelFilter(model)}
              className={`px-3 py-1.5 rounded text-[12px] font-semibold transition-colors whitespace-nowrap ${
                modelFilter === model
                  ? 'bg-surface-container-high text-primary border border-outline-variant'
                  : 'text-on-surface-variant hover:text-on-surface hover:bg-surface-container-high/50 border border-transparent'
              }`}
            >
              {model}
            </button>
          ))}
        </div>
      </section>

      {isLoading ? (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
          {[1, 2, 3].map((n) => (
            <div
              key={n}
              className="h-72 rounded-lg bg-surface-container/60 border border-outline-variant animate-pulse"
            />
          ))}
        </div>
      ) : filteredEntries.length === 0 ? (
        <section className="rounded-lg bg-surface-container/80 border border-outline-variant p-12 flex flex-col items-center justify-center text-center gap-3">
          <div className="w-12 h-12 rounded-lg bg-surface-container-high border border-outline-variant flex items-center justify-center text-primary">
            <ImageIcon className="w-6 h-6" aria-hidden="true" />
          </div>
          <h2 className="font-headline text-[20px] font-semibold text-on-surface">
            {entries.length === 0 ? 'No saved prompt analyses yet' : 'No matching entries found'}
          </h2>
          <p className="text-[14px] text-on-surface-variant max-w-[44ch]">
            {entries.length === 0
              ? 'Analyzed images and their extracted 7-layer prompts are automatically cached here for instant reuse.'
              : 'Try clearing your search query or switching the model filter.'}
          </p>
          {entries.length === 0 && (
            <button
              type="button"
              onClick={onNavigateGenerate}
              className="mt-2 px-5 py-2.5 rounded bg-primary-container text-on-primary-container text-[14px] font-semibold hover:opacity-95 transition-opacity"
            >
              Analyze Your First Image
            </button>
          )}
        </section>
      ) : (
        <section className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
          {filteredEntries.map((entry) => {
            const dateText = new Date(entry.analyzedAt).toLocaleDateString(undefined, {
              month: 'short',
              day: 'numeric',
              year: 'numeric',
            });
            return (
              <article
                key={entry.id}
                className="rounded-lg bg-surface-container/80 border border-outline-variant overflow-hidden flex flex-col"
              >
                <button
                  type="button"
                  onClick={() => setSelectedEntry(entry)}
                  className="aspect-[4/3] w-full bg-surface-container-lowest overflow-hidden block text-left group"
                >
                  <img
                    src={entry.previewDataUrl}
                    alt={entry.title}
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-cover group-hover:scale-[1.03] transition-transform duration-300"
                  />
                </button>

                <div className="p-4 flex flex-col gap-3 flex-1">
                  <div className="flex flex-col gap-1">
                    <div className="text-[12px] font-mono text-outline truncate">
                      {entry.targetModel} · {entry.aspectRatio} · {dateText}
                    </div>
                    <h2 className="font-title text-[16px] font-semibold text-on-surface truncate">
                      {entry.title}
                    </h2>
                  </div>

                  <p className="text-[13px] leading-[19px] text-on-surface-variant line-clamp-3 flex-1">
                    {stripRedundantIntroFromPrompt(entry.masterPrompt)}
                  </p>

                  {entry.layers?.colorSwatches?.length > 0 && (
                    <div className="flex items-center gap-1.5">
                      {entry.layers.colorSwatches.slice(0, 5).map((sw, idx) => (
                        <span
                          key={`${sw.hex}-${idx}`}
                          title={`${sw.name} (${sw.hex})`}
                          className="w-5 h-3 rounded-sm border border-white/15"
                          style={{ backgroundColor: sw.hex }}
                        />
                      ))}
                    </div>
                  )}

                  <div className="flex items-center justify-between gap-2 pt-3 border-t border-outline-variant">
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => void handleCopy(stripRedundantIntroFromPrompt(entry.masterPrompt), entry.id)}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant text-[12px] font-semibold text-on-surface hover:border-primary transition-colors"
                      >
                        {copiedId === entry.id ? (
                          <>
                            <Check className="w-3.5 h-3.5 text-success" aria-hidden="true" />
                            <span>Copied</span>
                          </>
                        ) : (
                          <>
                            <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                            <span>Copy</span>
                          </>
                        )}
                      </button>

                      <button
                        type="button"
                        onClick={() => onLoadInStudio(entry)}
                        className="inline-flex items-center gap-1 px-3 py-1.5 rounded bg-primary-container text-on-primary-container text-[12px] font-semibold hover:opacity-95 transition-opacity"
                      >
                        <span>Open</span>
                        <ArrowUpRight className="w-3.5 h-3.5" aria-hidden="true" />
                      </button>
                    </div>

                    <button
                      type="button"
                      onClick={() => void onDeleteEntry(entry.id)}
                      aria-label={`Delete ${entry.title}`}
                      className="p-1.5 rounded text-outline hover:text-error hover:bg-surface-container-high transition-colors"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>
                </div>
              </article>
            );
          })}
        </section>
      )}

      {/* Detail Inspection Modal */}
      {selectedEntry && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={selectedEntry.title}
          className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => setSelectedEntry(null)}
        >
          <div
            className="max-w-[760px] w-full max-h-[88vh] overflow-y-auto rounded-lg bg-surface-container border border-outline-variant p-6 flex flex-col gap-5"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-4">
              <div>
                <p className="font-mono text-[12px] text-primary">
                  {selectedEntry.targetModel} · {selectedEntry.imageWidth} ×{' '}
                  {selectedEntry.imageHeight} px
                </p>
                <h2 className="font-headline text-[22px] font-bold text-on-surface">
                  {selectedEntry.title}
                </h2>
              </div>
              <button
                type="button"
                onClick={() => setSelectedEntry(null)}
                aria-label="Close inspection dialog"
                className="p-2 rounded bg-surface-container-high border border-outline-variant text-on-surface hover:border-primary"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="rounded overflow-hidden border border-outline-variant bg-surface-container-lowest">
              <img
                src={selectedEntry.previewDataUrl}
                alt={selectedEntry.title}
                referrerPolicy="no-referrer"
                className="w-full max-h-[300px] object-contain mx-auto"
              />
            </div>

            <div className="rounded bg-surface-container-lowest border border-outline-variant p-4 flex flex-col gap-2">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[12px] text-outline">Master Prompt</span>
                <button
                  type="button"
                  onClick={() => void handleCopy(stripRedundantIntroFromPrompt(selectedEntry.masterPrompt), `modal-${selectedEntry.id}`)}
                  className="inline-flex items-center gap-1 text-[12px] font-semibold text-primary hover:underline"
                >
                  {copiedId === `modal-${selectedEntry.id}` ? 'Copied' : 'Copy Prompt'}
                </button>
              </div>
              <p className="font-mono text-[13px] leading-[20px] text-on-surface">
                {stripRedundantIntroFromPrompt(selectedEntry.masterPrompt)}
              </p>
            </div>

            <div className="divide-y divide-outline-variant text-[13px]">
              {[
                ['01. Subject & Action', selectedEntry.layers.subjectAndAction],
                ['02. Composition & Framing', selectedEntry.layers.compositionAndFraming],
                ['03. Lighting & Atmosphere', selectedEntry.layers.lightingAndAtmosphere],
                ['04. Color Palette', selectedEntry.layers.colorPaletteSummary],
                ['05. Materials & Textures', selectedEntry.layers.materialsAndTextures],
                ['06. Camera & Optics', selectedEntry.layers.cameraAndOptics],
                ['07. Style & Medium', selectedEntry.layers.styleAndMedium],
              ].map(([label, text]) => (
                <div key={label} className="py-2.5 flex flex-col gap-1">
                  <span className="font-semibold text-on-surface">{label}</span>
                  <span className="text-on-surface-variant">{text}</span>
                </div>
              ))}
            </div>

            <div className="flex justify-end gap-3 pt-2 border-t border-outline-variant">
              <button
                type="button"
                onClick={() => {
                  const target = selectedEntry;
                  setSelectedEntry(null);
                  onLoadInStudio(target);
                }}
                className="inline-flex items-center gap-2 px-4 py-2 rounded bg-primary-container text-on-primary-container text-[13px] font-semibold hover:opacity-95"
              >
                <span>Open in Generate Studio</span>
                <ArrowUpRight className="w-4 h-4" aria-hidden="true" />
              </button>
            </div>
          </div>
        </div>
      )}
    </main>
  );
}
