import { ArrowRight, Cpu, Database, Layers, ShieldCheck } from 'lucide-react';
import type { AppPage } from '../types/promptvision';

interface AboutPageProps {
  onNavigate: (page: AppPage) => void;
}

const MODEL_SYNTAX_GUIDE = [
  {
    model: 'Midjourney v6.1',
    format: 'Comma-separated visual phrases + flags',
    flags: '--ar 4:3 --v 6.1 --style raw',
    bestFor: 'Photorealism, editorial art direction, architectural mood',
  },
  {
    model: 'Flux.1 Pro',
    format: 'Natural architectural & photographic prose',
    flags: 'No token weights or suffix flags',
    bestFor: 'Complex spatial relationships, lighting physics, typography',
  },
  {
    model: 'Stable Diffusion XL',
    format: 'Structured descriptors + negative prompt',
    flags: 'Positive tokens paired with negative exclusions',
    bestFor: 'Fine-tuned LoRA workflows, controlled material grain',
  },
  {
    model: 'DALL-E 3',
    format: 'Cohesive multi-sentence scene narrative',
    flags: 'Descriptive natural language only',
    bestFor: 'Concept illustration, stylized editorial scenes',
  },
  {
    model: 'General AI Image Generators',
    format: 'Portable high-signal visual breakdown',
    flags: 'Cross-engine compatible',
    bestFor: 'Reusable reference prompts across any model',
  },
];

export function AboutPage({ onNavigate }: AboutPageProps) {
  return (
    <main className="flex-1 max-w-[960px] w-full mx-auto px-6 py-8 flex flex-col gap-8">
      <section className="flex flex-col gap-2">
        <h1 className="font-headline text-[28px] leading-[34px] tracking-[-0.25px] font-bold text-on-surface">
          About PromptVision AI
        </h1>
        <p className="text-[15px] leading-[24px] text-on-surface-variant">
          PromptVision AI translates visual references into structured, reproducible prompt specifications using Gemini Vision on a private server-side proxy and local browser storage.
        </p>
      </section>

      <section className="grid grid-cols-1 md:grid-cols-3 gap-5">
        <div className="rounded-lg bg-surface-container/80 border border-outline-variant p-5 flex flex-col gap-2">
          <Layers className="w-5 h-5 text-primary" aria-hidden="true" />
          <h2 className="font-title text-[16px] font-semibold text-on-surface">
            7-Layer Deconstruction
          </h2>
          <p className="text-[14px] leading-[21px] text-on-surface-variant">
            Every uploaded frame is analyzed across subject, composition, lighting, color swatches, materials, optics, and medium.
          </p>
        </div>

        <div className="rounded-lg bg-surface-container/80 border border-outline-variant p-5 flex flex-col gap-2">
          <ShieldCheck className="w-5 h-5 text-success" aria-hidden="true" />
          <h2 className="font-title text-[16px] font-semibold text-on-surface">
            Server-Side API Proxy
          </h2>
          <p className="text-[14px] leading-[21px] text-on-surface-variant">
            Requests route through <span className="font-mono text-on-surface">/api/analyze</span> with 45s timeout guards and 2x exponential backoff retries.
          </p>
        </div>

        <div className="rounded-lg bg-surface-container/80 border border-outline-variant p-5 flex flex-col gap-2">
          <Database className="w-5 h-5 text-tertiary" aria-hidden="true" />
          <h2 className="font-title text-[16px] font-semibold text-on-surface">
            Browser-Local Persistence
          </h2>
          <p className="text-[14px] leading-[21px] text-on-surface-variant">
            Saved prompts and compressed image thumbnails stay inside your browser&apos;s IndexedDB and Local Storage.
          </p>
        </div>
      </section>

      <section className="rounded-lg bg-surface-container/80 border border-outline-variant p-6 flex flex-col gap-4">
        <div className="flex items-center gap-2">
          <Cpu className="w-5 h-5 text-primary" aria-hidden="true" />
          <h2 className="font-headline text-[20px] font-semibold text-on-surface">
            Target Model Formatting Matrix
          </h2>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-outline-variant text-[12px] font-mono text-outline">
                <th className="py-3 pr-4 font-medium">Target Generator</th>
                <th className="py-3 pr-4 font-medium">Prompt Structure</th>
                <th className="py-3 pr-4 font-medium">Parameters / Exclusions</th>
                <th className="py-3 font-medium">Recommended Use</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-outline-variant text-[13px]">
              {MODEL_SYNTAX_GUIDE.map((row) => (
                <tr key={row.model} className="hover:bg-surface-container-high/40 transition-colors">
                  <td className="py-3 pr-4 font-semibold text-on-surface whitespace-nowrap">
                    {row.model}
                  </td>
                  <td className="py-3 pr-4 text-on-surface-variant">{row.format}</td>
                  <td className="py-3 pr-4 font-mono text-[12px] text-primary">{row.flags}</td>
                  <td className="py-3 text-on-surface-variant">{row.bestFor}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <div className="flex justify-end">
        <button
          type="button"
          onClick={() => onNavigate('generate')}
          className="inline-flex items-center gap-2 px-5 py-3 rounded bg-primary-container text-on-primary-container text-[14px] font-semibold hover:opacity-95 transition-opacity"
        >
          <span>Open Prompt Generator</span>
          <ArrowRight className="w-4 h-4" aria-hidden="true" />
        </button>
      </div>
    </main>
  );
}
