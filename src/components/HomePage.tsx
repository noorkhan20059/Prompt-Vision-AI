import { ArrowRight, Layers, Sparkles, Sliders, Upload } from 'lucide-react';
import { SHOWCASE_SAMPLES } from '../lib/imageUtils';
import type { AppPage, SampleShowcaseItem } from '../types/promptvision';

interface HomePageProps {
  onNavigate: (page: AppPage) => void;
  onSelectSample: (sample: SampleShowcaseItem) => void;
  historyCount: number;
}

const SEVEN_LAYERS = [
  {
    index: '01.',
    name: 'Subject & Action',
    detail: 'Identifies focal subjects, posture, object hierarchy, and spatial intent.',
  },
  {
    index: '02.',
    name: 'Composition & Framing',
    detail: 'Captures camera elevation, rule-of-thirds placement, leading lines, and negative space.',
  },
  {
    index: '03.',
    name: 'Lighting & Atmosphere',
    detail: 'Isolates key/rim/fill direction, Kelvin warmth, shadow falloff, and atmospheric haze.',
  },
  {
    index: '04.',
    name: 'Color Palette & Grading',
    detail: 'Extracts dominant hex swatches, tonal contrast curves, and filmic color harmony.',
  },
  {
    index: '05.',
    name: 'Materials & Textures',
    detail: 'Describes micro-surface grain, mineral finish, fabric weave, translucency, and patina.',
  },
  {
    index: '06.',
    name: 'Camera & Optics',
    detail: 'Estimates focal length, aperture depth-of-field, perspective geometry, and sensor clarity.',
  },
  {
    index: '07.',
    name: 'Style & Medium',
    detail: 'Translates visual cues into target-ready syntax for Midjourney, Flux, SDXL, or DALL-E 3.',
  },
];

export function HomePage({ onNavigate, onSelectSample, historyCount }: HomePageProps) {
  const heroSample = SHOWCASE_SAMPLES[3];

  return (
    <main className="flex-1 max-w-[1200px] w-full mx-auto px-6 py-10 flex flex-col gap-12">
      {/* Hero Split */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-stretch">
        <div className="lg:col-span-6 flex flex-col justify-between gap-6 py-2">
          <div className="flex flex-col gap-4">
            <p className="text-[13px] font-mono text-primary tracking-wide">
              7-Layer Visual Deconstruction Engine
            </p>
            <h1 className="font-headline text-[36px] sm:text-[44px] leading-[1.14] tracking-[-0.75px] font-bold text-on-surface text-balance">
              Reverse-engineer any image into a precision generation prompt.
            </h1>
            <p className="text-[15px] leading-[24px] text-on-surface-variant max-w-[54ch]">
              Upload a photograph, architectural render, or studio still life. PromptVision AI dissects lighting, lens optics, materials, and palette with Gemini Vision and compiles clean syntax tailored to your target generator.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3 pt-2">
            <button
              type="button"
              onClick={() => onNavigate('generate')}
              className="inline-flex items-center gap-2 px-5 py-3 rounded bg-primary-container text-on-primary-container text-[14px] font-semibold hover:opacity-95 transition-opacity whitespace-nowrap shrink-0"
            >
              <Upload className="w-4 h-4" aria-hidden="true" />
              <span>Generate Prompt</span>
            </button>
            <button
              type="button"
              onClick={() => onNavigate('history')}
              className="inline-flex items-center gap-2 px-5 py-3 rounded bg-surface-container-high border border-outline-variant text-on-surface text-[14px] font-semibold hover:border-primary transition-colors whitespace-nowrap shrink-0 tabular-nums"
            >
              <span>Browse History ({historyCount})</span>
            </button>
          </div>
        </div>

        <div className="lg:col-span-6">
          <button
            type="button"
            onClick={() => onSelectSample(heroSample)}
            className="group relative w-full h-full min-h-[280px] rounded-lg overflow-hidden border border-outline-variant bg-surface-container text-left block"
          >
            <img
              src={heroSample.imageUrl}
              alt={heroSample.title}
              referrerPolicy="no-referrer"
              className="w-full h-full object-cover transition-transform duration-300 group-hover:scale-[1.02]"
            />
            <div className="absolute inset-0 bg-gradient-to-t from-[#0E0D16]/90 via-[#0E0D16]/35 to-transparent" />
            <div className="absolute bottom-0 inset-x-0 p-6 flex items-end justify-between gap-4">
              <div className="flex flex-col gap-1">
                <span className="text-[12px] font-mono text-primary">
                  {heroSample.category} · {heroSample.aspectRatio}
                </span>
                <span className="font-headline text-[20px] font-semibold text-on-surface">
                  {heroSample.title}
                </span>
                <span className="text-[13px] text-on-surface-variant line-clamp-1">
                  {heroSample.summary}
                </span>
              </div>
              <span className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded bg-surface-container-high/90 border border-outline-variant text-[13px] font-semibold text-on-surface whitespace-nowrap shrink-0 group-hover:border-primary">
                <span>Analyze Sample</span>
                <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
              </span>
            </div>
          </button>
        </div>
      </section>

      {/* Quick-Load Sample Gallery */}
      <section className="flex flex-col gap-5">
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-outline-variant pb-4">
          <div className="flex flex-col gap-1">
            <h2 className="font-headline text-[22px] font-bold text-on-surface">
              Reference Samples
            </h2>
            <p className="text-[14px] text-on-surface-variant">
              Select any reference frame to load it directly into the Gemini Vision analyzer.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('settings')}
            className="inline-flex items-center gap-1.5 text-[13px] font-semibold text-primary hover:underline whitespace-nowrap shrink-0"
          >
            <Sliders className="w-4 h-4" aria-hidden="true" />
            <span>Configure Model Defaults</span>
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
          {SHOWCASE_SAMPLES.map((sample) => (
            <button
              key={sample.id}
              type="button"
              onClick={() => onSelectSample(sample)}
              className="group rounded-lg bg-surface-container border border-outline-variant overflow-hidden text-left flex flex-col hover:border-primary transition-colors"
            >
              <div className="aspect-[4/3] w-full overflow-hidden bg-surface-container-lowest">
                <img
                  src={sample.imageUrl}
                  alt={sample.title}
                  referrerPolicy="no-referrer"
                  className="w-full h-full object-cover transition-transform duration-300 group-hover:scale-[1.03]"
                />
              </div>
              <div className="p-4 flex flex-col gap-1.5 flex-1">
                <span className="text-[12px] font-mono text-outline">
                  {sample.category} · {sample.aspectRatio}
                </span>
                <h3 className="font-title text-[16px] font-semibold text-on-surface group-hover:text-primary transition-colors">
                  {sample.title}
                </h3>
                <p className="text-[13px] leading-[19px] text-on-surface-variant line-clamp-2">
                  {sample.summary}
                </p>
              </div>
            </button>
          ))}
        </div>
      </section>

      {/* 7-Layer Architecture Strip */}
      <section className="rounded-lg bg-surface-container/80 border border-outline-variant p-6 sm:p-8 flex flex-col gap-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-col gap-1">
            <h2 className="font-headline text-[20px] font-semibold text-on-surface flex items-center gap-2">
              <Layers className="w-5 h-5 text-primary" aria-hidden="true" />
              <span>7-Layer Visual Deconstruction</span>
            </h2>
            <p className="text-[14px] text-on-surface-variant">
              Structured extraction ensures reproducible lighting, optics, and texture fidelity across models.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('about')}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded bg-surface-container-high border border-outline-variant text-[13px] font-semibold text-on-surface hover:border-primary transition-colors whitespace-nowrap shrink-0"
          >
            <Sparkles className="w-4 h-4 text-primary" aria-hidden="true" />
            <span>Model Syntax Guide</span>
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 border-t border-outline-variant pt-6">
          {SEVEN_LAYERS.map((layer) => (
            <div key={layer.index} className="flex flex-col gap-1.5 pr-2">
              <span className="font-mono text-[12px] text-primary">{layer.index}</span>
              <h3 className="font-title text-[15px] font-semibold text-on-surface">
                {layer.name}
              </h3>
              <p className="text-[13px] leading-[20px] text-on-surface-variant">
                {layer.detail}
              </p>
            </div>
          ))}
        </div>
      </section>
    </main>
  );
}
