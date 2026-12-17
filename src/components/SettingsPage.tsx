import { useState } from 'react';
import { Activity, AlertTriangle, Check, CheckCircle2, Download, Loader2, Trash2 } from 'lucide-react';
import { testGeminiConnection } from '../lib/apiClient';
import {
  formatMegabytes,
  getImageModelCapability,
  GRANULARITY_OPTIONS,
  IMAGE_GEN_MODELS,
  STORAGE_QUOTA_BYTES,
  TARGET_MODELS,
  VISION_MODELS,
} from '../lib/storage';
import type {
  AnalysisGranularity,
  ApiHealthStatus,
  AppSettings,
  ImageGenModelId,
  TargetModel,
  VisionModelId,
} from '../types/promptvision';

interface SettingsPageProps {
  settings: AppSettings;
  onUpdateSettings: (next: AppSettings) => void;
  apiHealth: ApiHealthStatus | null;
  onRefreshHealth?: () => Promise<ApiHealthStatus>;
  storageStats: {
    usedBytes: number;
    entryCount: number;
    quotaBytes: number;
  };
  onClearCache: () => Promise<void>;
}

export function SettingsPage({
  settings,
  onUpdateSettings,
  apiHealth,
  onRefreshHealth,
  storageStats,
  onClearCache,
}: SettingsPageProps) {
  const [clearing, setClearing] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [testingConn, setTestingConn] = useState(false);
  const [connStatus, setConnStatus] = useState<{
    ok: boolean;
    message: string;
  } | null>(null);

  const selectedImageCap = getImageModelCapability(settings.imageGenModel);
  const selectedVisionInfo =
    VISION_MODELS.find((m) => m.id === settings.visionModel) || VISION_MODELS[0];

  const usedPct = Math.min(
    100,
    Math.max(
      storageStats.usedBytes > 0 ? 2 : 0,
      (storageStats.usedBytes / (storageStats.quotaBytes || STORAGE_QUOTA_BYTES)) * 100
    )
  );

  const showFeedback = (msg: string) => {
    setFeedback(msg);
    setTimeout(() => {
      setFeedback((current) => (current === msg ? null : current));
    }, 3000);
  };

  const handleTestConnection = async () => {
    setTestingConn(true);
    setConnStatus(null);
    try {
      const res = await testGeminiConnection({
        visionModel: settings.visionModel,
        imageModel: settings.imageGenModel,
        probeImageModel: selectedImageCap.id !== 'none',
      });
      if (onRefreshHealth) {
        await onRefreshHealth();
      }
      if (res.success && res.visionConnected) {
        const imgSummary =
          selectedImageCap.id === 'none'
            ? 'Image Gen disabled (Vision-only mode)'
            : res.imageGenerationAvailable
              ? `Image Gen ready on ${res.imageModel}`
              : `Image Gen unavailable (${res.quotaStatus || 'restricted'}): ${res.statusMessage || 'Quota/billing check failed'}`;
        setConnStatus({
          ok: true,
          message: `Gemini Connected (${res.visionModel ?? settings.visionModel} · ${res.latencyMs ?? 0} ms). ${imgSummary}`,
        });
      } else {
        setConnStatus({
          ok: false,
          message: res.error?.message || res.statusMessage || 'Connection test failed.',
        });
      }
    } catch (err) {
      setConnStatus({
        ok: false,
        message: err instanceof Error ? err.message : 'Unable to reach Gemini API.',
      });
    } finally {
      setTestingConn(false);
    }
  };

  const handleExportSettings = () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      application: 'PromptVision AI',
      settings,
      storage: {
        entryCount: storageStats.entryCount,
        usedBytes: storageStats.usedBytes,
      },
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'promptvision-settings.json';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
    showFeedback('Exported settings to promptvision-settings.json');
  };

  const handleClear = async () => {
    setClearing(true);
    try {
      await onClearCache();
      showFeedback('Cleared IndexedDB image cache and prompt history.');
    } finally {
      setClearing(false);
    }
  };

  const serverRouteLabel =
    apiHealth === null
      ? 'Checking Route...'
      : apiHealth.ok && apiHealth.geminiConfigured
        ? 'Server Credentials Active'
        : apiHealth.ok
          ? 'API Key Required'
          : 'Route Unreachable';

  const serverBadgeClass =
    apiHealth?.ok && apiHealth?.geminiConfigured
      ? 'border-success/40 text-success'
      : 'border-warning/40 text-warning';

  return (
    <main className="flex-1 max-w-[960px] w-full mx-auto px-6 py-8 flex flex-col gap-8">
      <section className="flex flex-col gap-1">
        <h1 className="font-headline text-[28px] leading-[34px] tracking-[-0.25px] font-bold text-on-surface">
          Workspace &amp; API Settings
        </h1>
        <p className="font-body text-[14px] leading-[21px] text-on-surface-variant">
          Separate Vision Analysis from Image Generation models, verify API quota, and manage local browser storage.
        </p>
      </section>

      {/* AI Model Capabilities (Vision Analysis vs Image Generation) */}
      <section className="rounded-lg bg-surface-container/80 backdrop-blur-md border border-outline-variant p-6 flex flex-col gap-6">
        <header className="flex flex-col gap-1">
          <h2 className="font-headline text-[20px] leading-[26px] font-semibold text-on-surface">
            Gemini Vision &amp; Image Generation Models
          </h2>
          <p className="font-body text-[14px] leading-[21px] text-on-surface-variant">
            Vision analysis models inspect images and extract coordinates/OCR. Image generation models must explicitly support image-to-image conditioning and will never silently swap to an incompatible model.
          </p>
        </header>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div className="flex flex-col gap-2">
            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] leading-[16px] tracking-[0.25px] font-medium text-on-surface">
                Vision Analysis Model (OCR, Objects &amp; Spec)
              </span>
              <select
                value={settings.visionModel}
                onChange={(e) => {
                  onUpdateSettings({
                    ...settings,
                    visionModel: e.target.value as VisionModelId,
                  });
                  showFeedback(`Vision analysis model set to ${e.target.value}`);
                }}
                className="rounded bg-surface-container-lowest border border-outline-variant px-4 py-3 font-body text-[14px] text-on-surface focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
              >
                {VISION_MODELS.map((model) => (
                  <option key={model.id} value={model.id}>
                    {model.label}
                  </option>
                ))}
              </select>
            </label>
            <p className="text-[12px] text-on-surface-variant">{selectedVisionInfo.notes}</p>
          </div>

          <div className="flex flex-col gap-2">
            <label className="flex flex-col gap-1.5">
              <span className="font-label text-[12px] leading-[16px] tracking-[0.25px] font-medium text-on-surface">
                In-App Image Generation Model (Mode B Reference-Locked)
              </span>
              <select
                value={settings.imageGenModel}
                onChange={(e) => {
                  onUpdateSettings({
                    ...settings,
                    imageGenModel: e.target.value as ImageGenModelId,
                  });
                  showFeedback(`Image generation model set to ${e.target.value}`);
                }}
                className="rounded bg-surface-container-lowest border border-outline-variant px-4 py-3 font-body text-[14px] text-on-surface focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
              >
                {IMAGE_GEN_MODELS.map((model) => (
                  <option key={model.id} value={model.id}>
                    {model.label}
                  </option>
                ))}
              </select>
            </label>
            <div className="text-[12px] text-on-surface-variant flex flex-col gap-1">
              <span>{selectedImageCap.notes}</span>
              <span className="font-mono text-[11px] text-primary">
                Image-to-Image Support:{' '}
                {selectedImageCap.supportsImageToImage ? 'Supported' : 'Not Supported (Mode B disabled)'}{' '}
                · Paid Key: {selectedImageCap.requiresPaidKey ? 'Required' : 'Not Required'}
              </span>
            </div>
          </div>
        </div>
      </section>

      {/* Prompt Generation Defaults */}
      <section className="rounded-lg bg-surface-container/80 backdrop-blur-md border border-outline-variant p-6 flex flex-col gap-6">
        <header className="flex flex-col gap-1">
          <h2 className="font-headline text-[20px] leading-[26px] font-semibold text-on-surface">
            Prompt Generation Defaults
          </h2>
          <p className="font-body text-[14px] leading-[21px] text-on-surface-variant">
            Applied automatically to every new image analysis.
          </p>
        </header>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <label className="flex flex-col gap-1.5">
            <span className="font-label text-[12px] leading-[16px] tracking-[0.25px] font-medium text-on-surface">
              Default Target Model
            </span>
            <select
              value={settings.defaultTargetModel}
              onChange={(e) => {
                onUpdateSettings({
                  ...settings,
                  defaultTargetModel: e.target.value as TargetModel,
                });
                showFeedback(`Default model set to ${e.target.value}`);
              }}
              className="rounded bg-surface-container-lowest border border-outline-variant px-4 py-3 font-body text-[14px] text-on-surface focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
            >
              {TARGET_MODELS.map((model) => (
                <option key={model} value={model}>
                  {model}
                </option>
              ))}
            </select>
          </label>

          <label className="flex flex-col gap-1.5">
            <span className="font-label text-[12px] leading-[16px] tracking-[0.25px] font-medium text-on-surface">
              Analysis Granularity
            </span>
            <select
              value={settings.analysisGranularity}
              onChange={(e) => {
                onUpdateSettings({
                  ...settings,
                  analysisGranularity: e.target.value as AnalysisGranularity,
                });
                showFeedback(`Analysis granularity updated`);
              }}
              className="rounded bg-surface-container-lowest border border-outline-variant px-4 py-3 font-body text-[14px] text-on-surface focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
            >
              {GRANULARITY_OPTIONS.map((option) => (
                <option key={option} value={option}>
                  {option}
                </option>
              ))}
            </select>
          </label>
        </div>

        <label className="flex items-center justify-between gap-4 pt-3 border-t border-outline-variant cursor-pointer">
          <div className="flex flex-col gap-1">
            <span className="font-title text-[16px] leading-[22px] font-semibold text-on-surface">
              Auto-resize high-resolution analysis payload
            </span>
            <span className="font-body text-[14px] leading-[21px] text-on-surface-variant">
              Optimizes oversized images above 1600 px only for vision analysis while keeping the uploaded original image file completely untouched.
            </span>
          </div>
          <input
            type="checkbox"
            checked={settings.autoResizeUploads}
            onChange={(e) => {
              onUpdateSettings({
                ...settings,
                autoResizeUploads: e.target.checked,
              });
              showFeedback(
                e.target.checked
                  ? 'Auto-resize enabled for oversized analysis payloads (original file remains untouched)'
                  : 'Auto-resize disabled; full resolution sent to analysis'
              );
            }}
            className="w-5 h-5 rounded bg-surface-container-lowest border-outline-variant accent-[#5B4CE8] cursor-pointer shrink-0"
          />
        </label>
      </section>

      {/* Server-Side Gemini API Security & Quota Diagnostics */}
      <section className="rounded-lg bg-surface-container/80 backdrop-blur-md border border-outline-variant p-6 flex flex-col gap-4">
        <header className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-col gap-1">
            <h2 className="font-headline text-[20px] leading-[26px] font-semibold text-on-surface">
              API Capability, Security &amp; Quota Status
            </h2>
            <p className="font-body text-[14px] leading-[21px] text-on-surface-variant">
              API credentials remain exclusively in server-side environment variables and are never exposed to browser code or logs.
            </p>
          </div>
          <span
            className={`shrink-0 px-3 py-1 rounded-full bg-surface-container-high border font-mono text-[11px] leading-[16px] ${serverBadgeClass}`}
          >
            {serverRouteLabel}
          </span>
        </header>

        <div className="rounded bg-surface-container-lowest border border-outline-variant p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
          <div className="flex flex-col gap-1">
            <span className="font-mono text-[11px] text-outline">1. Gemini API Key</span>
            <span
              className={`font-mono text-[13px] font-semibold inline-flex items-center gap-1.5 ${
                apiHealth?.geminiConfigured ? 'text-success' : 'text-warning'
              }`}
            >
              {apiHealth?.geminiConfigured ? (
                <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              ) : (
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              )}
              <span>{apiHealth?.geminiConfigured ? 'Configured' : 'Missing'}</span>
            </span>
          </div>

          <div className="flex flex-col gap-1">
            <span className="font-mono text-[11px] text-outline">2. Gemini Vision</span>
            <span
              className={`font-mono text-[13px] font-semibold inline-flex items-center gap-1.5 ${
                apiHealth?.visionConnected ? 'text-success' : 'text-warning'
              }`}
            >
              {apiHealth?.visionConnected ? (
                <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              ) : (
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              )}
              <span>
                {apiHealth?.visionConnected
                  ? `Connected (${apiHealth.visionModel})`
                  : 'Offline'}
              </span>
            </span>
          </div>

          <div className="flex flex-col gap-1">
            <span className="font-mono text-[11px] text-outline">3. Model Availability</span>
            <span
              className={`font-mono text-[13px] font-semibold inline-flex items-center gap-1.5 ${
                apiHealth?.modelAvailable ? 'text-success' : 'text-warning'
              }`}
            >
              {apiHealth?.modelAvailable ? (
                <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              ) : (
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              )}
              <span>{apiHealth?.modelAvailable ? 'Available' : 'Unavailable'}</span>
            </span>
          </div>

          <div className="flex flex-col gap-1">
            <span className="font-mono text-[11px] text-outline">4. API Quota</span>
            <span
              className={`font-mono text-[13px] font-semibold tabular-nums ${
                apiHealth?.quotaStatus === 'available' ||
                (apiHealth?.visionConnected && apiHealth?.quotaStatus === 'unconfigured')
                  ? 'text-success'
                  : apiHealth?.quotaStatus === 'unknown' || apiHealth?.quotaStatus === 'unconfigured'
                    ? 'text-on-surface'
                    : 'text-warning'
              }`}
            >
              {apiHealth?.quotaStatus === 'available' ||
              (apiHealth?.visionConnected && apiHealth?.quotaStatus === 'unconfigured')
                ? 'Verified'
                : apiHealth?.quotaStatus === 'exhausted' || apiHealth?.quotaStatus === 'billing_required'
                  ? 'Exceeded'
                  : 'Unknown'}
            </span>
          </div>

          <div className="flex flex-col gap-1">
            <span className="font-mono text-[11px] text-outline">5. Backend</span>
            <span
              className={`font-mono text-[13px] font-semibold inline-flex items-center gap-1.5 ${
                apiHealth?.ok ? 'text-success' : 'text-error'
              }`}
            >
              {apiHealth?.ok ? (
                <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              ) : (
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              )}
              <span>{apiHealth?.ok ? 'Online' : 'Offline'}</span>
            </span>
          </div>
        </div>

        <div className="rounded bg-surface-container-lowest/70 border border-outline-variant px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-[12px] font-mono">
          <span className="text-outline">
            In-App Image Generation ({selectedImageCap.id}):
          </span>
          <span className={apiHealth?.imageGenerationAvailable ? 'text-success' : 'text-on-surface-variant'}>
            {selectedImageCap.id === 'none' && !apiHealth?.imageGenerationConfigured
              ? 'Image Generation Offline (Mode A & C active)'
              : apiHealth?.imageGenerationAvailable
                ? `Image Generation Available (${apiHealth.imageModel})`
                : `Image Generation Offline (${apiHealth?.quotaStatus || 'unverified'})`}
          </span>
        </div>

        {apiHealth?.statusMessage && (
          <div className="rounded bg-surface-container-lowest/80 border border-outline-variant px-3.5 py-2.5 text-[12px] font-mono text-on-surface-variant">
            {apiHealth.statusMessage}
          </div>
        )}

        <div className="rounded bg-surface-container-lowest border border-outline-variant p-4 grid grid-cols-1 sm:grid-cols-3 gap-4">
          <div className="flex flex-col gap-1">
            <span className="font-mono text-[11px] text-outline">Endpoints</span>
            <span className="font-mono text-[13px] text-on-surface">/api/analyze · /api/analyze-url · /api/vision-status</span>
          </div>
          <div className="flex flex-col gap-1">
            <span className="font-mono text-[11px] text-outline">Max Payload</span>
            <span className="font-mono text-[13px] text-on-surface tabular-nums">
              {apiHealth?.maxPayloadMb ?? 20} MB · {apiHealth?.timeoutSeconds ?? 90}s timeout
            </span>
          </div>
          <div className="flex flex-col gap-1">
            <span className="font-mono text-[11px] text-outline">Retry Policy</span>
            <span className="font-mono text-[13px] text-on-surface tabular-nums">
              {apiHealth?.retryPolicy ?? '2x exponential backoff (transient only)'}
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-outline-variant">
          <div className="text-[13px] font-mono">
            {connStatus ? (
              <span className={connStatus.ok ? 'text-success' : 'text-warning'}>
                {connStatus.message}
              </span>
            ) : (
              <span className="text-outline">
                Test both Vision API connectivity and Image Generation model quota live.
              </span>
            )}
          </div>
          <button
            type="button"
            disabled={testingConn}
            onClick={() => void handleTestConnection()}
            className="inline-flex items-center gap-2 px-4 py-2 rounded bg-surface-container-high border border-outline-variant text-on-surface text-[13px] font-semibold hover:border-primary disabled:opacity-50 transition-colors whitespace-nowrap"
          >
            {testingConn ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
                <span>Verifying Connection...</span>
              </>
            ) : (
              <>
                <Activity className="w-4 h-4 text-primary" aria-hidden="true" />
                <span>Verify Gemini Connection</span>
              </>
            )}
          </button>
        </div>
      </section>

      {/* Local Storage & IndexedDB Management */}
      <section className="rounded-lg bg-surface-container/80 backdrop-blur-md border border-outline-variant p-6 flex flex-col gap-4">
        <header className="flex flex-col gap-1">
          <h2 className="font-headline text-[20px] leading-[26px] font-semibold text-on-surface">
            Browser Storage (Local Storage &amp; IndexedDB)
          </h2>
          <p className="font-body text-[14px] leading-[21px] text-on-surface-variant">
            Manage cached image previews and saved prompt metadata ({storageStats.entryCount} saved{' '}
            {storageStats.entryCount === 1 ? 'analysis' : 'analyses'}).
          </p>
        </header>

        <div className="flex flex-col gap-2">
          <div className="flex items-center justify-between font-mono text-[11px]">
            <span className="text-on-surface-variant">IndexedDB Image Cache</span>
            <span className="text-on-surface tabular-nums">
              {formatMegabytes(storageStats.usedBytes)} / 250 MB
            </span>
          </div>
          <div className="w-full h-2 rounded-full bg-surface-container-lowest overflow-hidden">
            <div
              className="h-full rounded-full bg-gradient-to-r from-primary-container to-accent-blue transition-all duration-300"
              style={{ width: `${usedPct}%` }}
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-outline-variant">
          <div className="text-[13px] text-success flex items-center gap-1.5 min-h-[20px]">
            {feedback && (
              <>
                <Check className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span>{feedback}</span>
              </>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={handleExportSettings}
              className="inline-flex items-center gap-2 px-4 py-2 rounded bg-surface-container-high border border-outline-variant text-on-surface text-[14px] font-semibold hover:border-primary transition-colors whitespace-nowrap"
            >
              <Download className="w-4 h-4" aria-hidden="true" />
              <span>Export Settings</span>
            </button>
            <button
              type="button"
              disabled={clearing || storageStats.entryCount === 0}
              onClick={handleClear}
              className="inline-flex items-center gap-2 px-4 py-2 rounded bg-error-container text-on-error-container text-[14px] font-semibold hover:opacity-90 disabled:opacity-50 transition-opacity whitespace-nowrap"
            >
              <Trash2 className="w-4 h-4" aria-hidden="true" />
              <span>{clearing ? 'Clearing...' : 'Clear Image Cache'}</span>
            </button>
          </div>
        </div>
      </section>
    </main>
  );
}
