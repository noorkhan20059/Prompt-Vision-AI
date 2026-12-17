import { useState } from 'react';
import { AlertTriangle, CheckCircle2, Menu, X } from 'lucide-react';
import type { ApiHealthStatus, AppPage } from '../types/promptvision';

interface HeaderProps {
  currentPage: AppPage;
  onNavigate: (page: AppPage) => void;
  apiHealth: ApiHealthStatus | null;
}

const NAV_ITEMS: Array<{ id: AppPage; label: string }> = [
  { id: 'home', label: 'Home' },
  { id: 'generate', label: 'Generate Prompt' },
  { id: 'history', label: 'History' },
  { id: 'about', label: 'About' },
  { id: 'settings', label: 'Settings' },
];

export function Header({ currentPage, onNavigate, apiHealth }: HeaderProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const handleNav = (page: AppPage) => {
    onNavigate(page);
    setMobileMenuOpen(false);
  };

  const visionOk = Boolean(apiHealth?.ok && apiHealth?.geminiConfigured && apiHealth?.visionConnected);
  const isMissingKey = Boolean(apiHealth?.ok && !apiHealth?.geminiConfigured);

  const imageStatusLabel =
    !apiHealth || !apiHealth.ok
      ? 'Image Generation Offline'
      : apiHealth.imageGenerationAvailable
        ? 'Image Generation Available'
        : apiHealth.quotaStatus === 'exhausted' || apiHealth.quotaStatus === 'billing_required'
          ? 'Image Gen: Quota/Billing'
          : apiHealth.quotaStatus === 'invalid_key'
            ? 'Image Gen: Key Invalid'
            : apiHealth.quotaStatus === 'unsupported_model' && apiHealth.imageModel !== 'none'
              ? 'Image Gen: Unsupported'
              : 'Image Generation Offline';

  const imageStatusClass =
    apiHealth?.imageGenerationAvailable
      ? 'border-success/40 text-success'
      : apiHealth?.quotaStatus === 'exhausted' ||
          apiHealth?.quotaStatus === 'billing_required' ||
          apiHealth?.quotaStatus === 'invalid_key' ||
          (apiHealth?.quotaStatus === 'unsupported_model' && apiHealth?.imageModel !== 'none')
        ? 'border-warning/40 text-warning'
        : 'border-outline-variant text-on-surface-variant';

  return (
    <header className="sticky top-0 z-30 border-b border-outline-variant bg-surface-container-lowest/90 backdrop-blur-md">
      <div className="max-w-[1360px] mx-auto px-6 h-16 flex items-center justify-between gap-6">
        <a
          href="#home"
          onClick={(e) => {
            e.preventDefault();
            handleNav('home');
          }}
          className="flex items-center gap-3 shrink-0 whitespace-nowrap"
        >
          <span
            className="w-9 h-9 rounded-md bg-gradient-to-br from-primary-container to-accent-blue flex items-center justify-center text-on-primary-container shrink-0"
            aria-hidden="true"
          >
            <svg viewBox="0 0 24 24" className="w-5 h-5 fill-current">
              <path d="M12 2L14.4 9.6L22 12L14.4 14.4L12 22L9.6 14.4L2 12L9.6 9.6L12 2Z" />
            </svg>
          </span>
          <span className="font-headline text-[20px] leading-[26px] font-semibold text-on-surface tracking-tight whitespace-nowrap">
            PromptVision AI
          </span>
        </a>

        <nav aria-label="Primary navigation" className="hidden md:flex items-center gap-1">
          {NAV_ITEMS.map((item) => {
            const active = currentPage === item.id;
            return (
              <a
                key={item.id}
                href={`#${item.id}`}
                aria-current={active ? 'page' : undefined}
                onClick={(e) => {
                  e.preventDefault();
                  handleNav(item.id);
                }}
                className={`px-4 py-2 rounded text-[14px] leading-[20px] font-semibold whitespace-nowrap shrink-0 transition-colors duration-150 ${
                  active
                    ? 'bg-surface-container-high text-primary border border-outline-variant'
                    : 'text-on-surface-variant hover:text-on-surface hover:bg-surface-container-high border border-transparent'
                }`}
              >
                {item.label}
              </a>
            );
          })}
        </nav>

        <div className="flex items-center gap-2 shrink-0">
          {apiHealth === null ? (
            <span className="hidden sm:inline-flex items-center gap-1.5 text-[12px] font-mono text-outline whitespace-nowrap">
              Checking API...
            </span>
          ) : (
            <div className="hidden lg:flex items-center gap-2">
              {visionOk ? (
                <span
                  role="status"
                  title={`Vision Online (${apiHealth?.visionModel})`}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-surface-container-high border border-success/40 text-success font-mono text-[11px] leading-[16px] whitespace-nowrap"
                >
                  <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>Vision Online</span>
                </span>
              ) : isMissingKey ? (
                <span
                  role="status"
                  title={apiHealth?.visionError || 'GEMINI_API_KEY missing on server'}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-surface-container-high border border-warning/40 text-warning font-mono text-[11px] leading-[16px] whitespace-nowrap"
                >
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>Vision Offline · Key Missing</span>
                </span>
              ) : (
                <span
                  role="status"
                  title={apiHealth?.visionError || apiHealth?.statusMessage || 'Vision service offline'}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-surface-container-high border border-error/40 text-error font-mono text-[11px] leading-[16px] whitespace-nowrap"
                >
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>Vision Offline</span>
                </span>
              )}

              <button
                type="button"
                onClick={() => handleNav('settings')}
                title={apiHealth.statusMessage || 'Open API & Model settings'}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-surface-container-high border font-mono text-[11px] leading-[16px] whitespace-nowrap transition-colors hover:border-primary ${imageStatusClass}`}
              >
                <span>{imageStatusLabel}</span>
              </button>
            </div>
          )}

          <button
            type="button"
            aria-label={mobileMenuOpen ? 'Close navigation menu' : 'Open navigation menu'}
            aria-expanded={mobileMenuOpen}
            onClick={() => setMobileMenuOpen((prev) => !prev)}
            className="md:hidden inline-flex items-center justify-center w-10 h-10 rounded bg-surface-container-high border border-outline-variant text-on-surface hover:border-primary transition-colors"
          >
            {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>
      </div>

      {mobileMenuOpen && (
        <nav
          aria-label="Mobile navigation"
          className="md:hidden border-t border-outline-variant bg-surface-container-low px-6 py-3 flex flex-col gap-1"
        >
          {NAV_ITEMS.map((item) => {
            const active = currentPage === item.id;
            return (
              <a
                key={item.id}
                href={`#${item.id}`}
                aria-current={active ? 'page' : undefined}
                onClick={(e) => {
                  e.preventDefault();
                  handleNav(item.id);
                }}
                className={`px-4 py-2.5 rounded text-[14px] font-semibold transition-colors ${
                  active
                    ? 'bg-surface-container-high text-primary border border-outline-variant'
                    : 'text-on-surface-variant hover:text-on-surface hover:bg-surface-container-high'
                }`}
              >
                {item.label}
              </a>
            );
          })}
        </nav>
      )}
    </header>
  );
}
