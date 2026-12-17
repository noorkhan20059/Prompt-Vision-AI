import { useCallback, useEffect, useState } from 'react';
import { AboutPage } from './components/AboutPage';
import { GeneratePromptPage } from './components/GeneratePromptPage';
import { Header } from './components/Header';
import { HistoryPage } from './components/HistoryPage';
import { HomePage } from './components/HomePage';
import { SettingsPage } from './components/SettingsPage';

import { fetchApiHealth } from './lib/apiClient';
import { loadSampleImageAsset, normalizeImageMimeType } from './lib/imageUtils';
import { stripRedundantIntroFromPrompt } from './lib/specSchema';
import {
  clearImageCache,
  createDefaultStudioSession,
  deletePromptEntry,
  getAllPromptEntries,
  getStorageStats,
  loadSettings,
  savePromptEntry,
  saveSettings,
  STORAGE_QUOTA_BYTES,
} from './lib/storage';
import type {
  ApiHealthStatus,
  AppPage,
  AppSettings,
  LoadedImageAsset,
  PromptAnalysisResult,
  PromptHistoryEntry,
  SampleShowcaseItem,
  StudioSessionState,
} from './types/promptvision';

const VALID_PAGES: AppPage[] = ['home', 'generate', 'history', 'about', 'settings'];

function parseHashPage(): AppPage {
  const hash = window.location.hash.replace('#', '') as AppPage;
  return VALID_PAGES.includes(hash) ? hash : 'home';
}

export default function App() {
  const [currentPage, setCurrentPage] = useState<AppPage>(() => parseHashPage());
  const [settings, setSettings] = useState<AppSettings>(() => loadSettings());
  const [apiHealth, setApiHealth] = useState<ApiHealthStatus | null>(null);
  const [historyEntries, setHistoryEntries] = useState<PromptHistoryEntry[]>([]);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [storageStats, setStorageStats] = useState({
    usedBytes: 0,
    entryCount: 0,
    quotaBytes: STORAGE_QUOTA_BYTES,
  });

  // Active Generate Studio session state (persists across tab switches)
  const [loadedImage, setLoadedImage] = useState<LoadedImageAsset | null>(null);
  const [analysisResult, setAnalysisResult] = useState<PromptAnalysisResult | null>(null);
  const [studioSession, setStudioSession] = useState<StudioSessionState>(() =>
    createDefaultStudioSession(loadSettings())
  );

  const navigate = useCallback((page: AppPage) => {
    setCurrentPage(page);
    if (window.location.hash !== `#${page}`) {
      window.location.hash = page;
    }
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, []);

  useEffect(() => {
    const onHashChange = () => {
      setCurrentPage(parseHashPage());
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  const refreshStorage = useCallback(async () => {
    setHistoryLoading(true);
    try {
      const [entries, stats] = await Promise.all([
        getAllPromptEntries(),
        getStorageStats(),
      ]);
      setHistoryEntries(entries);
      setStorageStats(stats);
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshStorage();
  }, [refreshStorage]);

  const refreshApiHealth = useCallback(
    async (overrideSettings?: AppSettings) => {
      const activeSettings = overrideSettings || settings;
      try {
        const data = await fetchApiHealth({
          visionModel: activeSettings.visionModel,
          imageModel: activeSettings.imageGenModel,
        });
        setApiHealth(data);
        return data;
      } catch {
        const offline: ApiHealthStatus = {
          ok: false,
          backendOnline: false,
          apiKeyConfigured: false,
          geminiConfigured: false,
          visionConnected: false,
          modelAvailable: false,
          visionModel: activeSettings.visionModel,
          visionError: 'Unable to reach PromptVision API server.',
          statusLabel: 'Backend Offline',
          imageGenerationConfigured: false,
          imageGenerationAvailable: false,
          imageModel: activeSettings.imageGenModel,
          imageModelSupported: false,
          imageModelSupportsMask: false,
          imageModelRequiresPaidKey: false,
          quotaStatus: 'unknown',
          statusMessage: 'Unable to reach PromptVision API server.',
          model: activeSettings.visionModel,
          maxPayloadMb: 20,
          timeoutSeconds: 60,
          retryPolicy: '2x exponential backoff',
        };
        setApiHealth(offline);
        return offline;
      }
    },
    [settings]
  );

  useEffect(() => {
    void refreshApiHealth();
  }, [refreshApiHealth]);

  const handleUpdateSettings = (next: AppSettings) => {
    setSettings(next);
    saveSettings(next);
    void refreshApiHealth(next);
  };

  const handleSaveToHistory = async (entry: PromptHistoryEntry) => {
    await savePromptEntry(entry);
    await refreshStorage();
  };

  const handleDeleteEntry = async (id: string) => {
    await deletePromptEntry(id);
    await refreshStorage();
  };

  const handleClearCache = async () => {
    await clearImageCache();
    await refreshStorage();
  };

  const handleSelectSample = async (sample: SampleShowcaseItem) => {
    navigate('generate');
    try {
      const asset = await loadSampleImageAsset(sample, settings.autoResizeUploads);
      setLoadedImage(asset);
      setAnalysisResult(null);
      setStudioSession((prev) => ({
        ...createDefaultStudioSession(settings),
        reconstructionMode: prev.reconstructionMode,
      }));
    } catch {
      // Errors surface cleanly inside GeneratePromptPage
    }
  };

  const handleImageLoadedAndAnalyzed = (asset: LoadedImageAsset, result: PromptAnalysisResult) => {
    setLoadedImage(asset);
    setAnalysisResult(result);
    setStudioSession((prev) => ({
      ...createDefaultStudioSession(settings),
      reconstructionMode: result.reconstructionMode || prev.reconstructionMode || 'reference',
    }));
  };

  const handleLoadFromHistory = (entry: PromptHistoryEntry) => {
    const restoredDataUrl = entry.originalDataUrl || entry.previewDataUrl;
    const headerMime = restoredDataUrl.match(/^data:([^;]+);base64,/i)?.[1];
    const restoredMime = normalizeImageMimeType(
      entry.originalMimeType || headerMime || 'image/jpeg'
    );
    const commaIdx = restoredDataUrl.indexOf(',');
    const base64 = commaIdx >= 0 ? restoredDataUrl.slice(commaIdx + 1) : restoredDataUrl;

    setLoadedImage({
      fileName: entry.imageName,
      mimeType: restoredMime,
      base64,
      dataUrl: restoredDataUrl,
      originalDataUrl: restoredDataUrl,
      originalMimeType: restoredMime,
      originalSizeBytes: entry.imageBytes,
      previewDataUrl: entry.previewDataUrl,
      imageHash: entry.imageHash,
      spatialColorMap: entry.structuredSpec?.spatialColorMap,
      width: entry.imageWidth,
      height: entry.imageHeight,
      originalWidth: entry.imageWidth,
      originalHeight: entry.imageHeight,
      wasResized: false,
      sizeBytes: entry.imageBytes,
      aspectRatio: entry.aspectRatio,
    });
    setAnalysisResult({
      title: entry.title,
      masterPrompt: stripRedundantIntroFromPrompt(entry.masterPrompt),
      negativePrompt: entry.negativePrompt,
      suggestedAspectRatio: entry.suggestedAspectRatio,
      keywords: entry.keywords,
      extractedText: entry.extractedText || [],
      boundingBoxes: entry.boundingBoxes || [],
      structuredSpec: entry.structuredSpec,
      layers: entry.layers,
      targetModel: entry.targetModel,
      granularity: entry.granularity,
      reconstructionMode: entry.reconstructionMode,
      imageHash: entry.imageHash,
      analyzedAt: entry.analyzedAt,
    });
    setStudioSession((prev) => ({
      ...prev,
      reconstructionMode: entry.reconstructionMode || prev.reconstructionMode || 'reference',
      reconstructedImageUrl: entry.reconstructedImageUrl || null,
      correctedImageUrl: entry.correctedImageUrl || null,
      comparisonImageUrl: entry.correctedImageUrl || entry.reconstructedImageUrl || null,
      comparisonMetrics: null,
      diffReport: null,
      correctionHistory: [],
      croppedRegions: [],
      savedEntryId: entry.id,
    }));
    navigate('generate');
  };

  return (
    <div className="min-h-screen flex flex-col bg-surface text-on-surface">
      <Header
        currentPage={currentPage}
        onNavigate={navigate}
        apiHealth={apiHealth}
      />

      {currentPage === 'home' && (
        <HomePage
          onNavigate={navigate}
          onSelectSample={(sample) => void handleSelectSample(sample)}
          historyCount={historyEntries.length}
        />
      )}

      {currentPage === 'generate' && (
        <GeneratePromptPage
          settings={settings}
          apiHealth={apiHealth}
          onRefreshHealth={() => refreshApiHealth()}
          loadedImage={loadedImage}
          onImageLoaded={setLoadedImage}
          analysisResult={analysisResult}
          onAnalysisComplete={setAnalysisResult}
          studioSession={studioSession}
          onStudioSessionChange={setStudioSession}
          onSaveToHistory={handleSaveToHistory}
          onNavigateHistory={() => navigate('history')}
          onNavigateSettings={() => navigate('settings')}
        />
      )}


      {currentPage === 'history' && (
        <HistoryPage
          entries={historyEntries}
          isLoading={historyLoading}
          onDeleteEntry={handleDeleteEntry}
          onLoadInStudio={handleLoadFromHistory}
          onNavigateGenerate={() => navigate('generate')}
        />
      )}

      {currentPage === 'about' && <AboutPage onNavigate={navigate} />}

      {currentPage === 'settings' && (
        <SettingsPage
          settings={settings}
          onUpdateSettings={handleUpdateSettings}
          apiHealth={apiHealth}
          onRefreshHealth={() => refreshApiHealth()}
          storageStats={storageStats}
          onClearCache={handleClearCache}
        />
      )}
    </div>
  );
}
