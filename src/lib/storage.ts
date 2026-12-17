import type {
  AnalysisGranularity,
  AppSettings,
  ImageGenModelId,
  ImageModelCapability,
  PrecisionControls,
  PromptHistoryEntry,
  ReconstructionMode,
  StudioSessionState,
  TargetModel,
  VisionModelId,
} from '../types/promptvision';

const SETTINGS_KEY = 'promptvision.settings.v2';
const LEGACY_SETTINGS_KEY = 'promptvision.settings.v1';
const METADATA_CACHE_KEY = 'promptvision.history_meta.v1';
const DB_NAME = 'promptvision_db';
const DB_VERSION = 1;
const STORE_NAME = 'prompt_images';

export const STORAGE_QUOTA_BYTES = 250 * 1024 * 1024; // 250 MB

export const TARGET_MODELS: TargetModel[] = [
  'General AI Image Generators',
  'Midjourney v6.1',
  'Flux.1 Pro',
  'Stable Diffusion XL',
  'DALL-E 3',
];

export const GRANULARITY_OPTIONS: AnalysisGranularity[] = [
  'Maximum Micro-Detail (7-Layer)',
  'Balanced Detail',
];

export const VISION_MODELS: Array<{ id: VisionModelId; label: string; notes: string }> = [
  {
    id: 'auto',
    label: 'Server Default (GEMINI_MODEL Env Var)',
    notes: 'Uses the server-configured GEMINI_MODEL (defaults to gemini-3.5-flash-lite with automatic vision fallback). Recommended for Vercel deployments.',
  },
  {
    id: 'gemini-3.5-flash-lite',
    label: 'Gemini 3.5 Flash Lite (Vision Analysis)',
    notes: 'Fast multimodal vision & structured OCR/JSON extraction (analysis only; does not generate images).',
  },
  {
    id: 'gemini-3.8-flash',
    label: 'Gemini 3.8 Flash (Vision Analysis)',
    notes: 'Balanced speed and reasoning multimodal vision model (analysis only; does not generate images).',
  },
  {
    id: 'gemini-4-hydrogen',
    label: 'Gemini 4 Hydrogen (Vision Analysis)',
    notes: 'Frontier multimodal vision & reasoning model (analysis only; does not generate images).',
  },
];

export const IMAGE_GEN_MODELS: ImageModelCapability[] = [
  {
    id: 'none',
    label: 'Offline / External Workflow Only (Mode A & C)',
    supportsImageGeneration: false,
    supportsImageToImage: false,
    supportsMaskEditing: false,
    requiresPaidKey: false,
    notes: 'Uses PromptVision for Vision Analysis + downloadable Prompt & Reference packages without requiring a paid image-generation model.',
  },
  {
    id: 'gemini-nano-banana-2.1',
    label: 'Gemini Nano Banana 2.1 (Paid Key)',
    supportsImageGeneration: true,
    supportsImageToImage: true,
    supportsMaskEditing: true,
    requiresPaidKey: true,
    notes: 'Native image generation & reference-conditioned editing model. Requires a billing-enabled Gemini API key.',
  },
  {
    id: 'gemini-3.1-flash-lite-image',
    label: 'Gemini 3.1 Flash Lite Image (Paid Key)',
    supportsImageGeneration: true,
    supportsImageToImage: true,
    supportsMaskEditing: true,
    requiresPaidKey: true,
    notes: 'Supports reference-conditioned image-to-image reconstruction with reference + mask guidance. Requires a billing-enabled Gemini API key.',
  },
  {
    id: 'gemini-nano-banana-3',
    label: 'Gemini Nano Banana 3 (Paid Key · Hard Mask + High Res)',
    supportsImageGeneration: true,
    supportsImageToImage: true,
    supportsMaskEditing: true,
    requiresPaidKey: true,
    notes: 'High-resolution reference-conditioned generation with binary hard-mask inpainting (v1beta). Requires a billing-enabled Gemini API key.',
  },
  {
    id: 'gemini-3-pro-image',
    label: 'Gemini 3 Pro Image (Paid Key)',
    supportsImageGeneration: true,
    supportsImageToImage: true,
    supportsMaskEditing: true,
    requiresPaidKey: true,
    notes: 'Pro reference-conditioned image generation. Requires a billing-enabled Gemini API key.',
  },
  {
    id: 'gemini-3.5-flash-lite',
    label: 'Gemini 3.5 Flash Lite (Vision Only — No Image Gen)',
    supportsImageGeneration: false,
    supportsImageToImage: false,
    supportsMaskEditing: false,
    requiresPaidKey: false,
    notes: 'Vision analysis model only. Cannot generate or edit images; Mode B generation is disabled when selected.',
  },
];

export function getImageModelCapability(modelId?: string | null): ImageModelCapability {
  return (
    IMAGE_GEN_MODELS.find((m) => m.id === modelId) ||
    IMAGE_GEN_MODELS.find((m) => m.id === 'none')!
  );
}

export const DEFAULT_PRECISION_CONTROLS: PrecisionControls = {
  textAccuracy: 100,
  objectPositionAccuracy: 100,
  colorAccuracy: 100,
  typographyAccuracy: 100,
  compositionAccuracy: 100,
  backgroundAccuracy: 100,
  referenceStrength: 95,
  transformationStrength: 5,
  aspectRatioLock: true,
  ocrVerification: true,
  maxCorrectionAttempts: 2,
};

export const DEFAULT_SETTINGS: AppSettings = {
  defaultTargetModel: 'General AI Image Generators',
  analysisGranularity: 'Maximum Micro-Detail (7-Layer)',
  autoResizeUploads: true,
  defaultReconstructionMode: 'reference',
  visionModel: 'auto',
  imageGenModel: 'none',
};

export function createDefaultStudioSession(settings: AppSettings): StudioSessionState {
  return {
    reconstructionMode: settings.defaultReconstructionMode || 'reference',
    precisionControls: { ...DEFAULT_PRECISION_CONTROLS },
    focusNotes: '',
    reconstructedImageUrl: null,
    correctedImageUrl: null,
    comparisonImageUrl: null,
    comparisonMetrics: null,
    diffReport: null,
    correctionHistory: [],
    croppedRegions: [],
    savedEntryId: null,
  };
}

export function loadSettings(): AppSettings {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY) || localStorage.getItem(LEGACY_SETTINGS_KEY);
    if (!raw) return DEFAULT_SETTINGS;
    const isLegacy = !localStorage.getItem(SETTINGS_KEY);
    const parsed = JSON.parse(raw) as Partial<AppSettings>;
    const migrated: AppSettings = {
      defaultTargetModel: TARGET_MODELS.includes(parsed.defaultTargetModel as TargetModel)
        ? (parsed.defaultTargetModel as TargetModel)
        : DEFAULT_SETTINGS.defaultTargetModel,
      analysisGranularity: GRANULARITY_OPTIONS.includes(
        parsed.analysisGranularity as AnalysisGranularity
      )
        ? (parsed.analysisGranularity as AnalysisGranularity)
        : DEFAULT_SETTINGS.analysisGranularity,
      autoResizeUploads:
        typeof parsed.autoResizeUploads === 'boolean'
          ? parsed.autoResizeUploads
          : DEFAULT_SETTINGS.autoResizeUploads,
      defaultReconstructionMode: ['exact', 'reference', 'precision'].includes(
        parsed.defaultReconstructionMode as ReconstructionMode
      )
        ? (parsed.defaultReconstructionMode as ReconstructionMode)
        : DEFAULT_SETTINGS.defaultReconstructionMode,
      visionModel: isLegacy
        ? DEFAULT_SETTINGS.visionModel
        : VISION_MODELS.some((m) => m.id === parsed.visionModel)
          ? (parsed.visionModel as VisionModelId)
          : DEFAULT_SETTINGS.visionModel,
      imageGenModel: isLegacy
        ? DEFAULT_SETTINGS.imageGenModel
        : IMAGE_GEN_MODELS.some((m) => m.id === parsed.imageGenModel)
          ? (parsed.imageGenModel as ImageGenModelId)
          : DEFAULT_SETTINGS.imageGenModel,
    };
    if (isLegacy) {
      saveSettings(migrated);
    }
    return migrated;
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export function saveSettings(settings: AppSettings): void {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    // Ignore storage quota exceptions cleanly
  }
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB is unavailable in this browser.'));
      return;
    }
    const request = indexedDB.open(DB_NAME, DB_VERSION);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        const store = db.createObjectStore(STORE_NAME, { keyPath: 'id' });
        store.createIndex('analyzedAt', 'analyzedAt', { unique: false });
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error || new Error('Failed to open IndexedDB.'));
  });
}

function syncMetadataIndex(entries: PromptHistoryEntry[]): void {
  try {
    const slim = entries.map(
      ({
        previewDataUrl: _preview,
        originalDataUrl: _original,
        reconstructedImageUrl: _reconstructed,
        ...meta
      }) => meta
    );
    localStorage.setItem(METADATA_CACHE_KEY, JSON.stringify(slim));
  } catch {
    // Ignore localStorage quota exceptions
  }
}

export async function savePromptEntry(entry: PromptHistoryEntry): Promise<void> {
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).put(entry);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error || new Error('Failed to save prompt entry.'));
  });
  db.close();
  const all = await getAllPromptEntries();
  syncMetadataIndex(all);
}

export async function getAllPromptEntries(): Promise<PromptHistoryEntry[]> {
  try {
    const db = await openDb();
    const entries = await new Promise<PromptHistoryEntry[]>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => {
        const list = (req.result as PromptHistoryEntry[]) || [];
        list.sort(
          (a, b) => new Date(b.analyzedAt).getTime() - new Date(a.analyzedAt).getTime()
        );
        resolve(list);
      };
      req.onerror = () => reject(req.error || new Error('Failed to load prompt entries.'));
    });
    db.close();
    return entries;
  } catch {
    return [];
  }
}

export async function deletePromptEntry(id: string): Promise<void> {
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error || new Error('Failed to delete prompt entry.'));
  });
  db.close();
  const all = await getAllPromptEntries();
  syncMetadataIndex(all);
}

export async function clearImageCache(): Promise<void> {
  try {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error || new Error('Failed to clear IndexedDB cache.'));
    });
    db.close();
  } finally {
    localStorage.removeItem(METADATA_CACHE_KEY);
  }
}

export async function getStorageStats(): Promise<{
  usedBytes: number;
  entryCount: number;
  quotaBytes: number;
}> {
  const entries = await getAllPromptEntries();
  let usedBytes = 0;
  for (const item of entries) {
    const serialized = JSON.stringify(item);
    usedBytes += new Blob([serialized]).size;
  }
  return {
    usedBytes,
    entryCount: entries.length,
    quotaBytes: STORAGE_QUOTA_BYTES,
  };
}

export function formatMegabytes(bytes: number): string {
  const mb = bytes / (1024 * 1024);
  return `${mb.toFixed(1)} MB`;
}
