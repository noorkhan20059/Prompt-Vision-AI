import { useCallback, useEffect, useRef, useState } from 'react';
import type { Dispatch, SetStateAction } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  Archive,
  BookmarkCheck,
  Check,
  CheckCircle2,
  ClipboardCheck,
  Copy,
  Crosshair,
  Download,
  Eye,
  FileDown,
  Image as ImageIcon,
  ImagePlus,
  Layers,
  Link2,
  Loader2,
  RefreshCw,
  ScanEye,
  Settings,
  Sliders,
  Sparkles,
  Upload,
  Wand2,
  X,
} from 'lucide-react';
import {
  analyzeImageRequest,
  ApiClientError,
  fetchImageFromUrlRequest,
  reconstructReferenceImageRequest,
  reformatPromptRequest,
  verifyVisualDiffRequest,
} from '../lib/apiClient';
import {
  base64ToUint8Array,
  copyImageDataUrlAsPng,
  downloadOriginalReferenceAsset,
  downloadPromptReferencePackageZip,
  encodeImageDataUrlForApi,
  extractOriginalImagePayload,
  loadSampleImageAsset,
  processImageBlob,
  SHOWCASE_SAMPLES,
} from '../lib/imageUtils';
import {
  buildLayeredSvgDocument,
  computeTextNodeLayout,
  renderLayeredCompositePng,
} from '../lib/layeredCompositor';
import {
  enrichSpecWithMeasuredPixels,
  extractCroppedReferenceRegions,
  samplePixelAtCoordinates,
} from '../lib/pixelVision';
import {
  getImageModelCapability,
  GRANULARITY_OPTIONS,
  TARGET_MODELS,
} from '../lib/storage';
import { stripRedundantIntroFromPrompt } from '../lib/specSchema';
import {
  alignAndPreserveOriginalTextPixels,
  computeVisualComparisonMetrics,
} from '../lib/visualDiff';
import type {
  AnalysisGranularity,
  AnalysisStageId,
  ApiHealthStatus,
  AppSettings,
  ComparisonMetrics,
  CorrectionPassRecord,
  LoadedImageAsset,
  PrecisionControls,
  PromptAnalysisResult,
  PromptHistoryEntry,
  ReconstructionMode,
  SampledPixelInfo,
  SampleShowcaseItem,
  StructuredTypographySpec,
  StudioSessionState,
  TargetModel,
  VisualDiffReport,
} from '../types/promptvision';

interface GeneratePromptPageProps {
  settings: AppSettings;
  apiHealth: ApiHealthStatus | null;
  onRefreshHealth?: () => Promise<ApiHealthStatus>;
  loadedImage: LoadedImageAsset | null;
  onImageLoaded: (asset: LoadedImageAsset | null) => void;
  analysisResult: PromptAnalysisResult | null;
  onAnalysisComplete: (result: PromptAnalysisResult | null) => void;
  studioSession: StudioSessionState;
  onStudioSessionChange: Dispatch<SetStateAction<StudioSessionState>>;
  onSaveToHistory: (entry: PromptHistoryEntry) => Promise<void>;
  onNavigateHistory: () => void;
  onNavigateSettings: () => void;
}

const PROGRESS_STEPS: Array<{ id: AnalysisStageId; label: string }> = [
  { id: 'uploading', label: '1. Uploading image' },
  { id: 'structure', label: '2. Analyzing visual structure' },
  { id: 'text_colors', label: '3. Extracting text and colors' },
  { id: 'coordinates', label: '4. Mapping object coordinates' },
  { id: 'specification', label: '5. Building reconstruction specification' },
  { id: 'prompting', label: '6. Generating reconstruction' },
  { id: 'comparing', label: '7. Comparing results' },
];

type ComparisonViewMode = 'side-by-side' | 'slider' | 'overlay' | 'boxes' | 'heatmap' | 'mask';
type ExternalPlatformId = 'chatgpt' | 'gemini' | 'flux' | 'midjourney';

const EXTERNAL_PLATFORM_GUIDES: Record<
  ExternalPlatformId,
  { label: string; tip: string; attachStep: string }
> = {
  chatgpt: {
    label: 'ChatGPT',
    tip: 'ChatGPT Image Generation requires the original PNG/JPG file uploaded directly in the message box—clipboard text copy cannot transfer the image.',
    attachStep: 'STEP 3: Open ChatGPT, click the (+) attach button, and upload the downloaded original reference image first.',
  },
  gemini: {
    label: 'Gemini',
    tip: 'Upload the untouched original image alongside the prompt so Gemini treats the file as the primary visual source.',
    attachStep: 'STEP 3: Open Gemini, click Add Files / Upload Image, and attach the downloaded original reference image.',
  },
  flux: {
    label: 'Flux / SDXL',
    tip: 'Pass the untouched original image into your Img2Img / ControlNet / Reference input at high reference strength (0.80–0.95).',
    attachStep: 'STEP 3: Open Flux / SDXL Img2Img or ControlNet and load the downloaded original image as the reference input.',
  },
  midjourney: {
    label: 'Midjourney',
    tip: 'Attach or link the original reference image as an image prompt / Omni-Reference (--iw 2) together with the copied text.',
    attachStep: 'STEP 3: Upload the original reference image in Midjourney / Discord and include it as the reference image prompt.',
  },
};

function buildPromptWithReferenceInstructions(promptText: string): string {
  const instructionsHeader = [
    '[ATTACH ORIGINAL REFERENCE IMAGE BEFORE RUNNING]',
    'IMPORTANT FOR CHATGPT / AI IMAGE GENERATORS:',
    '1. Do NOT generate from text alone — standard text clipboard paste cannot attach binary images.',
    '2. Upload/attach the untouched ORIGINAL reference image downloaded from PromptVision AI into your message composer first.',
    '3. Keep this reconstruction prompt paired with that attached reference image so exact composition, object coordinates, typography, and colors are preserved.',
  ].join('\n');
  return `${instructionsHeader}\n\n${promptText.trim()}`;
}

export function GeneratePromptPage({
  settings,
  apiHealth,
  onRefreshHealth,
  loadedImage,
  onImageLoaded,
  analysisResult,
  onAnalysisComplete,
  studioSession,
  onStudioSessionChange,
  onSaveToHistory,
  onNavigateHistory,
  onNavigateSettings,
}: GeneratePromptPageProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const compareInputRef = useRef<HTMLInputElement>(null);
  const analyzeAbortRef = useRef<AbortController | null>(null);
  const reconstructingLockRef = useRef(false);

  const imageGenCap = getImageModelCapability(settings.imageGenModel);

  const reconstructionMode = studioSession.reconstructionMode;
  const precisionControls = studioSession.precisionControls;
  const focusNotes = studioSession.focusNotes;
  const reconstructedImageUrl = studioSession.reconstructedImageUrl;
  const correctedImageUrl = studioSession.correctedImageUrl || null;
  const comparisonImageUrl = studioSession.comparisonImageUrl;
  const comparisonMetrics = studioSession.comparisonMetrics;
  const diffReport = studioSession.diffReport;
  const correctionHistory = studioSession.correctionHistory || [];
  const croppedRegions = studioSession.croppedRegions || [];
  const savedEntryId = studioSession.savedEntryId;

  const setReconstructionMode = (nextMode: ReconstructionMode) =>
    onStudioSessionChange((prev) => ({ ...prev, reconstructionMode: nextMode }));
  const setPrecisionControls = (nextControls: PrecisionControls) =>
    onStudioSessionChange((prev) => ({ ...prev, precisionControls: nextControls }));
  const setFocusNotes = (nextNotes: string) =>
    onStudioSessionChange((prev) => ({ ...prev, focusNotes: nextNotes }));
  const setComparisonImageUrl = (url: string | null) =>
    onStudioSessionChange((prev) => ({ ...prev, comparisonImageUrl: url }));
  const setComparisonMetrics = (metrics: ComparisonMetrics | null) =>
    onStudioSessionChange((prev) => ({ ...prev, comparisonMetrics: metrics }));
  const setDiffReport = (report: VisualDiffReport | null) =>
    onStudioSessionChange((prev) => ({ ...prev, diffReport: report }));
  const setSavedEntryId = (id: string | null) =>
    onStudioSessionChange((prev) => ({ ...prev, savedEntryId: id }));

  const [targetModel, setTargetModel] = useState<TargetModel>(settings.defaultTargetModel);
  const [granularity, setGranularity] = useState<AnalysisGranularity>(
    settings.analysisGranularity
  );

  const [isDragging, setIsDragging] = useState(false);
  const [isPreparingImage, setIsPreparingImage] = useState(false);
  const [imageUrlInput, setImageUrlInput] = useState('');
  const [isFetchingUrl, setIsFetchingUrl] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [currentStage, setCurrentStage] = useState<AnalysisStageId>('uploading');
  const [elapsedSeconds, setElapsedSeconds] = useState<number>(0);
  const [lastDurationMs, setLastDurationMs] = useState<number | null>(null);
  const [isReformatting, setIsReformatting] = useState(false);
  const [isReconstructing, setIsReconstructing] = useState(false);
  const [reconstructElapsedSeconds, setReconstructElapsedSeconds] = useState<number>(0);
  const [reconstructStatusText, setReconstructStatusText] = useState<string | null>(null);
  const [reconstructMetadata, setReconstructMetadata] = useState<{
    model: string;
    referenceBytes: number;
    referenceDimensions: string;
    aspectRatioUsed: string;
    conditioningSummary?: string;
    referenceCropsCount?: number;
    maskUsed?: boolean;
  } | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [errorCode, setErrorCode] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);
  const [externalPlatform, setExternalPlatform] = useState<ExternalPlatformId>('chatgpt');
  const [packageStatusMsg, setPackageStatusMsg] = useState<string | null>(null);

  const [editablePrompt, setEditablePrompt] = useState('');
  const [editableNegative, setEditableNegative] = useState('');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [showAttachHint, setShowAttachHint] = useState(false);
  const [showOverlayBoxes, setShowOverlayBoxes] = useState(false);
  const [showLogicalRegionsOverlay, setShowLogicalRegionsOverlay] = useState(false);
  const [colorSamplerActive, setColorSamplerActive] = useState(false);
  const [sampledPixel, setSampledPixel] = useState<SampledPixelInfo | null>(null);

  // Hybrid Layered SVG / Typography state
  const [editableTextLayers, setEditableTextLayers] = useState<StructuredTypographySpec[]>([]);
  const [layerShowArtwork, setLayerShowArtwork] = useState(true);
  const [layerShowUiBoxes, setLayerShowUiBoxes] = useState(false);
  const [layerShowTypography, setLayerShowTypography] = useState(true);
  const [layerPatchTextBackdrops, setLayerPatchTextBackdrops] = useState(false);
  const [layerPreserveOriginalTextPixels, setLayerPreserveOriginalTextPixels] = useState(true);
  const [layerUseGeneratedBase, setLayerUseGeneratedBase] = useState(true);

  // Visual Difference & Verification modal state
  const [showComparisonModal, setShowComparisonModal] = useState(false);
  const [comparisonViewMode, setComparisonViewMode] = useState<ComparisonViewMode>('side-by-side');
  const [isRunningAiDiff, setIsRunningAiDiff] = useState(false);
  const [isRunningAutoLoop, setIsRunningAutoLoop] = useState(false);
  const [autoLoopProgress, setAutoLoopProgress] = useState<string | null>(null);
  const [diffError, setDiffError] = useState<string | null>(null);
  const [sliderPosition, setSliderPosition] = useState(50);
  const [overlayOpacity, setOverlayOpacity] = useState(50);

  useEffect(() => {
    setTargetModel(settings.defaultTargetModel);
    setGranularity(settings.analysisGranularity);
  }, [settings.defaultTargetModel, settings.analysisGranularity]);

  useEffect(() => {
    if (analysisResult) {
      setEditablePrompt(stripRedundantIntroFromPrompt(analysisResult.masterPrompt || ''));
      setEditableNegative(analysisResult.negativePrompt || '');
      setEditableTextLayers(analysisResult.structuredSpec?.textElements || []);
    } else {
      setEditablePrompt('');
      setEditableNegative('');
      setEditableTextLayers([]);
    }
  }, [analysisResult]);

  useEffect(() => {
    if (!isAnalyzing) return;
    const started = Date.now();
    setElapsedSeconds(0);
    const interval = setInterval(() => {
      setElapsedSeconds(Number(((Date.now() - started) / 1000).toFixed(1)));
    }, 200);
    return () => clearInterval(interval);
  }, [isAnalyzing]);

  useEffect(() => {
    if (!isReconstructing) return;
    const started = Date.now();
    setReconstructElapsedSeconds(0);
    const interval = setInterval(() => {
      setReconstructElapsedSeconds(Number(((Date.now() - started) / 1000).toFixed(1)));
    }, 200);
    return () => clearInterval(interval);
  }, [isReconstructing]);

  useEffect(() => {
    return () => {
      analyzeAbortRef.current?.abort();
    };
  }, []);

  const copyText = async (text: string, key: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      if (key === 'master' || key === 'master-with-guide') {
        setShowAttachHint(true);
      }
      setTimeout(() => {
        setCopiedKey((current) => (current === key ? null : current));
      }, 2500);
    } catch {
      setErrorMsg('Clipboard access was denied by the browser.');
    }
  };

  const handleCopyOriginalImageToClipboard = async () => {
    if (!loadedImage) return;
    setErrorMsg(null);
    try {
      const orig = extractOriginalImagePayload(loadedImage);
      await copyImageDataUrlAsPng(orig.dataUrl);
      setCopiedKey('orig-img');
      setShowAttachHint(true);
      setTimeout(() => {
        setCopiedKey((current) => (current === 'orig-img' ? null : current));
      }, 2500);
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? err.message
          : 'Could not copy image to clipboard. Use Download Original instead.'
      );
    }
  };

  const resetComparisonState = () => {
    onStudioSessionChange((prev) => ({
      ...prev,
      reconstructedImageUrl: null,
      correctedImageUrl: null,
      comparisonImageUrl: null,
      comparisonMetrics: null,
      diffReport: null,
      correctionHistory: [],
      croppedRegions: [],
      savedEntryId: null,
    }));
    setReconstructMetadata(null);
    setReconstructStatusText(null);
    setDiffError(null);
    setAutoLoopProgress(null);
    setShowOverlayBoxes(false);
    setShowLogicalRegionsOverlay(false);
    setSampledPixel(null);
  };

  const handleFileBlob = useCallback(
    async (blob: Blob, name: string) => {
      setErrorMsg(null);
      setIsPreparingImage(true);
      setSavedEntryId(null);
      resetComparisonState();
      try {
        const processed = await processImageBlob(blob, name, settings.autoResizeUploads);
        onImageLoaded(processed);
        onAnalysisComplete(null);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Unable to process image.');
      } finally {
        setIsPreparingImage(false);
      }
    },
    [onAnalysisComplete, onImageLoaded, settings.autoResizeUploads]
  );

  useEffect(() => {
    const onPaste = (event: ClipboardEvent) => {
      const items = event.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          const file = item.getAsFile();
          if (file) {
            event.preventDefault();
            void handleFileBlob(file, file.name || 'clipboard-image.png');
            break;
          }
        }
      }
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, [handleFileBlob]);

  const handleSampleClick = async (sample: SampleShowcaseItem) => {
    setErrorMsg(null);
    setIsPreparingImage(true);
    setSavedEntryId(null);
    resetComparisonState();
    try {
      const asset = await loadSampleImageAsset(sample, settings.autoResizeUploads);
      onImageLoaded(asset);
      onAnalysisComplete(null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load sample image.');
    } finally {
      setIsPreparingImage(false);
    }
  };

  const cancelAnalysis = () => {
    analyzeAbortRef.current?.abort();
    analyzeAbortRef.current = null;
    setIsAnalyzing(false);
    setCurrentStage('uploading');
  };

  const handleLoadFromUrl = async (autoAnalyze = false) => {
    const targetUrl = imageUrlInput.trim();
    if (!targetUrl || isFetchingUrl || isPreparingImage) return;
    setErrorMsg(null);
    setErrorCode(null);
    setIsFetchingUrl(true);
    setSavedEntryId(null);
    resetComparisonState();
    try {
      const fetched = await fetchImageFromUrlRequest(targetUrl);
      const bytes = base64ToUint8Array(fetched.base64);
      const blob = new Blob([bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer], {
        type: fetched.mimeType,
      });
      const processed = await processImageBlob(
        blob,
        fetched.fileName || 'url-image.jpg',
        settings.autoResizeUploads
      );
      onImageLoaded(processed);
      onAnalysisComplete(null);
      if (autoAnalyze) {
        await runAnalysisWithAsset(processed, false);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Unable to load image from URL.');
      setErrorCode(err instanceof ApiClientError ? err.code || null : null);
    } finally {
      setIsFetchingUrl(false);
    }
  };

  const runAnalysisWithAsset = async (targetAsset: LoadedImageAsset, forceRefresh = false) => {
    if (isAnalyzing) return;
    const activeMode: 'reference' | 'precision' =
      reconstructionMode === 'precision' ? 'precision' : 'reference';

    const controller = new AbortController();
    analyzeAbortRef.current = controller;

    setErrorMsg(null);
    setErrorCode(null);
    setSuccessMsg(null);
    setIsAnalyzing(true);
    setCurrentStage('uploading');
    setSavedEntryId(null);
    setLastDurationMs(null);
    setShowAttachHint(false);

    try {
      const startedAt = Date.now();
      setCurrentStage('structure');
      const { result, timings } = await analyzeImageRequest(
        {
          imageBase64: targetAsset.base64,
          mimeType: targetAsset.mimeType,
          targetModel,
          granularity,
          reconstructionMode: activeMode,
          visionModel: settings.visionModel,
          imageWidth: targetAsset.originalWidth,
          imageHeight: targetAsset.originalHeight,
          imageHash: targetAsset.imageHash,
          spatialColorMap: targetAsset.spatialColorMap,
          forceRefresh,
          focusNotes: [
            focusNotes,
            `ReferenceStrength=${precisionControls.referenceStrength}%, TransformationStrength=${precisionControls.transformationStrength}%, ColorFidelity=${precisionControls.colorAccuracy}%, TypographyFidelity=${precisionControls.typographyAccuracy}%, TextOCR=${precisionControls.textAccuracy}%, PositionLock=${precisionControls.objectPositionAccuracy}%, LayoutLock=${precisionControls.compositionAccuracy}%, BackgroundLock=${precisionControls.backgroundAccuracy}%, AspectRatioLock=${precisionControls.aspectRatioLock}, OCRVerification=${precisionControls.ocrVerification}`,
          ]
            .filter(Boolean)
            .join(' | '),
          aspectRatio: targetAsset.aspectRatio,
        },
        controller.signal,
        (stage) => setCurrentStage(stage)
      );

      let enrichedResult = result;
      let nextCroppedRegions = studioSession.croppedRegions || [];
      if (result.structuredSpec) {
        try {
          const origSrc = targetAsset.originalDataUrl || targetAsset.dataUrl;
          const measured = await enrichSpecWithMeasuredPixels(
            origSrc,
            result.structuredSpec.objects,
            result.structuredSpec.textElements,
            result.structuredSpec.characterIdentities || [],
            result.structuredSpec.logicalRegions || [],
            targetAsset.spatialColorMap
          );
          const updatedSpatialMap = targetAsset.spatialColorMap
            ? { ...targetAsset.spatialColorMap, buckets: measured.colorMapBuckets }
            : result.structuredSpec.spatialColorMap;

          enrichedResult = {
            ...result,
            structuredSpec: {
              ...result.structuredSpec,
              objects: measured.objects,
              textElements: measured.textElements,
              spatialColorMap: updatedSpatialMap,
            },
          };
          if (enrichedResult.structuredSpec) {
            nextCroppedRegions = await extractCroppedReferenceRegions(
              origSrc,
              enrichedResult.structuredSpec
            );
          }
        } catch {
          // Keep validated spec if canvas pixel enrichment fails
        }
      }

      setCurrentStage('comparing');
      setLastDurationMs(timings?.totalMs ?? Date.now() - startedAt);
      onAnalysisComplete(enrichedResult);
      onStudioSessionChange((prev) => ({
        ...prev,
        croppedRegions: nextCroppedRegions,
      }));

      const newId =
        typeof crypto !== 'undefined' && crypto.randomUUID
          ? crypto.randomUUID()
          : `pv_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;

      const historyEntry: PromptHistoryEntry = {
        ...enrichedResult,
        id: newId,
        imageName: targetAsset.fileName,
        imageWidth: targetAsset.originalWidth,
        imageHeight: targetAsset.originalHeight,
        aspectRatio: targetAsset.aspectRatio,
        imageBytes: targetAsset.originalSizeBytes,
        previewDataUrl: targetAsset.previewDataUrl,
        originalDataUrl: targetAsset.originalDataUrl,
        originalMimeType: targetAsset.originalMimeType,
        reconstructedImageUrl: reconstructedImageUrl || undefined,
        correctedImageUrl: correctedImageUrl || undefined,
      };
      await onSaveToHistory(historyEntry);
      setSavedEntryId(newId);
      setSuccessMsg('Image analyzed successfully. Prompt generated and ready below.');
      if (onRefreshHealth) void onRefreshHealth();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Image analysis failed.');
      setErrorCode(err instanceof ApiClientError ? err.code || null : null);
      if (onRefreshHealth) void onRefreshHealth();
    } finally {
      analyzeAbortRef.current = null;
      setIsAnalyzing(false);
    }
  };

  const runAnalysis = async (forceRefresh = false) => {
    if (!loadedImage || isAnalyzing) return;
    await runAnalysisWithAsset(loadedImage, forceRefresh);
  };

  const executeSingleReconstructPass = async (params: {
    customCorrection?: string;
    useDiffMask?: boolean;
    baseCandidateUrl?: string | null;
    maskDataUrl?: string | null;
    runDiffAfter?: boolean;
  }) => {
    const {
      customCorrection,
      useDiffMask = false,
      baseCandidateUrl = comparisonImageUrl,
      maskDataUrl = comparisonMetrics?.correctionMaskDataUrl,
      runDiffAfter = true,
    } = params;

    const originalPayload = extractOriginalImagePayload(loadedImage);
    const basePrompt = (editablePrompt || analysisResult?.masterPrompt || '').trim();
    if (!basePrompt) {
      throw new ApiClientError(
        'Reconstruction prompt is empty. Run "Analyze & Lock Reconstruction" or enter a prompt before generating.',
        'EMPTY_PROMPT'
      );
    }

    const promptToUse = customCorrection
      ? `${basePrompt}\n\nPRIORITY-ORDERED TARGETED CORRECTIONS:\n${customCorrection}`
      : basePrompt;

    const cropsToAttach = (studioSession.croppedRegions || []).slice(0, 4).map((c) => ({
      label: c.label,
      category: c.category,
      base64: c.base64,
      mimeType: c.mimeType,
      bounds: c.bounds,
    }));

    setReconstructStatusText(
      `Sending untouched original (${originalPayload.width}×${originalPayload.height} px) + ${cropsToAttach.length} cropped region(s)${
        useDiffMask ? ' + targeted binary mask' : ''
      } to ${settings.imageGenModel}...`
    );

    let currentReconstructedBase64: string | undefined;
    let currentReconstructedMimeType: string | undefined;
    let maskBase64: string | undefined;

    if (useDiffMask && baseCandidateUrl && maskDataUrl) {
      const curEncoded = await encodeImageDataUrlForApi(baseCandidateUrl, 1280);
      currentReconstructedBase64 = curEncoded.base64;
      currentReconstructedMimeType = curEncoded.mimeType;
      const maskIdx = maskDataUrl.indexOf(',');
      maskBase64 = maskIdx >= 0 ? maskDataUrl.slice(maskIdx + 1) : maskDataUrl;
    }

    const res = await reconstructReferenceImageRequest({
      imageBase64: originalPayload.base64,
      mimeType: originalPayload.mimeType,
      prompt: promptToUse,
      aspectRatio: originalPayload.aspectRatio,
      originalWidth: originalPayload.width,
      originalHeight: originalPayload.height,
      imageModel: settings.imageGenModel,
      referenceStrength: precisionControls.referenceStrength,
      transformationStrength: precisionControls.transformationStrength,
      currentReconstructedBase64,
      currentReconstructedMimeType,
      maskBase64,
      referenceCrops: cropsToAttach,
      targetImageSize: Math.max(originalPayload.width, originalPayload.height) >= 1600 ? '2K' : '1K',
    });

    setReconstructMetadata({
      model: res.model,
      referenceBytes: res.referenceBytes,
      referenceDimensions: res.referenceDimensions,
      aspectRatioUsed: res.aspectRatioUsed,
      conditioningSummary: res.conditioningSummary,
      referenceCropsCount: res.referenceCropsCount,
      maskUsed: res.maskUsed,
    });

    const metrics = await computeVisualComparisonMetrics(
      originalPayload.dataUrl,
      res.imageDataUrl,
      analysisResult?.structuredSpec
    );

    onStudioSessionChange((prev) => {
      const nextInitial = useDiffMask
        ? prev.reconstructedImageUrl || res.imageDataUrl
        : res.imageDataUrl;
      const nextCorrected = useDiffMask ? res.imageDataUrl : prev.correctedImageUrl || null;
      const nextHistory: CorrectionPassRecord[] = useDiffMask
        ? [
            ...(prev.correctionHistory || []),
            {
              attempt: (prev.correctionHistory?.length || 0) + 1,
              imageUrl: res.imageDataUrl,
              metrics,
              appliedCorrection: customCorrection || 'Targeted mask correction',
              modelUsed: res.model,
              timestamp: new Date().toISOString(),
            },
          ]
        : [];
      return {
        ...prev,
        reconstructedImageUrl: nextInitial,
        correctedImageUrl: nextCorrected,
        comparisonImageUrl: res.imageDataUrl,
        comparisonMetrics: metrics,
        diffReport: useDiffMask ? prev.diffReport : null,
        correctionHistory: nextHistory,
      };
    });

    if (analysisResult && loadedImage && savedEntryId) {
      void onSaveToHistory({
        ...analysisResult,
        targetModel,
        masterPrompt: editablePrompt || analysisResult.masterPrompt,
        negativePrompt: editableNegative || analysisResult.negativePrompt,
        id: savedEntryId,
        imageName: loadedImage.fileName,
        imageWidth: loadedImage.originalWidth,
        imageHeight: loadedImage.originalHeight,
        aspectRatio: loadedImage.aspectRatio,
        imageBytes: loadedImage.originalSizeBytes,
        previewDataUrl: loadedImage.previewDataUrl,
        originalDataUrl: loadedImage.originalDataUrl,
        originalMimeType: loadedImage.originalMimeType,
        reconstructedImageUrl: useDiffMask
          ? reconstructedImageUrl || res.imageDataUrl
          : res.imageDataUrl,
        correctedImageUrl: useDiffMask ? res.imageDataUrl : undefined,
        analyzedAt: analysisResult.analyzedAt,
      });
    }

    if (runDiffAfter) {
      setShowComparisonModal(true);
      await runAutomaticDiffAudit(res.imageDataUrl, metrics);
    }

    return { imageDataUrl: res.imageDataUrl, metrics };
  };

  const handleInAppReconstruct = async (customCorrection?: string, useDiffMask = false) => {
    if (isReconstructing || reconstructingLockRef.current) return;

    if (!imageGenCap.supportsImageGeneration || !imageGenCap.supportsImageToImage) {
      const msg = `Selected model "${imageGenCap.id}" does not support reference-locked image-to-image generation. Switch to an image-generation model in Settings or export the Prompt + Reference ZIP package.`;
      setErrorMsg(msg);
      setErrorCode('UNSUPPORTED_IMAGE_MODEL');
      setDiffError(msg);
      return;
    }

    try {
      extractOriginalImagePayload(loadedImage);
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : 'Reference image missing or invalid. Please upload an image first.';
      setErrorMsg(msg);
      setErrorCode('REFERENCE_IMAGE_MISSING');
      setDiffError(msg);
      return;
    }

    reconstructingLockRef.current = true;
    setIsReconstructing(true);
    setErrorMsg(null);
    setErrorCode(null);
    setDiffError(null);

    try {
      await executeSingleReconstructPass({
        customCorrection,
        useDiffMask,
        runDiffAfter: true,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Image-generation API error.';
      const code = err instanceof ApiClientError ? err.code || null : null;
      setErrorMsg(msg);
      setErrorCode(code);
      setDiffError(msg);
    } finally {
      reconstructingLockRef.current = false;
      setIsReconstructing(false);
      setReconstructStatusText(null);
      if (onRefreshHealth) void onRefreshHealth();
    }
  };

  const handleAnalyzeDifferencesAndImprove = async () => {
    if (!loadedImage || !comparisonImageUrl || isRunningAutoLoop || isReconstructing) return;
    setIsRunningAutoLoop(true);
    setDiffError(null);
    setAutoLoopProgress('Step 1: Computing pixel, box, color, and typography differences...');

    try {
      const origUrl = loadedImage.originalDataUrl || loadedImage.dataUrl;
      let currentUrl = comparisonImageUrl;
      let latestMetrics = await computeVisualComparisonMetrics(
        origUrl,
        currentUrl,
        analysisResult?.structuredSpec
      );
      setComparisonMetrics(latestMetrics);

      let latestReport = await runAutomaticDiffAudit(currentUrl, latestMetrics);
      if (latestReport?.ocrDiffSummary) {
        latestMetrics = await computeVisualComparisonMetrics(
          origUrl,
          currentUrl,
          analysisResult?.structuredSpec,
          latestReport.ocrDiffSummary
        );
        setComparisonMetrics(latestMetrics);
      }

      const maxAttempts = Math.max(1, Math.min(3, precisionControls.maxCorrectionAttempts || 2));
      const canRegenerate =
        imageGenCap.supportsImageGeneration && imageGenCap.supportsImageToImage;

      if (!canRegenerate) {
        setAutoLoopProgress(
          'Difference report & binary edit mask generated (in-app image regeneration disabled for current model).'
        );
        return;
      }

      for (let attempt = 1; attempt <= maxAttempts; attempt++) {
        const needsFix =
          latestMetrics.pixelDiffPct > 4 ||
          Boolean(latestReport?.prioritizedCorrections?.length);
        if (!needsFix) {
          setAutoLoopProgress(
            `Converged after pass ${attempt - 1}: ${latestMetrics.compositeSimilarityPct}% similarity.`
          );
          break;
        }

        const fixPrompt =
          latestReport?.correctionPrompt ||
          latestReport?.prioritizedCorrections
            ?.map((c) => `#${c.priority} ${c.category}: ${c.issue}`)
            .join('; ') ||
          'Fix all white-masked divergent areas to match original reference pixels.';

        setAutoLoopProgress(
          `Correction pass ${attempt}/${maxAttempts}: applying targeted binary mask + cropped references...`
        );
        reconstructingLockRef.current = true;
        setIsReconstructing(true);

        try {
          const passOut = await executeSingleReconstructPass({
            customCorrection: fixPrompt,
            useDiffMask: true,
            baseCandidateUrl: currentUrl,
            maskDataUrl: latestMetrics.correctionMaskDataUrl,
            runDiffAfter: false,
          });
          currentUrl = passOut.imageDataUrl;
          latestMetrics = passOut.metrics;
          latestReport = await runAutomaticDiffAudit(currentUrl, latestMetrics);
          if (latestReport?.ocrDiffSummary) {
            latestMetrics = await computeVisualComparisonMetrics(
              origUrl,
              currentUrl,
              analysisResult?.structuredSpec,
              latestReport.ocrDiffSummary
            );
            setComparisonMetrics(latestMetrics);
          }
          setAutoLoopProgress(
            `Completed pass ${attempt}/${maxAttempts} · Composite similarity now ${latestMetrics.compositeSimilarityPct}%`
          );
        } catch (regenErr) {
          const msg =
            regenErr instanceof Error ? regenErr.message : 'Mask correction pass failed.';
          setDiffError(
            `${msg} Difference reports, bounding box deltas, and correction mask remain ready below.`
          );
          setAutoLoopProgress(
            'Audit completed. Targeted correction prompt & binary edit mask are ready to export or apply once quota is available.'
          );
          break;
        } finally {
          reconstructingLockRef.current = false;
          setIsReconstructing(false);
          setReconstructStatusText(null);
        }
      }
    } catch (err) {
      setDiffError(err instanceof Error ? err.message : 'Difference & improvement loop failed.');
    } finally {
      setIsRunningAutoLoop(false);
    }
  };

  const handleApplyTextPixelRetention = async () => {
    if (!loadedImage || !comparisonImageUrl || !analysisResult?.structuredSpec) return;
    setDiffError(null);
    try {
      const origUrl = loadedImage.originalDataUrl || loadedImage.dataUrl;
      const composited = await alignAndPreserveOriginalTextPixels({
        originalSrc: origUrl,
        generatedSrc: comparisonImageUrl,
        targetWidth: loadedImage.originalWidth,
        targetHeight: loadedImage.originalHeight,
        textElements: analysisResult.structuredSpec.textElements,
        preserveTextPixels: true,
      });
      const nextMetrics = await computeVisualComparisonMetrics(
        origUrl,
        composited.dataUrl,
        analysisResult.structuredSpec,
        diffReport?.ocrDiffSummary
      );
      onStudioSessionChange((prev) => ({
        ...prev,
        correctedImageUrl: composited.dataUrl,
        comparisonImageUrl: composited.dataUrl,
        comparisonMetrics: nextMetrics,
      }));
      setAutoLoopProgress(
        `Aligned output to exact ${composited.width}×${composited.height} px and preserved ${composited.preservedBoxesCount} original text region(s).`
      );
    } catch (err) {
      setDiffError(
        err instanceof Error ? err.message : 'Unable to composite original text pixels.'
      );
    }
  };

  const handleModeSelect = async (nextMode: ReconstructionMode) => {
    setReconstructionMode(nextMode);
    if (
      nextMode !== 'exact' &&
      analysisResult &&
      analysisResult.reconstructionMode !== nextMode &&
      !isAnalyzing &&
      !isReformatting
    ) {
      setIsReformatting(true);
      setErrorMsg(null);
      try {
        const data = await reformatPromptRequest({
          layers: analysisResult.layers,
          structuredSpec: analysisResult.structuredSpec,
          currentPrompt: editablePrompt || analysisResult.masterPrompt,
          targetModel,
          aspectRatio: loadedImage?.aspectRatio || analysisResult.suggestedAspectRatio,
          reconstructionMode: nextMode,
        });
        onAnalysisComplete({
          ...analysisResult,
          reconstructionMode: nextMode,
          masterPrompt: data.masterPrompt,
          negativePrompt: data.negativePrompt ?? analysisResult.negativePrompt,
        });
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Failed to adapt reconstruction mode.');
      } finally {
        setIsReformatting(false);
      }
    }
  };

  const handleAdaptModel = async (nextModel: TargetModel) => {
    setTargetModel(nextModel);
    if (!analysisResult) return;

    setIsReformatting(true);
    setErrorMsg(null);
    try {
      const data = await reformatPromptRequest({
        layers: analysisResult.layers,
        structuredSpec: analysisResult.structuredSpec,
        currentPrompt: editablePrompt || analysisResult.masterPrompt,
        targetModel: nextModel,
        aspectRatio: loadedImage?.aspectRatio || analysisResult.suggestedAspectRatio,
        reconstructionMode: reconstructionMode === 'precision' ? 'precision' : 'reference',
      });
      onAnalysisComplete({
        ...analysisResult,
        targetModel: nextModel,
        masterPrompt: data.masterPrompt,
        negativePrompt: data.negativePrompt ?? analysisResult.negativePrompt,
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Model adaptation failed.');
    } finally {
      setIsReformatting(false);
    }
  };

  const handleSaveEditedToHistory = async () => {
    if (!analysisResult || !loadedImage) return;
    const id =
      savedEntryId ||
      (typeof crypto !== 'undefined' && crypto.randomUUID
        ? crypto.randomUUID()
        : `pv_${Date.now()}`);
    await onSaveToHistory({
      ...analysisResult,
      targetModel,
      masterPrompt: editablePrompt,
      negativePrompt: editableNegative,
      id,
      imageName: loadedImage.fileName,
      imageWidth: loadedImage.originalWidth,
      imageHeight: loadedImage.originalHeight,
      aspectRatio: loadedImage.aspectRatio,
      imageBytes: loadedImage.originalSizeBytes,
      previewDataUrl: loadedImage.previewDataUrl,
      originalDataUrl: loadedImage.originalDataUrl,
      originalMimeType: loadedImage.originalMimeType,
      reconstructedImageUrl: reconstructedImageUrl || undefined,
      analyzedAt: new Date().toISOString(),
    });
    setSavedEntryId(id);
    setCopiedKey('saved');
    setTimeout(() => {
      setCopiedKey((current) => (current === 'saved' ? null : current));
    }, 2000);
  };

  const handleExportOriginal = () => {
    if (!loadedImage) return;
    try {
      downloadOriginalReferenceAsset(loadedImage);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Could not download untouched original reference.');
    }
  };

  const handleDownloadPackageZip = async () => {
    if (!loadedImage) return;
    setErrorMsg(null);
    try {
      const cleanedPrompt = stripRedundantIntroFromPrompt(
        editablePrompt || analysisResult?.masterPrompt || ''
      );
      const promptText =
        cleanedPrompt ||
        '1. DIMENSIONS & ASPECT RATIO: Preserved from attached reference image.';
      const zipName = await downloadPromptReferencePackageZip({
        asset: loadedImage,
        prompt: promptText,
        negativePrompt: editableNegative || analysisResult?.negativePrompt,
        analysisResult,
        targetModel,
      });
      setPackageStatusMsg(
        `Downloaded "${zipName}" containing untouched original image + reconstruction prompt + external workflow guide.`
      );
      setShowAttachHint(true);
      setTimeout(() => {
        setPackageStatusMsg((current) => (current?.includes(zipName) ? null : current));
      }, 6000);
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : 'Failed to bundle Prompt + Reference ZIP package.'
      );
    }
  };

  const handleDownloadReconstructed = () => {
    const src = reconstructedImageUrl || comparisonImageUrl;
    if (!src) return;
    const link = document.createElement('a');
    link.href = src;
    const baseName = loadedImage?.fileName.replace(/\.[^.]+$/, '') || 'promptvision';
    link.download = `${baseName}-reconstructed.png`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const handleDownloadCorrected = () => {
    const src = correctedImageUrl || comparisonImageUrl;
    if (!src) return;
    const link = document.createElement('a');
    link.href = src;
    const baseName = loadedImage?.fileName.replace(/\.[^.]+$/, '') || 'promptvision';
    link.download = `${baseName}-corrected.png`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const handleSaveCorrectionInstructions = () => {
    if (!loadedImage) return;
    const payload = {
      exportedAt: new Date().toISOString(),
      imageName: loadedImage.fileName,
      originalDimensions: `${loadedImage.originalWidth}x${loadedImage.originalHeight}`,
      metrics: comparisonMetrics
        ? {
            compositeSimilarityPct: comparisonMetrics.compositeSimilarityPct,
            colorSimilarityPct: comparisonMetrics.colorSimilarityPct,
            textSimilarityPct: comparisonMetrics.textSimilarityPct,
            compositionSimilarityPct: comparisonMetrics.compositionSimilarityPct,
            characterSimilarityPct: comparisonMetrics.characterSimilarityPct,
            objectPositionSimilarityPct: comparisonMetrics.objectPositionSimilarityPct,
            ssim: comparisonMetrics.ssim,
            meanDeltaE2000: comparisonMetrics.meanDeltaE2000,
            pixelDiffPct: comparisonMetrics.pixelDiffPct,
            brightnessDeltaPct: comparisonMetrics.brightnessDeltaPct,
            saturationDeltaPct: comparisonMetrics.saturationDeltaPct,
            boxComparisonDeltas: comparisonMetrics.boxComparisonDeltas,
            disclaimer: comparisonMetrics.metricsDisclaimer,
          }
        : null,
      diffReport,
      correctionHistoryCount: correctionHistory.length,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    const baseName = loadedImage.fileName.replace(/\.[^.]+$/, '') || 'promptvision';
    link.download = `${baseName}-correction-instructions.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  const handleDownloadPromptTxt = () => {
    const promptBody = stripRedundantIntroFromPrompt(
      editablePrompt || analysisResult?.masterPrompt || ''
    );
    if (!promptBody) return;
    const negBody = (editableNegative || analysisResult?.negativePrompt || '').trim();
    const content = negBody
      ? `${promptBody}\n\nNEGATIVE PROMPT:\n${negBody}\n`
      : `${promptBody}\n`;
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    const baseName = loadedImage?.fileName.replace(/\.[^.]+$/, '') || 'promptvision';
    link.download = `${baseName}-prompt.txt`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  const handleClearImage = () => {
    onImageLoaded(null);
    onAnalysisComplete(null);
    setSavedEntryId(null);
    setErrorMsg(null);
    setErrorCode(null);
    setSuccessMsg(null);
    resetComparisonState();
  };

  const handleDownloadReport = () => {
    if (!analysisResult || !loadedImage) return;
    const report = {
      exportedAt: new Date().toISOString(),
      sourceImage: {
        fileName: loadedImage.fileName,
        sha256: loadedImage.imageHash,
        originalDimensions: `${loadedImage.originalWidth}x${loadedImage.originalHeight}`,
        aspectRatio: loadedImage.aspectRatio,
        originalMimeType: loadedImage.originalMimeType,
        originalBytes: loadedImage.originalSizeBytes,
      },
      reconstructionMode,
      targetModel,
      precisionControls,
      analysis: {
        ...analysisResult,
        masterPrompt: editablePrompt,
        negativePrompt: editableNegative,
      },
    };
    const blob = new Blob([JSON.stringify(report, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    const baseName = loadedImage.fileName.replace(/\.[^.]+$/, '');
    link.download = `${baseName || 'promptvision'}-reconstruction-report.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  const runAutomaticDiffAudit = async (
    targetUrl: string,
    metrics: ComparisonMetrics
  ): Promise<VisualDiffReport | null> => {
    if (!loadedImage) return null;
    setIsRunningAiDiff(true);
    setDiffError(null);
    try {
      const [origEncoded, genEncoded] = await Promise.all([
        encodeImageDataUrlForApi(loadedImage.originalDataUrl || loadedImage.dataUrl, 1280),
        encodeImageDataUrlForApi(targetUrl, 1280),
      ]);
      const report = await verifyVisualDiffRequest({
        originalBase64: origEncoded.base64,
        originalMimeType: origEncoded.mimeType,
        generatedBase64: genEncoded.base64,
        generatedMimeType: genEncoded.mimeType,
        extractedText: analysisResult?.extractedText,
        structuredSpec: analysisResult?.structuredSpec,
        comparisonMetrics: metrics,
      });
      setDiffReport(report);
      if (report.ocrDiffSummary) {
        const refined = await computeVisualComparisonMetrics(
          loadedImage.originalDataUrl || loadedImage.dataUrl,
          targetUrl,
          analysisResult?.structuredSpec,
          report.ocrDiffSummary
        );
        setComparisonMetrics(refined);
      }
      return report;
    } catch (err) {
      setDiffError(err instanceof Error ? err.message : 'Visual mismatch analysis failed.');
      return null;
    } finally {
      setIsRunningAiDiff(false);
    }
  };

  const handleComparisonUpload = async (file: File) => {
    if (!loadedImage) return;
    setDiffReport(null);
    setDiffError(null);
    const reader = new FileReader();
    reader.onload = async () => {
      const url = String(reader.result);
      setComparisonImageUrl(url);
      try {
        const metrics = await computeVisualComparisonMetrics(
          loadedImage.originalDataUrl || loadedImage.dataUrl,
          url,
          analysisResult?.structuredSpec
        );
        setComparisonMetrics(metrics);
        void runAutomaticDiffAudit(url, metrics);
      } catch (err) {
        setComparisonMetrics(null);
        setDiffError(err instanceof Error ? err.message : 'Unable to compare images.');
      }
    };
    reader.readAsDataURL(file);
  };

  const handleRunAiVisualDiff = async () => {
    if (!loadedImage || !comparisonImageUrl || isRunningAiDiff) return;
    setIsRunningAiDiff(true);
    setDiffError(null);
    try {
      const [origEncoded, genEncoded] = await Promise.all([
        encodeImageDataUrlForApi(loadedImage.originalDataUrl || loadedImage.dataUrl, 1280),
        encodeImageDataUrlForApi(comparisonImageUrl, 1280),
      ]);
      const report = await verifyVisualDiffRequest({
        originalBase64: origEncoded.base64,
        originalMimeType: origEncoded.mimeType,
        generatedBase64: genEncoded.base64,
        generatedMimeType: genEncoded.mimeType,
        extractedText: analysisResult?.extractedText,
        structuredSpec: analysisResult?.structuredSpec,
        comparisonMetrics,
      });
      setDiffReport(report);
      if (report.ocrDiffSummary) {
        const refined = await computeVisualComparisonMetrics(
          loadedImage.originalDataUrl || loadedImage.dataUrl,
          comparisonImageUrl,
          analysisResult?.structuredSpec,
          report.ocrDiffSummary
        );
        setComparisonMetrics(refined);
      }
    } catch (err) {
      setDiffError(err instanceof Error ? err.message : 'Visual mismatch analysis failed.');
    } finally {
      setIsRunningAiDiff(false);
    }
  };

  const handlePreviewPixelClick = async (event: React.MouseEvent<HTMLImageElement>) => {
    if (!colorSamplerActive || !loadedImage) return;
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const xPct = Math.max(0, Math.min(100, ((event.clientX - rect.left) / rect.width) * 100));
    const yPct = Math.max(0, Math.min(100, ((event.clientY - rect.top) / rect.height) * 100));
    try {
      const sampled = await samplePixelAtCoordinates(
        loadedImage.originalDataUrl || loadedImage.dataUrl,
        xPct,
        yPct
      );
      setSampledPixel(sampled);
    } catch {
      // Ignore transient decode issue
    }
  };

  const origReferenceUrl = loadedImage?.originalDataUrl || loadedImage?.dataUrl || '';
  const activeCompositorBaseUrl =
    layerUseGeneratedBase && (comparisonImageUrl || reconstructedImageUrl)
      ? (comparisonImageUrl || reconstructedImageUrl)!
      : origReferenceUrl;

  const handleDownloadLayeredSvg = () => {
    if (!loadedImage || !analysisResult) return;
    const svgDoc = buildLayeredSvgDocument({
      width: loadedImage.originalWidth,
      height: loadedImage.originalHeight,
      baseImageDataUrl: activeCompositorBaseUrl,
      originalImageDataUrl: origReferenceUrl,
      objects: analysisResult.structuredSpec?.objects || [],
      textElements: editableTextLayers,
      includeArtwork: layerShowArtwork,
      includeUiContainers: layerShowUiBoxes,
      includeTypography: layerShowTypography,
      patchTextBackdrops: layerPatchTextBackdrops,
      preserveOriginalTextPixels: layerPreserveOriginalTextPixels,
    });
    const blob = new Blob([svgDoc], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    const baseName = loadedImage.fileName.replace(/\.[^.]+$/, '') || 'promptvision';
    link.download = `${baseName}-layered-reconstruction.svg`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  const handleDownloadLayeredPng = async () => {
    if (!loadedImage || !analysisResult) return;
    try {
      const pngUrl = await renderLayeredCompositePng({
        width: loadedImage.originalWidth,
        height: loadedImage.originalHeight,
        baseImageDataUrl: activeCompositorBaseUrl,
        originalImageDataUrl: origReferenceUrl,
        objects: analysisResult.structuredSpec?.objects || [],
        textElements: editableTextLayers,
        includeArtwork: layerShowArtwork,
        includeUiContainers: layerShowUiBoxes,
        includeTypography: layerShowTypography,
        patchTextBackdrops: layerPatchTextBackdrops,
        preserveOriginalTextPixels: layerPreserveOriginalTextPixels,
      });
      const link = document.createElement('a');
      link.href = pngUrl;
      const baseName = loadedImage.fileName.replace(/\.[^.]+$/, '') || 'promptvision';
      link.download = `${baseName}-layered-composite.png`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Unable to export composite PNG.');
    }
  };

  const layerItems = analysisResult?.layers
    ? [
        { key: 'subject', index: '01.', label: 'Object & Character Identity', value: analysisResult.layers.subjectAndAction },
        { key: 'composition', index: '02.', label: 'Canvas & Global Composition', value: analysisResult.layers.compositionAndFraming },
        { key: 'lighting', index: '03.', label: 'Lighting, Shadows & Glow', value: analysisResult.layers.lightingAndAtmosphere },
        { key: 'palette', index: '04.', label: 'Color & Gradient Distribution', value: analysisResult.layers.colorPaletteSummary },
        { key: 'materials', index: '05.', label: 'Materials & Surface Textures', value: analysisResult.layers.materialsAndTextures },
        { key: 'camera', index: '06.', label: 'Perspective & Framing Optics', value: analysisResult.layers.cameraAndOptics },
        { key: 'style', index: '07.', label: 'Rendering Fidelity & Medium', value: analysisResult.layers.styleAndMedium },
      ]
    : [];

  const currentStageIdx = PROGRESS_STEPS.findIndex((s) => s.id === currentStage);
  const objectsList = analysisResult?.structuredSpec?.objects || [];
  const textElementsList = analysisResult?.structuredSpec?.textElements || [];
  const characterIdentitiesList = analysisResult?.structuredSpec?.characterIdentities || [];
  const logicalRegionsList = analysisResult?.structuredSpec?.logicalRegions || [];
  const colorPaletteList = analysisResult?.structuredSpec?.colorPalette || [];
  const activeSpatialColorMap =
    analysisResult?.structuredSpec?.spatialColorMap || loadedImage?.spatialColorMap;
  const uncertaintiesList = analysisResult?.structuredSpec?.uncertainties || [];

  return (
    <main className="flex-1 max-w-[1360px] w-full mx-auto px-6 py-8 flex flex-col gap-6">
      <section className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-col gap-1">
          <h1 className="font-headline text-[28px] leading-[34px] tracking-[-0.25px] font-bold text-on-surface">
            Reference-Locked Visual Reconstruction Studio
          </h1>
          <p className="text-[14px] text-on-surface-variant">
            Validated structured specification, 0–100% object position mapping, verbatim OCR, HEX/RGB extraction, and pixel verification.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {analysisResult && loadedImage && (
            <button
              type="button"
              onClick={handleDownloadReport}
              className="inline-flex items-center gap-2 px-4 py-2 rounded bg-surface-container-high border border-outline-variant text-on-surface text-[13px] font-semibold hover:border-primary transition-colors whitespace-nowrap"
            >
              <FileDown className="w-4 h-4 text-primary" aria-hidden="true" />
              <span>Download Analysis Report</span>
            </button>
          )}
          {savedEntryId && (
            <button
              type="button"
              onClick={onNavigateHistory}
              className="inline-flex items-center gap-2 px-4 py-2 rounded bg-surface-container-high border border-success/40 text-success text-[13px] font-semibold hover:border-success transition-colors whitespace-nowrap"
            >
              <BookmarkCheck className="w-4 h-4" aria-hidden="true" />
              <span>Saved in History</span>
            </button>
          )}
        </div>
      </section>

      {/* 4 Explicit Connection, Capability, Quota & Reference Status Indicators */}
      <section
        aria-label="API capabilities and reference status"
        className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5"
      >
        <div className="rounded bg-surface-container/90 border border-outline-variant px-3.5 py-2.5 flex flex-col gap-0.5">
          <span className="font-mono text-[10px] text-outline uppercase tracking-wide">
            1. Gemini Vision Status
          </span>
          <span
            title={apiHealth?.visionError || apiHealth?.statusMessage || ''}
            className={`font-mono text-[12px] font-semibold inline-flex items-center gap-1.5 ${
              apiHealth?.visionConnected ? 'text-success' : 'text-warning'
            }`}
          >
            {apiHealth?.visionConnected ? (
              <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            ) : (
              <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            )}
            <span className="truncate">
              {apiHealth === null
                ? 'Checking Vision...'
                : apiHealth.visionConnected
                  ? `Vision Online (${apiHealth.visionModel})`
                  : !apiHealth.ok
                    ? 'Vision Offline (API Unreachable)'
                    : apiHealth.geminiConfigured
                      ? 'Vision Offline (Check Key/Model)'
                      : 'Vision Offline (API Key Missing)'}
            </span>
          </span>
        </div>

        <div className="rounded bg-surface-container/90 border border-outline-variant px-3.5 py-2.5 flex flex-col gap-0.5">
          <span className="font-mono text-[10px] text-outline uppercase tracking-wide">
            2. Image Generation Status
          </span>
          <span
            className={`font-mono text-[12px] font-semibold inline-flex items-center gap-1.5 ${
              apiHealth?.imageGenerationAvailable && imageGenCap.supportsImageToImage
                ? 'text-success'
                : imageGenCap.id === 'none' && !apiHealth?.imageGenerationConfigured
                  ? 'text-on-surface-variant'
                  : 'text-warning'
            }`}
          >
            {apiHealth?.imageGenerationAvailable && imageGenCap.supportsImageToImage ? (
              <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            ) : (
              <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            )}
            <span className="truncate">
              {apiHealth === null
                ? 'Checking Image Gen...'
                : !apiHealth.ok || !apiHealth.geminiConfigured
                  ? 'Image Generation Offline'
                  : imageGenCap.id === 'none' && !apiHealth.imageGenerationConfigured
                    ? 'Image Generation Offline'
                    : !imageGenCap.supportsImageToImage
                      ? `Disabled (${imageGenCap.id})`
                      : apiHealth.imageGenerationAvailable
                        ? `Available (${apiHealth.imageModel})`
                        : apiHealth.quotaStatus === 'exhausted' || apiHealth.quotaStatus === 'billing_required'
                          ? `Blocked (${imageGenCap.id})`
                          : `Offline · Unverified (${imageGenCap.id})`}
            </span>
          </span>
        </div>

        <div className="rounded bg-surface-container/90 border border-outline-variant px-3.5 py-2.5 flex flex-col gap-0.5">
          <span className="font-mono text-[10px] text-outline uppercase tracking-wide">
            3. API Quota &amp; Config
          </span>
          <span
            className={`font-mono text-[12px] font-semibold truncate ${
              apiHealth?.quotaStatus === 'available'
                ? 'text-success'
                : apiHealth?.quotaStatus === 'unknown' || apiHealth?.quotaStatus === 'unconfigured'
                  ? 'text-on-surface-variant'
                  : 'text-warning'
            }`}
          >
            {apiHealth?.quotaStatus === 'available'
              ? 'Quota Available'
              : apiHealth?.quotaStatus === 'unconfigured'
                ? 'Vision Ready · Image Gen Off'
                : apiHealth?.quotaStatus === 'exhausted'
                  ? 'Quota Exhausted (Use ZIP Fallback)'
                  : apiHealth?.quotaStatus === 'billing_required'
                    ? 'Billing Required (Paid Key)'
                    : apiHealth?.quotaStatus === 'invalid_key'
                      ? 'Invalid / Missing API Key'
                      : apiHealth?.quotaStatus === 'unsupported_model'
                        ? 'Unsupported Model Selected'
                        : 'Unverified (Check Settings)'}
          </span>
        </div>

        <div className="rounded bg-surface-container/90 border border-outline-variant px-3.5 py-2.5 flex flex-col gap-0.5">
          <span className="font-mono text-[10px] text-outline uppercase tracking-wide">
            4. Reference Image Loaded
          </span>
          <span
            className={`font-mono text-[12px] font-semibold inline-flex items-center gap-1.5 ${
              loadedImage ? 'text-success' : 'text-outline'
            }`}
          >
            {loadedImage ? (
              <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            ) : (
              <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            )}
            <span className="truncate tabular-nums">
              {loadedImage
                ? `${loadedImage.originalWidth}×${loadedImage.originalHeight} · ${loadedImage.originalMimeType.replace('image/', '').toUpperCase()} (${(loadedImage.originalSizeBytes / 1024).toFixed(0)} KB)`
                : 'No Reference Loaded'}
            </span>
          </span>
        </div>
      </section>

      {successMsg && !errorMsg && (
        <div
          role="status"
          className="rounded-lg bg-success/15 border border-success/40 px-4 py-3 flex items-center justify-between gap-3 text-success text-[14px]"
        >
          <div className="flex items-center gap-2.5">
            <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>{successMsg}</span>
          </div>
          <button
            type="button"
            onClick={() => setSuccessMsg(null)}
            aria-label="Dismiss notification"
            className="p-1 rounded hover:bg-black/15 transition-colors shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {errorMsg && (
        <div
          role="alert"
          className="rounded-lg bg-error-container/70 border border-error/40 px-4 py-3.5 flex flex-col gap-3 text-on-error-container text-[14px]"
        >
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-2.5">
              <AlertCircle className="w-4 h-4 shrink-0 text-error" aria-hidden="true" />
              <span>{errorMsg}</span>
            </div>
            <div className="flex flex-wrap items-center gap-2 shrink-0">
              {(errorCode === 'API_AUTH_FAILED' ||
                errorCode === 'INVALID_API_KEY' ||
                errorCode === 'API_KEY_MISSING' ||
                errorCode === 'API_KEY_UNSET' ||
                errorCode === 'MODEL_UNAVAILABLE' ||
                errorCode === 'UNSUPPORTED_IMAGE_MODEL' ||
                errorCode === 'BILLING_REQUIRED') && (
                <button
                  type="button"
                  onClick={onNavigateSettings}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-lowest/90 border border-primary/50 text-on-surface text-[12px] font-semibold hover:border-primary transition-colors"
                >
                  <Settings className="w-3.5 h-3.5 text-primary" aria-hidden="true" />
                  <span>Open Settings</span>
                </button>
              )}
              {loadedImage && !isAnalyzing && (
                <button
                  type="button"
                  onClick={() => void runAnalysis(true)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-lowest/90 border border-error/40 text-on-surface text-[12px] font-semibold hover:border-primary transition-colors"
                >
                  <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Retry Analysis</span>
                </button>
              )}
              <button
                type="button"
                onClick={() => {
                  setErrorMsg(null);
                  setErrorCode(null);
                }}
                aria-label="Dismiss error"
                className="p-1 rounded hover:bg-black/20 transition-colors shrink-0"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          </div>

          {/* Fallback A / C / F Action Strip preserving original file & prompt */}
          {loadedImage &&
            (errorCode === 'QUOTA_EXHAUSTED' ||
              errorCode === 'BILLING_REQUIRED' ||
              errorCode === 'UNSUPPORTED_IMAGE_MODEL' ||
              errorCode === 'IMAGE_GENERATION_FAILED' ||
              errorCode === 'GENERATION_TIMEOUT' ||
              /quota|billing|rate limit|image-generation/i.test(errorMsg)) && (
              <div className="rounded bg-surface-container-lowest/90 border border-outline-variant p-3 flex flex-wrap items-center justify-between gap-3 text-[12px] text-on-surface">
                <span>
                  Your untouched original image and reconstruction prompt remain preserved. Download the Prompt + Reference ZIP package to generate on ChatGPT, Gemini, or Flux without losing visual accuracy:
                </span>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => void handleDownloadPackageZip()}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-primary-container text-on-primary-container font-semibold hover:opacity-95"
                  >
                    <Archive className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Download Prompt + Reference Package</span>
                  </button>
                  <button
                    type="button"
                    onClick={handleExportOriginal}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant text-on-surface font-semibold hover:border-primary"
                  >
                    <Download className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Download Original Reference</span>
                  </button>
                  {editablePrompt && (
                    <button
                      type="button"
                      onClick={() => void copyText(stripRedundantIntroFromPrompt(editablePrompt), 'master')}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant text-on-surface font-semibold hover:border-primary"
                    >
                      <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Copy Reconstruction Prompt</span>
                    </button>
                  )}
                </div>
              </div>
            )}
        </div>
      )}

      {/* Three Reconstruction Modes */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 bg-surface-container/90 border border-outline-variant p-2 rounded-lg">
        <button
          type="button"
          onClick={() => void handleModeSelect('exact')}
          className={`px-4 py-3 rounded-md text-[14px] font-semibold flex items-center justify-center gap-2 transition-all whitespace-nowrap ${
            reconstructionMode === 'exact'
              ? 'bg-primary-container text-on-primary-container shadow-md'
              : 'text-on-surface-variant hover:text-on-surface hover:bg-surface-container-high'
          }`}
        >
          <Download className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>Mode A: Exact Reference Copy</span>
        </button>

        <button
          type="button"
          onClick={() => void handleModeSelect('reference')}
          className={`px-4 py-3 rounded-md text-[14px] font-semibold flex items-center justify-center gap-2 transition-all whitespace-nowrap ${
            reconstructionMode === 'reference'
              ? 'bg-primary-container text-on-primary-container shadow-md'
              : 'text-on-surface-variant hover:text-on-surface hover:bg-surface-container-high'
          }`}
        >
          <Sparkles className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>Mode B: Reference-Locked</span>
        </button>

        <button
          type="button"
          onClick={() => void handleModeSelect('precision')}
          className={`px-4 py-3 rounded-md text-[14px] font-semibold flex items-center justify-center gap-2 transition-all whitespace-nowrap ${
            reconstructionMode === 'precision'
              ? 'bg-primary-container text-on-primary-container shadow-md'
              : 'text-on-surface-variant hover:text-on-surface hover:bg-surface-container-high'
          }`}
        >
          <Sliders className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>Mode C: Precision Text Prompt</span>
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Column: Original Reference Preview & Controls */}
        <section className="lg:col-span-5 rounded-lg bg-surface-container/80 border border-outline-variant p-6 flex flex-col gap-5">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) {
                void handleFileBlob(file, file.name);
              }
              e.target.value = '';
            }}
          />

          {!loadedImage ? (
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                const file = e.dataTransfer.files?.[0];
                if (file) {
                  void handleFileBlob(file, file.name);
                }
              }}
              onClick={() => fileInputRef.current?.click()}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
              role="button"
              tabIndex={0}
              className={`rounded-lg border border-dashed p-8 flex flex-col items-center justify-center text-center gap-3 cursor-pointer min-h-[240px] transition-colors ${
                isDragging
                  ? 'border-primary bg-surface-container-high'
                  : 'border-outline-variant bg-surface-container-lowest hover:border-primary/70'
              }`}
            >
              <div className="w-12 h-12 rounded-lg bg-surface-container-high border border-outline-variant flex items-center justify-center text-primary">
                {isPreparingImage ? (
                  <Loader2 className="w-6 h-6 animate-spin" aria-hidden="true" />
                ) : (
                  <ImagePlus className="w-6 h-6" aria-hidden="true" />
                )}
              </div>
              <div className="flex flex-col gap-1">
                <span className="font-title text-[16px] font-semibold text-on-surface">
                  Drop reference image here, browse, or paste (Ctrl+V)
                </span>
                <span className="text-[13px] text-on-surface-variant">
                  PNG, JPG, or WebP up to 20 MB · Untouched original preserved
                </span>
              </div>
            </div>
          ) : (
            <div className="flex flex-col gap-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono text-[11px] text-outline">Original Reference Preview</span>
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setColorSamplerActive((prev) => !prev)}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-mono border transition-colors ${
                      colorSamplerActive
                        ? 'bg-primary-container/25 border-primary text-primary'
                        : 'bg-surface-container-lowest border-outline-variant text-on-surface-variant hover:border-primary'
                    }`}
                  >
                    <Crosshair className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>{colorSamplerActive ? 'Sampling Pixels' : 'Color Sampler'}</span>
                  </button>
                  {Boolean(analysisResult?.boundingBoxes?.length) && (
                    <button
                      type="button"
                      onClick={() => setShowOverlayBoxes((prev) => !prev)}
                      className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-mono border transition-colors ${
                        showOverlayBoxes
                          ? 'bg-primary-container/25 border-primary text-primary'
                          : 'bg-surface-container-lowest border-outline-variant text-on-surface-variant hover:border-primary'
                      }`}
                    >
                      <ScanEye className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>{showOverlayBoxes ? 'Hide Boxes' : 'Bounding Boxes'}</span>
                    </button>
                  )}
                  {logicalRegionsList.length > 0 && (
                    <button
                      type="button"
                      onClick={() => setShowLogicalRegionsOverlay((prev) => !prev)}
                      className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-mono border transition-colors ${
                        showLogicalRegionsOverlay
                          ? 'bg-emerald-500/20 border-emerald-400 text-emerald-300'
                          : 'bg-surface-container-lowest border-outline-variant text-on-surface-variant hover:border-primary'
                      }`}
                    >
                      <Layers className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Regions</span>
                    </button>
                  )}
                </div>
              </div>

              <div className="relative rounded-lg overflow-hidden border border-outline-variant bg-surface-container-lowest">
                <img
                  src={loadedImage.originalDataUrl || loadedImage.dataUrl}
                  alt={loadedImage.fileName}
                  referrerPolicy="no-referrer"
                  onClick={(e) => void handlePreviewPixelClick(e)}
                  className={`w-full max-h-[340px] object-contain mx-auto block ${
                    colorSamplerActive ? 'cursor-crosshair' : ''
                  }`}
                />
                {showOverlayBoxes &&
                  (Boolean(analysisResult?.boundingBoxes?.length) || textElementsList.length > 0) && (
                    <div className="absolute inset-0 pointer-events-none">
                      {analysisResult!.boundingBoxes.map((box, idx) => {
                        const left = Math.max(0, Math.min(96, box.x - box.width / 2));
                        const top = Math.max(0, Math.min(96, box.y - box.height / 2));
                        const w = Math.max(4, Math.min(100 - left, box.width));
                        const h = Math.max(4, Math.min(100 - top, box.height));
                        return (
                          <div
                            key={`${box.object}-${idx}`}
                            style={{
                              left: `${left}%`,
                              top: `${top}%`,
                              width: `${w}%`,
                              height: `${h}%`,
                            }}
                            className="absolute border border-primary/90 bg-primary/10 rounded-xs"
                          >
                            <span className="inline-block bg-surface-container-lowest/90 text-primary font-mono text-[10px] px-1 truncate max-w-full">
                              {box.object}
                            </span>
                          </div>
                        );
                      })}
                      {textElementsList.map((txt, idx) => {
                        const left = Math.max(0, Math.min(96, txt.position.x - txt.position.width / 2));
                        const top = Math.max(0, Math.min(96, txt.position.y - txt.position.height / 2));
                        const w = Math.max(4, Math.min(100 - left, txt.position.width));
                        const h = Math.max(3, Math.min(100 - top, txt.position.height));
                        return (
                          <div
                            key={`ocr-box-${idx}`}
                            style={{
                              left: `${left}%`,
                              top: `${top}%`,
                              width: `${w}%`,
                              height: `${h}%`,
                            }}
                            className="absolute border border-dashed border-cyan-400/90 bg-cyan-400/10 rounded-xs"
                          >
                            <span className="inline-block bg-surface-container-lowest/90 text-cyan-300 font-mono text-[9px] px-1 truncate max-w-full">
                              OCR: {txt.content}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  )}
                {showLogicalRegionsOverlay && logicalRegionsList.length > 0 && (
                  <div className="absolute inset-0 pointer-events-none">
                    {logicalRegionsList.map((reg, idx) => (
                      <div
                        key={`reg-ov-${reg.id}-${idx}`}
                        style={{
                          left: `${Math.max(0, Math.min(96, reg.bounds.x))}%`,
                          top: `${Math.max(0, Math.min(96, reg.bounds.y))}%`,
                          width: `${Math.max(4, Math.min(100 - reg.bounds.x, reg.bounds.width))}%`,
                          height: `${Math.max(4, Math.min(100 - reg.bounds.y, reg.bounds.height))}%`,
                        }}
                        className="absolute border-2 border-emerald-400/80 bg-emerald-400/10 rounded-xs"
                      >
                        <span className="inline-block bg-surface-container-lowest/90 text-emerald-300 font-mono text-[10px] px-1 truncate max-w-full">
                          {reg.regionType}: {reg.label}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
                <button
                  type="button"
                  onClick={() => {
                    onImageLoaded(null);
                    onAnalysisComplete(null);
                    setSavedEntryId(null);
                    resetComparisonState();
                  }}
                  aria-label="Remove loaded image"
                  className="absolute top-3 right-3 w-8 h-8 rounded bg-surface-container-lowest/90 border border-outline-variant text-on-surface flex items-center justify-center hover:border-primary transition-colors"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              {sampledPixel && (
                <div className="rounded border border-primary/40 bg-surface-container-lowest px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
                  <div className="flex items-center gap-2">
                    <span
                      className="w-4 h-4 rounded-sm border border-white/20 shrink-0"
                      style={{ backgroundColor: sampledPixel.regionAvgHex }}
                    />
                    <span className="text-on-surface tabular-nums">
                      ({sampledPixel.xPct}%, {sampledPixel.yPct}%) · 1px: {sampledPixel.pointHex} · 9×9 Avg:{' '}
                      <strong className="text-primary">{sampledPixel.regionAvgHex}</strong> ({sampledPixel.regionAvgRgb}
                      {sampledPixel.regionAvgHsv ? ` · ${sampledPixel.regionAvgHsv}` : ''})
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      void copyText(
                        `${sampledPixel.regionAvgHex} (${sampledPixel.regionAvgRgb}${sampledPixel.regionAvgHsv ? ` · ${sampledPixel.regionAvgHsv}` : ''})`,
                        'sampled-pixel'
                      )
                    }
                    className="text-primary hover:underline"
                  >
                    {copiedKey === 'sampled-pixel' ? 'Copied' : 'Copy HEX/RGB/HSV'}
                  </button>
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-2 text-[12px] font-mono text-on-surface-variant px-1">
                <span className="truncate max-w-[200px]" title={loadedImage.fileName}>
                  {loadedImage.fileName}
                </span>
                <span className="tabular-nums">
                  {loadedImage.originalWidth} × {loadedImage.originalHeight} px ·{' '}
                  {loadedImage.aspectRatio} · {(loadedImage.originalSizeBytes / 1024).toFixed(0)} KB
                </span>
              </div>

              {reconstructionMode === 'exact' ? (
                <button
                  type="button"
                  onClick={handleExportOriginal}
                  className="w-full inline-flex items-center justify-center gap-2 px-5 py-3 rounded bg-success text-on-success text-[14px] font-semibold hover:opacity-95 transition-opacity"
                >
                  <Download className="w-4 h-4" aria-hidden="true" />
                  <span>Download Original Reference</span>
                </button>
              ) : (
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={handleExportOriginal}
                    className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2.5 rounded bg-surface-container-high border border-outline-variant text-[13px] font-semibold text-on-surface hover:border-primary transition-colors whitespace-nowrap"
                  >
                    <Download className="w-4 h-4" aria-hidden="true" />
                    <span>Download Original Reference</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2.5 rounded bg-surface-container-high border border-outline-variant text-[13px] font-semibold text-on-surface hover:border-primary transition-colors whitespace-nowrap"
                  >
                    <Upload className="w-4 h-4" aria-hidden="true" />
                    <span>Replace Image</span>
                  </button>
                </div>
              )}
            </div>
          )}

          {/* URL to Prompt Importer */}
          <div className="flex flex-col gap-2 pt-2 border-t border-outline-variant">
            <label htmlFor="image-url-input" className="font-mono text-[11px] text-outline flex items-center gap-1.5">
              <Link2 className="w-3.5 h-3.5 text-primary" aria-hidden="true" />
              <span>Or import from Image URL (URL to Prompt)</span>
            </label>
            <div className="flex gap-2">
              <input
                id="image-url-input"
                type="url"
                value={imageUrlInput}
                onChange={(e) => setImageUrlInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    void handleLoadFromUrl(true);
                  }
                }}
                placeholder="https://example.com/image.jpg"
                className="flex-1 min-w-0 rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 text-[13px] text-on-surface placeholder:text-outline focus:border-primary focus:outline-none"
              />
              <button
                type="button"
                disabled={!imageUrlInput.trim() || isFetchingUrl || isPreparingImage || isAnalyzing}
                onClick={() => void handleLoadFromUrl(false)}
                className="px-3 py-2 rounded bg-surface-container-high border border-outline-variant text-[12px] font-semibold text-on-surface hover:border-primary disabled:opacity-50 transition-colors whitespace-nowrap"
              >
                {isFetchingUrl ? 'Loading...' : 'Load'}
              </button>
              <button
                type="button"
                disabled={!imageUrlInput.trim() || isFetchingUrl || isPreparingImage || isAnalyzing}
                onClick={() => void handleLoadFromUrl(true)}
                className="px-3 py-2 rounded bg-primary-container text-on-primary-container text-[12px] font-semibold hover:opacity-95 disabled:opacity-50 transition-opacity whitespace-nowrap"
              >
                URL to Prompt
              </button>
            </div>
          </div>

          {/* Quick-Test Sample Thumbnails */}
          <div className="flex flex-col gap-2 pt-2 border-t border-outline-variant">
            <span className="font-mono text-[11px] text-outline">
              Quick-load reference samples
            </span>
            <div className="grid grid-cols-4 gap-2">
              {SHOWCASE_SAMPLES.map((sample) => (
                <button
                  key={sample.id}
                  type="button"
                  onClick={() => void handleSampleClick(sample)}
                  title={`Load ${sample.title}`}
                  className="group relative aspect-[4/3] rounded overflow-hidden border border-outline-variant bg-surface-container-lowest hover:border-primary transition-colors"
                >
                  <img
                    src={sample.imageUrl}
                    alt={sample.title}
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-200"
                  />
                </button>
              ))}
            </div>
          </div>

          {/* Precision Control Panel */}
          {reconstructionMode !== 'exact' && (
            <div className="flex flex-col gap-4 pt-2 border-t border-outline-variant">
              <div className="flex items-center justify-between">
                <span className="font-title text-[15px] font-semibold text-on-surface">
                  Precision Control Panel
                </span>
                <span className="font-mono text-[11px] text-primary">
                  {reconstructionMode === 'reference' ? 'Reference-Locked' : 'Precision Text'}
                </span>
              </div>

              <div className="grid grid-cols-1 gap-2.5">
                <label className="flex flex-col gap-1">
                  <div className="flex justify-between text-[12px]">
                    <span className="text-on-surface">Reference Preservation</span>
                    <span className="font-mono text-primary tabular-nums">
                      {precisionControls.referenceStrength}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={70}
                    max={100}
                    value={precisionControls.referenceStrength}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      setPrecisionControls({
                        ...precisionControls,
                        referenceStrength: val,
                        transformationStrength: Math.max(0, 100 - val),
                      });
                    }}
                    className="accent-[#5B4CE8] cursor-pointer"
                  />
                </label>

                <label className="flex flex-col gap-1">
                  <div className="flex justify-between text-[12px]">
                    <span className="text-on-surface">Transformation Strength</span>
                    <span className="font-mono text-primary tabular-nums">
                      {precisionControls.transformationStrength}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={30}
                    value={precisionControls.transformationStrength}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      setPrecisionControls({
                        ...precisionControls,
                        transformationStrength: val,
                        referenceStrength: Math.min(100, 100 - val),
                      });
                    }}
                    className="accent-[#5B4CE8] cursor-pointer"
                  />
                </label>

                <div className="grid grid-cols-2 gap-3">
                  <label className="flex flex-col gap-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-on-surface">Color Fidelity</span>
                      <span className="font-mono text-primary tabular-nums">
                        {precisionControls.colorAccuracy}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={80}
                      max={100}
                      value={precisionControls.colorAccuracy}
                      onChange={(e) =>
                        setPrecisionControls({
                          ...precisionControls,
                          colorAccuracy: Number(e.target.value),
                        })
                      }
                      className="accent-[#5B4CE8] cursor-pointer"
                    />
                  </label>

                  <label className="flex flex-col gap-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-on-surface">Typography Fidelity</span>
                      <span className="font-mono text-primary tabular-nums">
                        {precisionControls.typographyAccuracy}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={80}
                      max={100}
                      value={precisionControls.typographyAccuracy}
                      onChange={(e) =>
                        setPrecisionControls({
                          ...precisionControls,
                          typographyAccuracy: Number(e.target.value),
                          textAccuracy: Number(e.target.value),
                        })
                      }
                      className="accent-[#5B4CE8] cursor-pointer"
                    />
                  </label>

                  <label className="flex flex-col gap-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-on-surface">Object Position Lock</span>
                      <span className="font-mono text-primary tabular-nums">
                        {precisionControls.objectPositionAccuracy}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={80}
                      max={100}
                      value={precisionControls.objectPositionAccuracy}
                      onChange={(e) =>
                        setPrecisionControls({
                          ...precisionControls,
                          objectPositionAccuracy: Number(e.target.value),
                        })
                      }
                      className="accent-[#5B4CE8] cursor-pointer"
                    />
                  </label>

                  <label className="flex flex-col gap-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-on-surface">Layout Preservation</span>
                      <span className="font-mono text-primary tabular-nums">
                        {precisionControls.compositionAccuracy}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={80}
                      max={100}
                      value={precisionControls.compositionAccuracy}
                      onChange={(e) =>
                        setPrecisionControls({
                          ...precisionControls,
                          compositionAccuracy: Number(e.target.value),
                        })
                      }
                      className="accent-[#5B4CE8] cursor-pointer"
                    />
                  </label>
                </div>

                <label className="flex flex-col gap-1">
                  <div className="flex justify-between text-[11px]">
                    <span className="text-on-surface">Background Preservation</span>
                    <span className="font-mono text-primary tabular-nums">
                      {precisionControls.backgroundAccuracy}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={80}
                    max={100}
                    value={precisionControls.backgroundAccuracy}
                    onChange={(e) =>
                      setPrecisionControls({
                        ...precisionControls,
                        backgroundAccuracy: Number(e.target.value),
                      })
                    }
                    className="accent-[#5B4CE8] cursor-pointer"
                  />
                </label>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 pt-1 text-[11px]">
                  <label className="flex items-center justify-between gap-2 rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-2 cursor-pointer">
                    <span className="text-on-surface">Aspect Ratio Lock</span>
                    <input
                      type="checkbox"
                      checked={precisionControls.aspectRatioLock}
                      onChange={(e) =>
                        setPrecisionControls({
                          ...precisionControls,
                          aspectRatioLock: e.target.checked,
                        })
                      }
                      className="accent-[#5B4CE8]"
                    />
                  </label>
                  <label className="flex items-center justify-between gap-2 rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-2 cursor-pointer">
                    <span className="text-on-surface">OCR Verification</span>
                    <input
                      type="checkbox"
                      checked={precisionControls.ocrVerification}
                      onChange={(e) =>
                        setPrecisionControls({
                          ...precisionControls,
                          ocrVerification: e.target.checked,
                        })
                      }
                      className="accent-[#5B4CE8]"
                    />
                  </label>
                  <label className="flex items-center justify-between gap-2 rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-2">
                    <span className="text-on-surface">Auto Fix Passes</span>
                    <select
                      value={precisionControls.maxCorrectionAttempts ?? 2}
                      onChange={(e) =>
                        setPrecisionControls({
                          ...precisionControls,
                          maxCorrectionAttempts: Number(e.target.value),
                        })
                      }
                      className="bg-transparent font-mono text-primary focus:outline-none"
                    >
                      <option value={1}>1x</option>
                      <option value={2}>2x</option>
                      <option value={3}>3x</option>
                    </select>
                  </label>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2 border-t border-outline-variant">
                <label className="flex flex-col gap-1.5">
                  <span className="text-[12px] font-medium text-on-surface">Target Generator</span>
                  <select
                    value={targetModel}
                    onChange={(e) => void handleAdaptModel(e.target.value as TargetModel)}
                    disabled={isAnalyzing || isReformatting}
                    className="rounded bg-surface-container-lowest border border-outline-variant px-3 py-2.5 text-[13px] text-on-surface focus:border-primary focus:outline-none"
                  >
                    {TARGET_MODELS.map((model) => (
                      <option key={model} value={model}>
                        {model}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="flex flex-col gap-1.5">
                  <span className="text-[12px] font-medium text-on-surface">Analysis Depth</span>
                  <select
                    value={granularity}
                    onChange={(e) => setGranularity(e.target.value as AnalysisGranularity)}
                    disabled={isAnalyzing}
                    className="rounded bg-surface-container-lowest border border-outline-variant px-3 py-2.5 text-[13px] text-on-surface focus:border-primary focus:outline-none"
                  >
                    {GRANULARITY_OPTIONS.map((opt) => (
                      <option key={opt} value={opt}>
                        {opt}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              <label className="flex flex-col gap-1.5">
                <span className="text-[12px] font-medium text-on-surface">
                  Focus Constraints (optional)
                </span>
                <input
                  type="text"
                  value={focusNotes}
                  onChange={(e) => setFocusNotes(e.target.value)}
                  placeholder="e.g. Lock exact button positions and tablet UI text"
                  className="rounded bg-surface-container-lowest border border-outline-variant px-3.5 py-2.5 text-[13px] text-on-surface placeholder:text-outline focus:border-primary focus:outline-none"
                />
              </label>

              {isAnalyzing ? (
                <button
                  type="button"
                  onClick={cancelAnalysis}
                  className="w-full inline-flex items-center justify-center gap-2 px-5 py-3 rounded bg-error-container text-on-error-container text-[14px] font-semibold hover:opacity-90 transition-opacity"
                >
                  <X className="w-4 h-4" aria-hidden="true" />
                  <span>Cancel Analysis ({elapsedSeconds.toFixed(1)}s)</span>
                </button>
              ) : (
                <button
                  type="button"
                  disabled={!loadedImage || isPreparingImage}
                  onClick={() => void runAnalysis(false)}
                  className="w-full inline-flex items-center justify-center gap-2 px-5 py-3 rounded bg-primary-container text-on-primary-container text-[14px] font-semibold hover:opacity-95 disabled:opacity-50 transition-opacity"
                >
                  <Sparkles className="w-4 h-4" aria-hidden="true" />
                  <span>
                    {reconstructionMode === 'reference'
                      ? 'Analyze & Lock Reconstruction'
                      : 'Generate Precision Text Prompt'}
                  </span>
                </button>
              )}
            </div>
          )}
        </section>

        {/* Right Column: Results, Structured Spec & Verification */}
        <section className="lg:col-span-7 flex flex-col gap-5">
          {reconstructionMode === 'exact' ? (
            <div className="rounded-lg bg-surface-container/80 border border-outline-variant p-8 sm:p-12 flex flex-col items-center justify-center text-center gap-4 min-h-[460px]">
              <div className="w-14 h-14 rounded-full bg-success/20 border border-success/40 flex items-center justify-center text-success">
                <Check className="w-7 h-7" aria-hidden="true" />
              </div>
              <h2 className="font-headline text-[22px] font-bold text-on-surface">
                Mode A: Exact Reference Copy
              </h2>
              <p className="text-[14px] text-on-surface-variant max-w-[50ch]">
                Text prompts alone cannot guarantee pixel-identical output from generative models. When you need zero visual modifications, download and preserve your untouched original image directly.
              </p>
              {loadedImage ? (
                <button
                  type="button"
                  onClick={handleExportOriginal}
                  className="mt-4 inline-flex items-center gap-2 px-6 py-3 rounded bg-success text-on-success text-[14px] font-semibold hover:opacity-95 transition-opacity"
                >
                  <Download className="w-4 h-4" aria-hidden="true" />
                  <span>
                    Download Original Reference ({loadedImage.originalWidth} × {loadedImage.originalHeight})
                  </span>
                </button>
              ) : (
                <span className="text-[13px] text-outline">Upload an image on the left to begin.</span>
              )}
            </div>
          ) : isAnalyzing ? (
            <div className="rounded-lg bg-surface-container/80 border border-outline-variant p-8 flex flex-col gap-6 min-h-[460px] justify-center">
              <div className="flex items-center justify-between gap-4 border-b border-outline-variant pb-4">
                <div className="flex items-center gap-3">
                  <Loader2 className="w-6 h-6 animate-spin text-primary shrink-0" aria-hidden="true" />
                  <div>
                    <h2 className="font-headline text-[18px] font-semibold text-on-surface">
                      Running Computer Vision &amp; Reconstruction Pipeline
                    </h2>
                    <p className="font-mono text-[12px] text-on-surface-variant tabular-nums">
                      Elapsed: {elapsedSeconds.toFixed(1)}s · Schema-validated extraction
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={cancelAnalysis}
                  className="px-3.5 py-2 rounded bg-surface-container-high border border-outline-variant text-[13px] font-semibold text-on-surface hover:border-primary transition-colors whitespace-nowrap"
                >
                  Cancel
                </button>
              </div>

              <ol className="flex flex-col gap-2.5">
                {PROGRESS_STEPS.map((step, idx) => {
                  const isDone = idx < currentStageIdx;
                  const isActive = idx === currentStageIdx;
                  return (
                    <li
                      key={step.id}
                      className={`flex items-center justify-between px-3.5 py-2.5 rounded border text-[13px] transition-colors ${
                        isActive
                          ? 'bg-primary-container/20 border-primary text-on-surface font-semibold'
                          : isDone
                            ? 'bg-surface-container-lowest border-success/30 text-success'
                            : 'bg-surface-container-lowest/50 border-outline-variant text-outline'
                      }`}
                    >
                      <span>{step.label}</span>
                      <span className="font-mono text-[11px]">
                        {isDone ? 'Done' : isActive ? 'Running...' : 'Pending'}
                      </span>
                    </li>
                  );
                })}
              </ol>
            </div>
          ) : !analysisResult ? (
            <div className="rounded-lg bg-surface-container/80 border border-outline-variant p-8 sm:p-12 flex flex-col items-center justify-center text-center gap-3 min-h-[460px]">
              <div className="w-12 h-12 rounded-lg bg-surface-container-high border border-outline-variant flex items-center justify-center text-primary">
                <Sparkles className="w-6 h-6" aria-hidden="true" />
              </div>
              <h2 className="font-headline text-[20px] font-semibold text-on-surface">
                Ready for Reference-Locked Reconstruction
              </h2>
              <p className="text-[14px] text-on-surface-variant max-w-[46ch]">
                {loadedImage
                  ? 'Reference image loaded. Start analysis to build a Zod-validated JSON specification, 0–100% object position map, verbatim OCR, and reference-locked prompt.'
                  : 'Upload a banner, website screenshot, character, or product graphic on the left to start.'}
              </p>
              {loadedImage && (
                <button
                  type="button"
                  onClick={() => void runAnalysis(false)}
                  className="mt-2 inline-flex items-center gap-2 px-5 py-2.5 rounded bg-primary-container text-on-primary-container text-[14px] font-semibold hover:opacity-95 transition-opacity"
                >
                  <Sparkles className="w-4 h-4" aria-hidden="true" />
                  <span>Analyze Loaded Reference</span>
                </button>
              )}
            </div>
          ) : (
            <>
              {/* Master Reconstruction Prompt & Actions */}
              <div className="rounded-lg bg-surface-container/80 border border-outline-variant p-6 flex flex-col gap-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="flex flex-col gap-1">
                    <span className="font-mono text-[12px] text-primary tabular-nums">
                      {reconstructionMode === 'reference'
                        ? 'Mode B · Reference-Locked'
                        : 'Mode C · Precision Text'}{' '}
                      · {analysisResult.targetModel}
                      {analysisResult.cached
                        ? ' · Cached (SHA-256)'
                        : lastDurationMs
                          ? ` · ${(lastDurationMs / 1000).toFixed(1)}s`
                          : ''}
                    </span>
                    <h2 className="font-headline text-[20px] font-semibold text-on-surface">
                      {analysisResult.title}
                    </h2>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      disabled={
                        isReconstructing ||
                        !loadedImage ||
                        !imageGenCap.supportsImageGeneration ||
                        !imageGenCap.supportsImageToImage
                      }
                      title={
                        !loadedImage
                          ? 'Upload a reference image first.'
                          : !imageGenCap.supportsImageToImage
                            ? `Disabled: ${imageGenCap.id} does not support image-to-image generation.`
                            : `Generate from untouched reference using ${settings.imageGenModel}`
                      }
                      onClick={() => void handleInAppReconstruct()}
                      className="inline-flex items-center gap-1.5 px-4 py-2 rounded bg-success text-on-success text-[13px] font-semibold hover:opacity-95 disabled:opacity-50 transition-opacity whitespace-nowrap"
                    >
                      {isReconstructing ? (
                        <>
                          <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                          <span>Generating ({reconstructElapsedSeconds.toFixed(1)}s)...</span>
                        </>
                      ) : (
                        <>
                          <Wand2 className="w-3.5 h-3.5" aria-hidden="true" />
                          <span>Generate Image from Reference</span>
                        </>
                      )}
                    </button>

                    <button
                      type="button"
                      onClick={() => void copyText(stripRedundantIntroFromPrompt(editablePrompt), 'master')}
                      className="inline-flex items-center gap-1.5 px-4 py-2 rounded bg-primary-container text-on-primary-container text-[13px] font-semibold hover:opacity-95 transition-opacity whitespace-nowrap"
                    >
                      {copiedKey === 'master' ? (
                        <>
                          <Check className="w-3.5 h-3.5" aria-hidden="true" />
                          <span>Copied Prompt</span>
                        </>
                      ) : (
                        <>
                          <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                          <span>Copy Prompt</span>
                        </>
                      )}
                    </button>

                    <button
                      type="button"
                      disabled={!editablePrompt.trim()}
                      onClick={handleDownloadPromptTxt}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded bg-surface-container-high border border-outline-variant text-[13px] font-semibold text-on-surface hover:border-primary disabled:opacity-50 transition-colors whitespace-nowrap"
                    >
                      <Download className="w-3.5 h-3.5 text-primary" aria-hidden="true" />
                      <span>Download Prompt</span>
                    </button>

                    <button
                      type="button"
                      disabled={!loadedImage || isAnalyzing}
                      onClick={() => void runAnalysis(true)}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded bg-surface-container-high border border-outline-variant text-[13px] font-semibold text-on-surface hover:border-primary disabled:opacity-50 transition-colors whitespace-nowrap"
                    >
                      <RefreshCw className={`w-3.5 h-3.5 text-primary ${isAnalyzing ? 'animate-spin' : ''}`} aria-hidden="true" />
                      <span>Regenerate Prompt</span>
                    </button>

                    <button
                      type="button"
                      disabled={!loadedImage}
                      onClick={handleClearImage}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded bg-surface-container-high border border-outline-variant text-[13px] font-semibold text-on-surface hover:border-error disabled:opacity-50 transition-colors whitespace-nowrap"
                    >
                      <X className="w-3.5 h-3.5 text-error" aria-hidden="true" />
                      <span>Clear Image</span>
                    </button>

                    <button
                      type="button"
                      disabled={!loadedImage}
                      onClick={() => void handleDownloadPackageZip()}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded bg-surface-container-high border border-primary/50 text-[13px] font-semibold text-on-surface hover:border-primary disabled:opacity-50 transition-colors whitespace-nowrap"
                    >
                      <Archive className="w-3.5 h-3.5 text-primary" aria-hidden="true" />
                      <span>Download Prompt + Reference Package</span>
                    </button>

                    <button
                      type="button"
                      onClick={() =>
                        void copyText(
                          buildPromptWithReferenceInstructions(
                            stripRedundantIntroFromPrompt(editablePrompt)
                          ),
                          'master-with-guide'
                        )
                      }
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded bg-surface-container-high border border-outline-variant text-[13px] font-semibold text-on-surface hover:border-primary transition-colors whitespace-nowrap"
                    >
                      {copiedKey === 'master-with-guide' ? (
                        <>
                          <Check className="w-3.5 h-3.5 text-success" aria-hidden="true" />
                          <span>Copied Prompt + Ref Guide</span>
                        </>
                      ) : (
                        <>
                          <ClipboardCheck className="w-3.5 h-3.5 text-primary" aria-hidden="true" />
                          <span>Copy Prompt + Ref Instructions</span>
                        </>
                      )}
                    </button>

                    <button
                      type="button"
                      onClick={() => setShowComparisonModal(true)}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded bg-surface-container-high border border-outline-variant text-[13px] font-semibold text-on-surface hover:border-primary transition-colors whitespace-nowrap"
                    >
                      <Eye className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Compare &amp; Verify</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => void handleSaveEditedToHistory()}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded bg-surface-container-high border border-outline-variant text-[13px] font-semibold text-on-surface hover:border-primary transition-colors whitespace-nowrap"
                    >
                      {copiedKey === 'saved' ? (
                        <>
                          <Check className="w-3.5 h-3.5 text-success" aria-hidden="true" />
                          <span>Saved</span>
                        </>
                      ) : (
                        <>
                          <BookmarkCheck className="w-3.5 h-3.5" aria-hidden="true" />
                          <span>Save Edits</span>
                        </>
                      )}
                    </button>
                  </div>
                </div>

                {/* Unsupported Image Model / Missing Image Pre-Check Banner (Fallbacks C & D) */}
                {(!imageGenCap.supportsImageToImage || !loadedImage) && (
                  <div className="rounded border border-warning/40 bg-warning/10 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-[12px] text-on-surface">
                    <span>
                      {!loadedImage
                        ? 'Original reference image missing — upload a reference image on the left to enable reference-locked reconstruction.'
                        : `In-app image generation disabled: "${imageGenCap.id}" does not support image-to-image conditioning. Select a supported model in Settings or use Download Prompt + Reference Package below.`}
                    </span>
                    <button
                      type="button"
                      onClick={onNavigateSettings}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-surface-container-lowest border border-outline-variant text-[11px] font-semibold hover:border-primary"
                    >
                      <Settings className="w-3 h-3 text-primary" aria-hidden="true" />
                      <span>Model Settings</span>
                    </button>
                  </div>
                )}

                {packageStatusMsg && (
                  <div className="rounded border border-success/40 bg-success/10 px-3.5 py-2 text-[12px] text-success flex items-center gap-2">
                    <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden="true" />
                    <span>{packageStatusMsg}</span>
                  </div>
                )}

                {/* External Reference Image Attachment Guide & Direct Generation Status */}
                <div
                  className={`rounded border px-3.5 py-3 text-[12px] leading-[18px] flex flex-col gap-3 ${
                    reconstructionMode === 'precision'
                      ? 'bg-warning/10 border-warning/40 text-on-surface'
                      : showAttachHint
                        ? 'bg-primary-container/20 border-primary text-on-surface'
                        : 'bg-surface-container-lowest border-outline-variant text-on-surface-variant'
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="text-on-surface font-semibold">
                      {reconstructionMode === 'precision'
                        ? 'Mode C (Text-Only Prompt): Attach the original image manually in external generators for layout lock'
                        : 'External AI Workflow (Clipboard text cannot attach binary image files)'}
                    </div>
                    <div className="flex flex-wrap items-center gap-1 bg-surface-container p-1 rounded border border-outline-variant">
                      {(['chatgpt', 'gemini', 'flux', 'midjourney'] as ExternalPlatformId[]).map((pid) => (
                        <button
                          key={pid}
                          type="button"
                          onClick={() => setExternalPlatform(pid)}
                          className={`px-2 py-0.5 rounded text-[11px] font-semibold transition-colors ${
                            externalPlatform === pid
                              ? 'bg-primary-container text-on-primary-container'
                              : 'text-on-surface-variant hover:text-on-surface'
                          }`}
                        >
                          {EXTERNAL_PLATFORM_GUIDES[pid].label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <p className="text-[12px] text-on-surface-variant">
                    {EXTERNAL_PLATFORM_GUIDES[externalPlatform].tip}
                  </p>

                  <ol className="list-decimal list-inside text-[11px] text-on-surface space-y-0.5 bg-surface-container/80 rounded px-3 py-2 border border-outline-variant">
                    <li>Click <strong>Download Original Reference</strong> (or <strong>Download Prompt + Reference Package</strong> for all files in one ZIP).</li>
                    <li>Click <strong>Copy Reconstruction Prompt</strong> (copies text only — browsers cannot attach binary images via text paste).</li>
                    <li>{EXTERNAL_PLATFORM_GUIDES[externalPlatform].attachStep}</li>
                    <li>Upload/attach the untouched original image first before generating.</li>
                    <li>Paste the copied reconstruction prompt into the same message.</li>
                    <li>Submit and upload the external result back into <strong>Compare &amp; Verify</strong> to inspect accuracy.</li>
                  </ol>

                  {isReconstructing && reconstructStatusText && (
                    <div className="flex items-center gap-2 text-[12px] font-mono text-primary pt-1 border-t border-outline-variant/60">
                      <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" aria-hidden="true" />
                      <span>{reconstructStatusText}</span>
                    </div>
                  )}

                  <div className="flex flex-wrap items-center gap-2 pt-1 border-t border-outline-variant/60">
                    <button
                      type="button"
                      disabled={!loadedImage}
                      onClick={handleExportOriginal}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant text-[12px] font-semibold text-on-surface hover:border-primary disabled:opacity-50 transition-colors"
                    >
                      <Download className="w-3.5 h-3.5 text-primary" aria-hidden="true" />
                      <span>Download Original Reference</span>
                    </button>

                    <button
                      type="button"
                      disabled={!loadedImage}
                      onClick={() => void handleDownloadPackageZip()}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-primary/40 text-[12px] font-semibold text-on-surface hover:border-primary disabled:opacity-50 transition-colors"
                    >
                      <Archive className="w-3.5 h-3.5 text-primary" aria-hidden="true" />
                      <span>Download Prompt + Reference Package (.zip)</span>
                    </button>

                    <button
                      type="button"
                      disabled={!loadedImage}
                      onClick={() => void handleCopyOriginalImageToClipboard()}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant text-[12px] font-semibold text-on-surface hover:border-primary disabled:opacity-50 transition-colors"
                    >
                      {copiedKey === 'orig-img' ? (
                        <>
                          <Check className="w-3.5 h-3.5 text-success" aria-hidden="true" />
                          <span>Copied Image (PNG)</span>
                        </>
                      ) : (
                        <>
                          <ImageIcon className="w-3.5 h-3.5 text-primary" aria-hidden="true" />
                          <span>Copy Original Image (PNG)</span>
                        </>
                      )}
                    </button>

                    {reconstructedImageUrl && (
                      <button
                        type="button"
                        onClick={handleDownloadReconstructed}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-success/40 text-success text-[12px] font-semibold hover:border-success transition-colors"
                      >
                        <Download className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Download Generated Image</span>
                      </button>
                    )}
                  </div>
                </div>

                {/* Inline Side-by-Side Comparison when Generated */}
                {reconstructedImageUrl && loadedImage && (
                  <div className="rounded-lg bg-surface-container-lowest border border-success/40 p-4 flex flex-col gap-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-col gap-0.5">
                        <span className="font-headline text-[15px] font-semibold text-on-surface">
                          Generated Image vs. Original Reference
                        </span>
                        <span className="font-mono text-[11px] text-outline tabular-nums">
                          {reconstructMetadata
                            ? reconstructMetadata.conditioningSummary ||
                              `Verified Reference: ${reconstructMetadata.referenceDimensions} (${(reconstructMetadata.referenceBytes / 1024).toFixed(0)} KB) · AR ${reconstructMetadata.aspectRatioUsed} · ${reconstructMetadata.model}`
                            : `${loadedImage.originalWidth}×${loadedImage.originalHeight} px · Untouched original preserved`}
                        </span>
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          disabled={isRunningAutoLoop || isReconstructing}
                          onClick={() => void handleAnalyzeDifferencesAndImprove()}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-primary-container text-on-primary-container text-[12px] font-semibold hover:opacity-95 disabled:opacity-50"
                        >
                          <Sparkles className={`w-3.5 h-3.5 ${isRunningAutoLoop ? 'animate-spin' : ''}`} aria-hidden="true" />
                          <span>{isRunningAutoLoop ? 'Improving...' : 'Analyze Differences & Improve'}</span>
                        </button>
                        <button
                          type="button"
                          disabled={isReconstructing}
                          onClick={() => void handleInAppReconstruct()}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant text-[12px] font-semibold text-on-surface hover:border-primary disabled:opacity-50"
                        >
                          <RefreshCw className={`w-3.5 h-3.5 ${isReconstructing ? 'animate-spin' : ''}`} aria-hidden="true" />
                          <span>Generate Again</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => setShowComparisonModal(true)}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant text-[12px] font-semibold text-on-surface hover:border-primary"
                        >
                          <Eye className="w-3.5 h-3.5 text-primary" aria-hidden="true" />
                          <span>Overlay &amp; Heatmap</span>
                        </button>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      <div className="flex flex-col gap-1.5">
                        <div className="flex items-center justify-between text-[11px] font-mono">
                          <span className="text-outline">LEFT · Original Reference Image</span>
                          <span className="text-on-surface-variant tabular-nums">
                            {loadedImage.originalWidth}×{loadedImage.originalHeight}
                          </span>
                        </div>
                        <div className="rounded overflow-hidden border border-outline-variant bg-surface-container aspect-[16/10]">
                          <img
                            src={loadedImage.originalDataUrl || loadedImage.dataUrl}
                            alt="Original reference"
                            className="w-full h-full object-contain"
                          />
                        </div>
                      </div>
                      <div className="flex flex-col gap-1.5">
                        <div className="flex items-center justify-between text-[11px] font-mono">
                          <span className="text-success">
                            {correctedImageUrl ? 'RIGHT · Mask-Corrected Image' : 'RIGHT · Generated Reconstruction'}
                          </span>
                          {comparisonMetrics && (
                            <span className="text-primary tabular-nums">
                              Overall {comparisonMetrics.compositeSimilarityPct ?? Number((comparisonMetrics.ssim * 100).toFixed(1))}% · SSIM {comparisonMetrics.ssim.toFixed(2)}
                            </span>
                          )}
                        </div>
                        <div className="rounded overflow-hidden border border-success/40 bg-surface-container aspect-[16/10]">
                          <img
                            src={comparisonImageUrl || reconstructedImageUrl}
                            alt="Generated reconstruction"
                            className="w-full h-full object-contain"
                          />
                        </div>
                      </div>
                    </div>

                    {comparisonMetrics && (
                      <div className="grid grid-cols-3 sm:grid-cols-6 gap-1.5 text-[11px] font-mono">
                        <div className="rounded bg-surface-container border border-outline-variant px-2 py-1">
                          <span className="text-outline block text-[9px]">Overall</span>
                          <span className="text-primary font-bold tabular-nums">{comparisonMetrics.compositeSimilarityPct}%</span>
                        </div>
                        <div className="rounded bg-surface-container border border-outline-variant px-2 py-1">
                          <span className="text-outline block text-[9px]">Color</span>
                          <span className="text-on-surface font-bold tabular-nums">{comparisonMetrics.colorSimilarityPct ?? comparisonMetrics.colorDistributionPct}%</span>
                        </div>
                        <div className="rounded bg-surface-container border border-outline-variant px-2 py-1">
                          <span className="text-outline block text-[9px]">Text</span>
                          <span className="text-on-surface font-bold tabular-nums">{comparisonMetrics.textSimilarityPct ?? comparisonMetrics.edgeSimilarityPct}%</span>
                        </div>
                        <div className="rounded bg-surface-container border border-outline-variant px-2 py-1">
                          <span className="text-outline block text-[9px]">Composition</span>
                          <span className="text-on-surface font-bold tabular-nums">{comparisonMetrics.compositionSimilarityPct ?? comparisonMetrics.spatialAlignmentPct}%</span>
                        </div>
                        <div className="rounded bg-surface-container border border-outline-variant px-2 py-1">
                          <span className="text-outline block text-[9px]">Character</span>
                          <span className="text-on-surface font-bold tabular-nums">{comparisonMetrics.characterSimilarityPct ?? comparisonMetrics.spatialAlignmentPct}%</span>
                        </div>
                        <div className="rounded bg-surface-container border border-outline-variant px-2 py-1">
                          <span className="text-outline block text-[9px]">Obj Position</span>
                          <span className="text-on-surface font-bold tabular-nums">{comparisonMetrics.objectPositionSimilarityPct ?? comparisonMetrics.spatialAlignmentPct}%</span>
                        </div>
                      </div>
                    )}

                    <div className="flex flex-wrap items-center gap-2 pt-1">
                      <button
                        type="button"
                        onClick={handleExportOriginal}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant text-[12px] font-semibold text-on-surface hover:border-primary"
                      >
                        <Download className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Download Original</span>
                      </button>
                      <button
                        type="button"
                        onClick={handleDownloadReconstructed}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-success text-on-success text-[12px] font-semibold hover:opacity-95"
                      >
                        <Download className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Download Reconstructed Image</span>
                      </button>
                      {correctedImageUrl && (
                        <button
                          type="button"
                          onClick={handleDownloadCorrected}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-primary-container text-on-primary-container text-[12px] font-semibold hover:opacity-95"
                        >
                          <Download className="w-3.5 h-3.5" aria-hidden="true" />
                          <span>Download Corrected Image</span>
                        </button>
                      )}
                    </div>
                  </div>
                )}

                <div className="relative">
                  <textarea
                    value={editablePrompt}
                    onChange={(e) => setEditablePrompt(e.target.value)}
                    rows={7}
                    aria-label="Editable reconstruction prompt"
                    className="w-full rounded bg-surface-container-lowest border border-outline-variant p-4 font-mono text-[13px] leading-[21px] text-on-surface focus:border-primary focus:outline-none"
                  />
                  {isReformatting && (
                    <div className="absolute inset-0 rounded bg-surface-container-lowest/80 flex items-center justify-center gap-2 text-[13px] text-primary">
                      <RefreshCw className="w-4 h-4 animate-spin" aria-hidden="true" />
                      <span>Adapting reconstruction prompt...</span>
                    </div>
                  )}
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 text-[12px] font-mono text-outline tabular-nums">
                  <span>{(editablePrompt || '').length} characters</span>
                  <span>
                    Canvas: {analysisResult.structuredSpec?.canvas.width || loadedImage?.originalWidth} ×{' '}
                    {analysisResult.structuredSpec?.canvas.height || loadedImage?.originalHeight} px ·{' '}
                    {analysisResult.suggestedAspectRatio}
                  </span>
                </div>

                {/* Uncertainties Warning (never fabricate unreadable text/details) */}
                {uncertaintiesList.length > 0 && (
                  <div className="rounded bg-warning/10 border border-warning/40 px-3.5 py-2.5 flex flex-col gap-1 text-[12px]">
                    <span className="inline-flex items-center gap-1.5 font-semibold text-warning">
                      <AlertTriangle className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Reported Uncertainties (Unreadable / Occluded Regions)</span>
                    </span>
                    <ul className="list-disc list-inside text-on-surface-variant space-y-0.5">
                      {uncertaintiesList.map((u, i) => (
                        <li key={i}>{u}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {/* Negative Constraints */}
                <div className="pt-3 border-t border-outline-variant flex flex-col gap-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[12px] text-outline">Negative Instructions</span>
                    <button
                      type="button"
                      onClick={() => void copyText(editableNegative, 'negative')}
                      className="inline-flex items-center gap-1 text-[12px] font-semibold text-primary hover:underline"
                    >
                      {copiedKey === 'negative' ? 'Copied' : 'Copy Negative'}
                    </button>
                  </div>
                  <input
                    type="text"
                    value={editableNegative}
                    onChange={(e) => setEditableNegative(e.target.value)}
                    aria-label="Negative prompt constraints"
                    className="w-full rounded bg-surface-container-lowest border border-outline-variant px-3.5 py-2 font-mono text-[12px] text-on-surface-variant focus:border-primary focus:outline-none"
                  />
                </div>

                {/* Exact OCR Text */}
                {(textElementsList.length > 0 || Boolean(analysisResult?.extractedText?.length)) && (
                  <div className="pt-3 border-t border-outline-variant flex flex-col gap-2">
                    <span className="font-mono text-[11px] text-outline">
                      Exact OCR Text ({textElementsList.length || analysisResult.extractedText.length}{' '}
                      elements · Verbatim Typography Position Lock)
                    </span>
                    {textElementsList.length > 0 ? (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                        {textElementsList.map((item, idx) => (
                          <div
                            key={`${item.content}-${idx}`}
                            className="rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 flex flex-col gap-0.5"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-mono text-[12px] text-primary break-words">
                                &ldquo;{item.content}&rdquo;
                              </span>
                              <span
                                className="w-3 h-3 rounded-xs border border-white/20 shrink-0"
                                style={{ backgroundColor: item.sampledColorHex || item.color }}
                                title={`Text Color: ${item.sampledColorHex || item.color}`}
                              />
                            </div>
                            <span className="font-mono text-[11px] text-outline tabular-nums">
                              {item.fontFamily || item.style} · {item.fontWeight} ·{' '}
                              {item.fontSizePct ? `${item.fontSizePct}% H` : 'auto'} ·{' '}
                              {item.sampledColorHex || item.color} · {item.alignment} · x:
                              {item.position.x}% y:{item.position.y}% ({item.position.width}×
                              {item.position.height}%)
                            </span>
                            {(item.effects || item.letterSpacing || item.rotation) && (
                              <span className="font-mono text-[10px] text-on-surface-variant">
                                {[
                                  item.letterSpacing ? `Tracking: ${item.letterSpacing}` : '',
                                  item.rotation ? `Rot: ${item.rotation}°` : '',
                                  item.effects ? `Effects: ${item.effects}` : '',
                                ]
                                  .filter(Boolean)
                                  .join(' · ')}
                              </span>
                            )}
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="flex flex-wrap gap-1.5">
                        {analysisResult.extractedText.map((t, i) => (
                          <span
                            key={i}
                            className="px-2.5 py-1 rounded bg-surface-container-lowest border border-outline-variant font-mono text-[12px] text-primary"
                          >
                            &ldquo;{t}&rdquo;
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {/* Spatial Color Map & Gradient Profile (Pixel-Sampled + HSV + 10 Color Map Buckets) */}
                {(Boolean(activeSpatialColorMap?.regions?.length) ||
                  colorPaletteList.length > 0 ||
                  Boolean(analysisResult?.layers?.colorSwatches?.length)) && (
                  <div className="pt-3 border-t border-outline-variant flex flex-col gap-3">
                    {activeSpatialColorMap && activeSpatialColorMap.regions.length > 0 && (
                      <div className="flex flex-col gap-2">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="font-mono text-[11px] text-outline">
                            Measured Pixel Spatial Color Map (HEX · RGB · HSV)
                          </span>
                          <span className="font-mono text-[11px] text-primary tabular-nums">
                            Gradient: {activeSpatialColorMap.gradient.direction}
                            {activeSpatialColorMap.statistics
                              ? ` · Bright ${activeSpatialColorMap.statistics.brightnessPct}% · Sat ${activeSpatialColorMap.statistics.saturationPct}% · Contrast ${activeSpatialColorMap.statistics.contrastPct}% · ${activeSpatialColorMap.statistics.colorTemperature.toUpperCase()}`
                              : ''}
                          </span>
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
                          {activeSpatialColorMap.regions.map((reg, idx) => (
                            <button
                              key={`${reg.region}-${idx}`}
                              type="button"
                              onClick={() =>
                                void copyText(
                                  `${reg.hex} (${reg.rgb}${reg.hsv ? ` · ${reg.hsv}` : ''})`,
                                  `reg-${idx}`
                                )
                              }
                              className="flex items-center justify-between gap-2 rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-1.5 text-[11px] font-mono hover:border-primary transition-colors text-left"
                            >
                              <span className="flex items-center gap-2 min-w-0">
                                <span
                                  className="w-3.5 h-3.5 rounded-xs border border-white/15 shrink-0"
                                  style={{ backgroundColor: reg.hex }}
                                />
                                <span className="text-on-surface-variant truncate">{reg.region}</span>
                              </span>
                              <span className="text-on-surface shrink-0 tabular-nums">
                                {copiedKey === `reg-${idx}`
                                  ? 'Copied'
                                  : `${reg.hex}${reg.hsv ? ` · ${reg.hsv}` : ''}`}
                              </span>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    {activeSpatialColorMap?.buckets && (
                      <div className="grid grid-cols-2 sm:grid-cols-5 gap-1.5 text-[10px] font-mono">
                        {(
                          [
                            ['Main BG', activeSpatialColorMap.buckets.mainBackground],
                            ['Secondary BG', activeSpatialColorMap.buckets.secondaryBackground],
                            ['Characters', activeSpatialColorMap.buckets.characterColors],
                            ['Clothing', activeSpatialColorMap.buckets.clothingColors],
                            ['Robot', activeSpatialColorMap.buckets.robotColors],
                            ['UI Surfaces', activeSpatialColorMap.buckets.uiColors],
                            ['Text', activeSpatialColorMap.buckets.textColors],
                            ['Borders', activeSpatialColorMap.buckets.borderColors],
                            ['Neon Glow', activeSpatialColorMap.buckets.neonGlowColors],
                            ['Highlights', activeSpatialColorMap.buckets.highlightColors],
                          ] as Array<[string, string[]]>
                        )
                          .filter(([, hexes]) => hexes.length > 0)
                          .map(([label, hexes]) => (
                            <div
                              key={label}
                              className="rounded bg-surface-container-lowest border border-outline-variant px-2 py-1.5 flex flex-col gap-1"
                            >
                              <span className="text-outline">{label}</span>
                              <div className="flex flex-wrap items-center gap-1">
                                {hexes.slice(0, 4).map((hx) => (
                                  <span
                                    key={hx}
                                    title={hx}
                                    className="inline-flex items-center gap-1 text-on-surface"
                                  >
                                    <span
                                      className="w-2.5 h-2.5 rounded-xs border border-white/20"
                                      style={{ backgroundColor: hx }}
                                    />
                                    <span>{hx}</span>
                                  </span>
                                ))}
                              </div>
                            </div>
                          ))}
                      </div>
                    )}

                    {(colorPaletteList.length > 0 ||
                      Boolean(analysisResult?.layers?.colorSwatches?.length)) && (
                      <div className="flex flex-col gap-2">
                        <span className="font-mono text-[11px] text-outline">
                          Regional Palette &amp; Gradient Swatches (HEX · RGB · HSV)
                        </span>
                        <div className="flex flex-wrap items-center gap-2">
                          {(colorPaletteList.length > 0
                            ? colorPaletteList
                            : analysisResult.layers.colorSwatches.map((s) => ({
                                hex: s.hex,
                                rgb: s.rgb || '',
                                hsv: s.hsv || '',
                                name: s.name,
                                role: '',
                                region: '',
                                sharePct: undefined,
                              }))
                          ).map((swatch, idx) => (
                            <button
                              key={`${swatch.hex}-${idx}`}
                              type="button"
                              onClick={() =>
                                void copyText(
                                  swatch.rgb
                                    ? `${swatch.hex} (${swatch.rgb}${swatch.hsv ? ` · ${swatch.hsv}` : ''})`
                                    : swatch.hex,
                                  `swatch-${idx}`
                                )
                              }
                              title={`Copy ${swatch.hex}${swatch.rgb ? ` / ${swatch.rgb}` : ''}${swatch.hsv ? ` / ${swatch.hsv}` : ''}`}
                              className="inline-flex items-center gap-2 px-2.5 py-1.5 rounded bg-surface-container-lowest border border-outline-variant text-[11px] font-mono text-on-surface hover:border-primary transition-colors"
                            >
                              <span
                                className="w-3.5 h-3.5 rounded-sm border border-white/15 shrink-0"
                                style={{ backgroundColor: swatch.hex }}
                              />
                              <span>
                                {copiedKey === `swatch-${idx}`
                                  ? 'Copied'
                                  : `${swatch.region ? `${swatch.region}: ` : ''}${swatch.hex}${
                                      swatch.rgb ? ` · ${swatch.rgb}` : ''
                                    }${swatch.hsv ? ` · ${swatch.hsv}` : ''}`}
                              </span>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Subject Orientation & Pose Lock Report Card */}
              {analysisResult?.structuredSpec?.orientationReport && (
                <div className="rounded-lg bg-surface-container/80 border border-outline-variant p-6 flex flex-col gap-3">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="font-headline text-[16px] font-semibold text-on-surface flex items-center gap-2">
                      <Sliders className="w-4 h-4 text-primary" aria-hidden="true" />
                      <span>Subject Orientation &amp; Pose Lock Report</span>
                    </h3>
                    <span className="font-mono text-[11px] font-semibold text-success bg-success/10 px-2.5 py-1 rounded border border-success/30">
                      Zero-Drift Orientation Locked
                    </span>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-[12px] font-mono">
                    <div className="rounded bg-surface-container-lowest border border-outline-variant p-2.5">
                      <span className="text-outline block text-[10px]">Facing Direction</span>
                      <span className="text-on-surface font-bold">
                        {analysisResult.structuredSpec.orientationReport.subjectFacingDirection}
                      </span>
                    </div>
                    <div className="rounded bg-surface-container-lowest border border-outline-variant p-2.5">
                      <span className="text-outline block text-[10px]">Head Side in Frame</span>
                      <span className="text-on-surface font-bold">
                        {analysisResult.structuredSpec.orientationReport.headSideInFrame} ({analysisResult.structuredSpec.orientationReport.headDirection})
                      </span>
                    </div>
                    <div className="rounded bg-surface-container-lowest border border-outline-variant p-2.5">
                      <span className="text-outline block text-[10px]">Body Extension</span>
                      <span className="text-on-surface font-bold">
                        {analysisResult.structuredSpec.orientationReport.bodyExtension}
                      </span>
                    </div>
                    <div className="rounded bg-surface-container-lowest border border-outline-variant p-2.5">
                      <span className="text-outline block text-[10px]">Camera &amp; Rotation Angle</span>
                      <span className="text-on-surface font-bold">
                        {analysisResult.structuredSpec.orientationReport.cameraAngle} · {analysisResult.structuredSpec.orientationReport.headRotation}
                      </span>
                    </div>
                  </div>
                  <p className="text-[12px] text-on-surface-variant bg-surface-container-lowest/70 rounded p-2.5 border border-outline-variant">
                    <strong>Pose Summary:</strong> {analysisResult.structuredSpec.orientationReport.poseSummary}
                  </p>
                </div>
              )}
              {characterIdentitiesList.length > 0 && (
                <div className="rounded-lg bg-surface-container/80 border border-outline-variant p-6 flex flex-col gap-3">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="font-headline text-[16px] font-semibold text-on-surface">
                      Character &amp; Robot Identity Preservation ({characterIdentitiesList.length})
                    </h3>
                    <span className="font-mono text-[11px] text-primary">
                      Locked Identity Traits
                    </span>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    {characterIdentitiesList.map((ch) => (
                      <div
                        key={ch.id}
                        className="rounded bg-surface-container-lowest border border-outline-variant p-3.5 flex flex-col gap-2 text-[12px]"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-semibold text-on-surface">
                            {ch.name}{' '}
                            <span className="font-mono text-[10px] text-primary uppercase ml-1">
                              [{ch.kind}]
                            </span>
                          </span>
                          <span className="font-mono text-[11px] text-outline tabular-nums">
                            ({ch.position.x}%, {ch.position.y}%) · {ch.position.width}×{ch.position.height}%
                          </span>
                        </div>
                        {ch.kind === 'robot' && ch.robotTraits ? (
                          <div className="grid grid-cols-1 gap-1 text-[11px] text-on-surface-variant">
                            {ch.robotTraits.headShape && <div><strong className="text-on-surface">Head:</strong> {ch.robotTraits.headShape}</div>}
                            {ch.robotTraits.eyeGeometry && <div><strong className="text-on-surface">Eyes / Glow:</strong> {ch.robotTraits.eyeGeometry} {ch.robotTraits.eyeGlowColor ? `(${ch.robotTraits.eyeGlowColor})` : ''}</div>}
                            {ch.robotTraits.headphones && <div><strong className="text-on-surface">Headphones:</strong> {ch.robotTraits.headphones}</div>}
                            {ch.robotTraits.antennaAndAccessories && <div><strong className="text-on-surface">Accessories:</strong> {ch.robotTraits.antennaAndAccessories}</div>}
                            {ch.robotTraits.chestLogo && <div><strong className="text-on-surface">Chest Emblem:</strong> {ch.robotTraits.chestLogo}</div>}
                            {ch.robotTraits.materialAndSurfaceFinish && <div><strong className="text-on-surface">Surface:</strong> {ch.robotTraits.materialAndSurfaceFinish}</div>}
                            {ch.robotTraits.poseAndOrientation && <div><strong className="text-on-surface">Pose:</strong> {ch.robotTraits.poseAndOrientation}</div>}
                          </div>
                        ) : ch.humanTraits ? (
                          <div className="grid grid-cols-1 gap-1 text-[11px] text-on-surface-variant">
                            {(ch.humanTraits.faceShape || ch.humanTraits.facialExpression) && (
                              <div><strong className="text-on-surface">Face / Expression:</strong> {[ch.humanTraits.faceShape, ch.humanTraits.facialExpression].filter(Boolean).join(' · ')}</div>
                            )}
                            {(ch.humanTraits.hairColor || ch.humanTraits.hairstyle) && (
                              <div><strong className="text-on-surface">Hair:</strong> {[ch.humanTraits.hairColor, ch.humanTraits.hairLength, ch.humanTraits.hairstyle].filter(Boolean).join(' · ')}</div>
                            )}
                            {ch.humanTraits.glassesDesign && (
                              <div><strong className="text-on-surface">Glasses:</strong> {ch.humanTraits.glassesDesign}</div>
                            )}
                            {ch.humanTraits.clothingColorAndDesign && (
                              <div><strong className="text-on-surface">Clothing:</strong> {ch.humanTraits.clothingColorAndDesign}</div>
                            )}
                            {(ch.humanTraits.pose || ch.humanTraits.handAndFingerPositions) && (
                              <div><strong className="text-on-surface">Pose &amp; Hands:</strong> {[ch.humanTraits.pose, ch.humanTraits.handAndFingerPositions].filter(Boolean).join(' · ')}</div>
                            )}
                            {(ch.humanTraits.headToBodyRatio || ch.humanTraits.cameraAngle) && (
                              <div><strong className="text-on-surface">Proportions / Angle:</strong> {[ch.humanTraits.headToBodyRatio, ch.humanTraits.cameraAngle, ch.humanTraits.orientation].filter(Boolean).join(' · ')}</div>
                            )}
                          </div>
                        ) : null}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Cropped Reference Regions Gallery */}
              {croppedRegions.length > 0 && (
                <div className="rounded-lg bg-surface-container/80 border border-outline-variant p-6 flex flex-col gap-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="font-headline text-[16px] font-semibold text-on-surface">
                        Cropped Reference Regions ({croppedRegions.length})
                      </h3>
                      <p className="text-[12px] text-on-surface-variant">
                        Extracted directly from the untouched original image and sent alongside the full reference during reconstruction.
                      </p>
                    </div>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                    {croppedRegions.map((crop) => (
                      <div
                        key={crop.id}
                        className="rounded bg-surface-container-lowest border border-outline-variant p-2.5 flex flex-col gap-2"
                      >
                        <div className="aspect-[16/10] rounded overflow-hidden bg-surface-container border border-outline-variant">
                          <img
                            src={crop.dataUrl}
                            alt={crop.label}
                            className="w-full h-full object-contain"
                          />
                        </div>
                        <div className="flex flex-col gap-0.5 text-[10px] font-mono">
                          <span className="text-on-surface font-semibold truncate" title={crop.label}>
                            {crop.label}
                          </span>
                          <span className="text-outline tabular-nums">
                            {crop.width}×{crop.height} px · {crop.dominantHex}
                          </span>
                        </div>
                        <a
                          href={crop.dataUrl}
                          download={`${crop.id}.png`}
                          className="inline-flex items-center justify-center gap-1 px-2 py-1 rounded bg-surface-container-high border border-outline-variant text-[10px] font-semibold text-on-surface hover:border-primary"
                        >
                          <Download className="w-3 h-3 text-primary" aria-hidden="true" />
                          <span>Download Crop</span>
                        </a>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Hybrid Layered SVG & Typography Reconstruction */}
              {loadedImage && (
                <div className="rounded-lg bg-surface-container/80 border border-outline-variant p-6 flex flex-col gap-4">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <h3 className="font-headline text-[16px] font-semibold text-on-surface">
                        Hybrid Layered SVG &amp; Typography Reconstruction
                      </h3>
                      <p className="text-[12px] text-on-surface-variant">
                        Can preserve exact untouched original text pixels underneath or render an editable SVG typography &amp; UI vector layer.
                      </p>
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={handleDownloadLayeredSvg}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant text-[12px] font-semibold text-on-surface hover:border-primary whitespace-nowrap"
                      >
                        <Download className="w-3.5 h-3.5 text-primary" aria-hidden="true" />
                        <span>Export Layered SVG</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleDownloadLayeredPng()}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant text-[12px] font-semibold text-on-surface hover:border-primary whitespace-nowrap"
                      >
                        <FileDown className="w-3.5 h-3.5 text-success" aria-hidden="true" />
                        <span>Export Composite PNG</span>
                      </button>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-3 text-[12px]">
                    <label className="inline-flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={layerShowArtwork}
                        onChange={(e) => setLayerShowArtwork(e.target.checked)}
                        className="accent-[#5B4CE8]"
                      />
                      <span>Base Artwork Layer</span>
                    </label>
                    <label className="inline-flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={layerShowUiBoxes}
                        onChange={(e) => setLayerShowUiBoxes(e.target.checked)}
                        className="accent-[#5B4CE8]"
                      />
                      <span>Vector UI Containers</span>
                    </label>
                    <label className="inline-flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={layerShowTypography}
                        onChange={(e) => setLayerShowTypography(e.target.checked)}
                        className="accent-[#5B4CE8]"
                      />
                      <span>Typography Layer ({editableTextLayers.length})</span>
                    </label>
                    <label className="inline-flex items-center gap-1.5 cursor-pointer text-success">
                      <input
                        type="checkbox"
                        checked={layerPreserveOriginalTextPixels}
                        onChange={(e) => setLayerPreserveOriginalTextPixels(e.target.checked)}
                        className="accent-[#5B4CE8]"
                      />
                      <span>Preserve Original Text Pixels</span>
                    </label>
                    {!layerPreserveOriginalTextPixels && (
                      <label className="inline-flex items-center gap-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={layerPatchTextBackdrops}
                          onChange={(e) => setLayerPatchTextBackdrops(e.target.checked)}
                          className="accent-[#5B4CE8]"
                        />
                        <span>Patch-Clean Text Regions</span>
                      </label>
                    )}
                    {(comparisonImageUrl || reconstructedImageUrl) && (
                      <label className="inline-flex items-center gap-1.5 cursor-pointer text-primary">
                        <input
                          type="checkbox"
                          checked={layerUseGeneratedBase}
                          onChange={(e) => setLayerUseGeneratedBase(e.target.checked)}
                          className="accent-[#5B4CE8]"
                        />
                        <span>Composite Over Generated Image</span>
                      </label>
                    )}
                  </div>

                  <div className="relative rounded-lg overflow-hidden border border-outline-variant bg-surface-container-lowest">
                    <svg
                      viewBox={`0 0 ${loadedImage.originalWidth} ${loadedImage.originalHeight}`}
                      className="w-full max-h-[300px] block mx-auto"
                    >
                      {layerShowArtwork ? (
                        <image
                          href={activeCompositorBaseUrl}
                          x={0}
                          y={0}
                          width={loadedImage.originalWidth}
                          height={loadedImage.originalHeight}
                          preserveAspectRatio="xMidYMid meet"
                        />
                      ) : (
                        <rect
                          x={0}
                          y={0}
                          width={loadedImage.originalWidth}
                          height={loadedImage.originalHeight}
                          fill="#0B0B14"
                        />
                      )}
                      {layerShowUiBoxes &&
                        objectsList
                          .filter((o) =>
                            /button|panel|pill|card|tablet|badge|list|header|screen|ui/i.test(
                              `${o.name} ${o.description}`
                            )
                          )
                          .map((o, idx) => {
                            const bx =
                              ((o.position.x - o.position.width / 2) / 100) *
                              loadedImage.originalWidth;
                            const by =
                              ((o.position.y - o.position.height / 2) / 100) *
                              loadedImage.originalHeight;
                            const bw = Math.max(
                              20,
                              (o.position.width / 100) * loadedImage.originalWidth
                            );
                            const bh = Math.max(
                              14,
                              (o.position.height / 100) * loadedImage.originalHeight
                            );
                            return (
                              <rect
                                key={`svg-ui-${idx}`}
                                x={bx}
                                y={by}
                                width={bw}
                                height={bh}
                                rx={10}
                                fill={o.sampledColorHex || '#161626'}
                                fillOpacity={0.82}
                                stroke={o.sampledBorderHex || '#6D5DF6'}
                                strokeWidth={2}
                              />
                            );
                          })}
                      {layerPatchTextBackdrops &&
                        editableTextLayers.map((t, idx) => {
                          const lay = computeTextNodeLayout(
                            t,
                            loadedImage.originalWidth,
                            loadedImage.originalHeight
                          );
                          return (
                            <rect
                              key={`svg-patch-${idx}`}
                              x={lay.boxX}
                              y={lay.boxY}
                              width={lay.boxW}
                              height={lay.boxH}
                              rx={6}
                              fill={lay.bgFill}
                              fillOpacity={0.95}
                            />
                          );
                        })}
                      {layerShowTypography &&
                        layerPreserveOriginalTextPixels &&
                        origReferenceUrl && (
                          <defs>
                            {editableTextLayers.map((t, idx) => {
                              const lay = computeTextNodeLayout(
                                t,
                                loadedImage.originalWidth,
                                loadedImage.originalHeight
                              );
                              return (
                                <clipPath key={`preview-clip-${idx}`} id={`preview-text-clip-${idx}`}>
                                  <rect x={lay.boxX} y={lay.boxY} width={lay.boxW} height={lay.boxH} rx={4} />
                                </clipPath>
                              );
                            })}
                          </defs>
                        )}
                      {layerShowTypography &&
                        layerPreserveOriginalTextPixels &&
                        origReferenceUrl &&
                        editableTextLayers.map((_, idx) => (
                          <image
                            key={`preview-orig-txt-${idx}`}
                            href={origReferenceUrl}
                            x={0}
                            y={0}
                            width={loadedImage.originalWidth}
                            height={loadedImage.originalHeight}
                            preserveAspectRatio="none"
                            clipPath={`url(#preview-text-clip-${idx})`}
                          />
                        ))}
                      {layerShowTypography &&
                        !layerPreserveOriginalTextPixels &&
                        editableTextLayers.map((t, idx) => {
                          const lay = computeTextNodeLayout(
                            t,
                            loadedImage.originalWidth,
                            loadedImage.originalHeight
                          );
                          const fontWeightNum = Number(lay.fontWeight);
                          return lay.lines.length <= 1 ? (
                            <text
                              key={`svg-txt-${idx}`}
                              x={lay.xPos}
                              y={lay.cy}
                              textAnchor={lay.anchor as 'start' | 'middle' | 'end'}
                              dominantBaseline="central"
                              fontFamily={lay.fontFamily}
                              fontSize={lay.fontSize}
                              fontWeight={fontWeightNum}
                              fill={lay.fill}
                              stroke="#000000"
                              strokeOpacity={0.35}
                              strokeWidth={1}
                              paintOrder="stroke"
                            >
                              {lay.lines[0]}
                            </text>
                          ) : (
                            <text
                              key={`svg-txt-${idx}`}
                              textAnchor={lay.anchor as 'start' | 'middle' | 'end'}
                              dominantBaseline="central"
                              fontFamily={lay.fontFamily}
                              fontSize={lay.fontSize}
                              fontWeight={fontWeightNum}
                              fill={lay.fill}
                              stroke="#000000"
                              strokeOpacity={0.35}
                              strokeWidth={1}
                              paintOrder="stroke"
                            >
                              {lay.lines.map((line, lIdx) => (
                                <tspan
                                  key={lIdx}
                                  x={lay.xPos}
                                  y={lay.firstLineY + lIdx * lay.lineHeight}
                                >
                                  {line}
                                </tspan>
                              ))}
                            </text>
                          );
                        })}
                    </svg>
                  </div>

                  {editableTextLayers.length > 0 && (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 max-h-[180px] overflow-y-auto pr-1">
                      {editableTextLayers.map((t, idx) => (
                        <div
                          key={`edit-layer-${idx}`}
                          className="flex items-center gap-2 rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-1.5"
                        >
                          <input
                            type="color"
                            value={
                              /^#[0-9A-Fa-f]{6}$/.test(t.sampledColorHex || t.color)
                                ? t.sampledColorHex || t.color
                                : '#FFFFFF'
                            }
                            aria-label={`Layer ${idx + 1} color`}
                            onChange={(e) => {
                              const next = [...editableTextLayers];
                              next[idx] = {
                                ...next[idx],
                                color: e.target.value,
                                sampledColorHex: e.target.value,
                              };
                              setEditableTextLayers(next);
                            }}
                            className="w-5 h-5 rounded border-0 bg-transparent cursor-pointer shrink-0"
                          />
                          <input
                            type="text"
                            value={t.content}
                            aria-label={`Edit text layer ${idx + 1}`}
                            onChange={(e) => {
                              const next = [...editableTextLayers];
                              next[idx] = { ...next[idx], content: e.target.value };
                              setEditableTextLayers(next);
                            }}
                            className="flex-1 min-w-0 bg-transparent font-mono text-[11px] text-on-surface focus:outline-none"
                          />
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* Object Position Map (0-100% Coordinates) */}
              {(objectsList.length > 0 || Boolean(analysisResult?.boundingBoxes?.length)) && (
                <div className="rounded-lg bg-surface-container/80 border border-outline-variant p-6 flex flex-col gap-3">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="font-headline text-[16px] font-semibold text-on-surface">
                      Object Position Map (0–100% Normalized)
                    </h3>
                    <button
                      type="button"
                      onClick={() => setShowOverlayBoxes((prev) => !prev)}
                      className="text-[12px] font-mono text-primary hover:underline"
                    >
                      {showOverlayBoxes ? 'Hide Preview Overlay' : 'Show Overlay on Preview'}
                    </button>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-[12px]">
                    {objectsList.length > 0
                      ? objectsList.map((obj, idx) => (
                          <div
                            key={`${obj.id}-${idx}`}
                            className="rounded bg-surface-container-lowest border border-outline-variant px-3 py-2.5 flex flex-col gap-1"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-semibold text-on-surface truncate">
                                {obj.name || obj.id.replace(/_/g, ' ')}
                              </span>
                              <span className="font-mono text-primary shrink-0 tabular-nums">
                                x:{obj.position.x}% y:{obj.position.y}% · {obj.position.width}×
                                {obj.position.height}%
                              </span>
                            </div>
                            <p className="text-[12px] text-on-surface-variant line-clamp-2">
                              {obj.description}
                            </p>
                            <span className="font-mono text-[10px] text-outline flex items-center gap-1.5">
                              {obj.sampledColorHex && (
                                <span
                                  className="inline-block w-2.5 h-2.5 rounded-xs border border-white/20"
                                  style={{ backgroundColor: obj.sampledColorHex }}
                                />
                              )}
                              <span>
                                Layer: {obj.layer} · Rot: {obj.rotation}° · {obj.importance}
                                {obj.sampledColorHex ? ` · Pixel: ${obj.sampledColorHex}` : ''}
                              </span>
                            </span>
                          </div>
                        ))
                      : analysisResult.boundingBoxes.map((box, idx) => (
                          <div
                            key={`${box.object}-${idx}`}
                            className="rounded bg-surface-container-lowest border border-outline-variant px-3 py-2 flex items-center justify-between gap-2"
                          >
                            <span className="font-semibold text-on-surface truncate">
                              {box.object}
                            </span>
                            <span className="font-mono text-outline shrink-0 tabular-nums">
                              x:{box.x}% y:{box.y}% · {box.width}×{box.height}%
                            </span>
                          </div>
                        ))}
                  </div>
                </div>
              )}

              {/* 7-Layer Visual Breakdown */}
              <div className="rounded-lg bg-surface-container/80 border border-outline-variant p-6 flex flex-col gap-4">
                <h3 className="font-headline text-[18px] font-semibold text-on-surface flex items-center gap-2">
                  <Layers className="w-5 h-5 text-primary" aria-hidden="true" />
                  <span>7-Layer Reconstruction Breakdown</span>
                </h3>
                <div className="divide-y divide-outline-variant">
                  {layerItems.map((layer) => (
                    <div key={layer.key} className="py-3.5 first:pt-0 last:pb-0 flex flex-col gap-1.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[13px] font-semibold text-on-surface">
                          <span className="font-mono text-primary mr-2">{layer.index}</span>
                          {layer.label}
                        </span>
                        <button
                          type="button"
                          onClick={() => void copyText(layer.value, layer.key)}
                          className="text-[12px] text-on-surface-variant hover:text-primary transition-colors"
                        >
                          {copiedKey === layer.key ? 'Copied' : 'Copy'}
                        </button>
                      </div>
                      <p className="text-[14px] leading-[21px] text-on-surface-variant">
                        {layer.value}
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            </>
          )}
        </section>
      </div>

      {/* Visual Difference & Verification Modal */}
      {showComparisonModal && loadedImage && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Visual Difference & Verification"
          className="fixed inset-0 z-50 bg-black/80 backdrop-blur-md flex items-center justify-center p-4"
          onClick={() => setShowComparisonModal(false)}
        >
          <div
            className="max-w-[1020px] w-full max-h-[90vh] overflow-y-auto rounded-lg bg-surface-container border border-outline-variant p-6 flex flex-col gap-5"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="font-headline text-[22px] font-bold text-on-surface">
                  Visual Difference &amp; Verification
                </h2>
                <p className="text-[13px] text-on-surface-variant">
                  Inspect side-by-side layout, semi-transparent overlay, pixel difference heatmap, and separate CV metrics. Similarity scores never claim exact pixel identity without verification.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShowComparisonModal(false)}
                aria-label="Close modal"
                className="p-2 rounded bg-surface-container-high border border-outline-variant text-on-surface hover:border-primary"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <input
              ref={compareInputRef}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void handleComparisonUpload(file);
                e.target.value = '';
              }}
            />

            {diffError && (
              <div className="rounded bg-error-container/70 border border-error/40 px-3.5 py-2 text-[13px] text-on-error-container">
                {diffError}
              </div>
            )}

            {autoLoopProgress && (
              <div className="rounded bg-primary-container/20 border border-primary/40 px-3.5 py-2 text-[12px] font-mono text-primary">
                {autoLoopProgress}
              </div>
            )}

            {/* Comparison Mode Tabs */}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-1.5 bg-surface-container-lowest p-1 rounded border border-outline-variant">
                {(
                  [
                    ['side-by-side', 'Side-by-Side'],
                    ['slider', 'Split Slider'],
                    ['overlay', 'Overlay Blend'],
                    ['boxes', 'Bounding Box Comparison'],
                    ['heatmap', 'Difference Heatmap'],
                    ['mask', 'Correction Mask'],
                  ] as Array<[ComparisonViewMode, string]>
                ).map(([modeId, label]) => (
                  <button
                    key={modeId}
                    type="button"
                    onClick={() => setComparisonViewMode(modeId)}
                    className={`px-3 py-1.5 rounded text-[12px] font-semibold transition-colors whitespace-nowrap ${
                      comparisonViewMode === modeId
                        ? 'bg-primary-container text-on-primary-container'
                        : 'text-on-surface-variant hover:text-on-surface'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {comparisonImageUrl && (
                  <button
                    type="button"
                    disabled={isRunningAutoLoop || isReconstructing}
                    onClick={() => void handleAnalyzeDifferencesAndImprove()}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-primary-container text-on-primary-container text-[12px] font-semibold hover:opacity-95 disabled:opacity-50"
                  >
                    <Sparkles className={`w-3.5 h-3.5 ${isRunningAutoLoop ? 'animate-spin' : ''}`} aria-hidden="true" />
                    <span>{isRunningAutoLoop ? 'Improving...' : 'Analyze Differences & Improve'}</span>
                  </button>
                )}
                {comparisonImageUrl && Boolean(analysisResult?.structuredSpec?.textElements?.length) && (
                  <button
                    type="button"
                    onClick={() => void handleApplyTextPixelRetention()}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-success/40 text-success text-[12px] font-semibold hover:border-success"
                  >
                    <CheckCircle2 className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Lock Original Text Pixels</span>
                  </button>
                )}
                <button
                  type="button"
                  disabled={
                    isReconstructing ||
                    !loadedImage ||
                    !imageGenCap.supportsImageGeneration ||
                    !imageGenCap.supportsImageToImage
                  }
                  onClick={() => void handleInAppReconstruct()}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-success text-on-success text-[12px] font-semibold hover:opacity-95 disabled:opacity-50"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${isReconstructing ? 'animate-spin' : ''}`} aria-hidden="true" />
                  <span>{isReconstructing ? 'Generating...' : 'Generate Again'}</span>
                </button>
                <button
                  type="button"
                  onClick={handleExportOriginal}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant text-[12px] font-semibold text-on-surface hover:border-primary"
                >
                  <Download className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Download Original</span>
                </button>
                {(reconstructedImageUrl || comparisonImageUrl) && (
                  <button
                    type="button"
                    onClick={handleDownloadReconstructed}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant text-[12px] font-semibold text-on-surface hover:border-primary"
                  >
                    <Download className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Download Reconstructed Image</span>
                  </button>
                )}
                {correctedImageUrl && (
                  <button
                    type="button"
                    onClick={handleDownloadCorrected}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-primary/50 text-primary text-[12px] font-semibold hover:border-primary"
                  >
                    <Download className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Download Corrected Image</span>
                  </button>
                )}
                {(comparisonMetrics || diffReport) && (
                  <button
                    type="button"
                    onClick={handleSaveCorrectionInstructions}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant text-[12px] font-semibold text-on-surface hover:border-primary"
                  >
                    <FileDown className="w-3.5 h-3.5 text-primary" aria-hidden="true" />
                    <span>Save Correction Instructions</span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => compareInputRef.current?.click()}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-surface-container-high border border-outline-variant text-[12px] font-semibold text-primary hover:border-primary"
                >
                  <Upload className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>{comparisonImageUrl ? 'Replace Generated' : 'Upload Generated Image'}</span>
                </button>
              </div>
            </div>

            {!comparisonImageUrl ? (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="flex flex-col gap-2">
                  <span className="font-mono text-[12px] text-outline">
                    LEFT · Original Reference Image ({loadedImage.originalWidth} × {loadedImage.originalHeight} px)
                  </span>
                  <div className="rounded-lg overflow-hidden border border-outline-variant bg-surface-container-lowest aspect-[4/3]">
                    <img
                      src={loadedImage.originalDataUrl || loadedImage.dataUrl}
                      alt="Original reference"
                      referrerPolicy="no-referrer"
                      className="w-full h-full object-contain"
                    />
                  </div>
                </div>
                <div className="mt-6 rounded-lg border border-dashed border-outline-variant bg-surface-container-lowest aspect-[4/3] flex flex-col items-center justify-center p-4 text-center gap-3">
                  <Wand2 className="w-6 h-6 text-primary" aria-hidden="true" />
                  <span className="text-[14px] font-semibold text-on-surface">
                    RIGHT · Generate Directly or Upload Output
                  </span>
                  <div className="flex flex-wrap items-center justify-center gap-2">
                    <button
                      type="button"
                      disabled={
                        isReconstructing ||
                        !loadedImage ||
                        !imageGenCap.supportsImageGeneration ||
                        !imageGenCap.supportsImageToImage
                      }
                      onClick={() => void handleInAppReconstruct()}
                      className="inline-flex items-center gap-1.5 px-4 py-2 rounded bg-success text-on-success text-[12px] font-semibold hover:opacity-95 disabled:opacity-50"
                    >
                      <Wand2 className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Generate Image from Reference</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => compareInputRef.current?.click()}
                      className="inline-flex items-center gap-1.5 px-3 py-2 rounded bg-surface-container-high border border-outline-variant text-[12px] font-semibold text-on-surface hover:border-primary"
                    >
                      <Upload className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Upload External Output</span>
                    </button>
                  </div>
                  <span className="text-[11px] text-on-surface-variant">
                    Computes real SSIM, PSNR, CIELAB Delta E 2000, Sobel Edge IoU, Bounding Box Deltas, Difference Heatmap, Correction Mask, and OCR Audit
                  </span>
                </div>
              </div>
            ) : (
              <>
                {comparisonViewMode === 'side-by-side' && (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div className="flex flex-col gap-1.5">
                      <span className="font-mono text-[12px] text-outline">
                        LEFT · Original Reference Image ({comparisonMetrics?.originalDims})
                      </span>
                      <div className="rounded-lg overflow-hidden border border-outline-variant bg-surface-container-lowest aspect-[16/10]">
                        <img
                          src={loadedImage.originalDataUrl || loadedImage.dataUrl}
                          alt="Original reference"
                          className="w-full h-full object-contain"
                        />
                      </div>
                    </div>
                    <div className="flex flex-col gap-1.5">
                      <span className="font-mono text-[12px] text-primary">
                        RIGHT · {correctedImageUrl ? 'Mask-Corrected Output' : 'Generated Reconstruction'} ({comparisonMetrics?.generatedDims})
                      </span>
                      <div className="rounded-lg overflow-hidden border border-outline-variant bg-surface-container-lowest aspect-[16/10]">
                        <img
                          src={comparisonImageUrl}
                          alt="Reconstructed output"
                          className="w-full h-full object-contain"
                        />
                      </div>
                    </div>
                  </div>
                )}

                {comparisonViewMode === 'slider' && (
                  <div className="flex flex-col gap-2">
                    <div className="flex items-center justify-between text-[12px] font-mono text-outline">
                      <span>Before / After Split Slider</span>
                      <span className="tabular-nums">{sliderPosition}% Original</span>
                    </div>
                    <div className="relative rounded-lg overflow-hidden border border-outline-variant bg-surface-container-lowest aspect-[16/9]">
                      <img
                        src={comparisonImageUrl}
                        alt="Generated layer"
                        className="absolute inset-0 w-full h-full object-contain"
                      />
                      <div
                        className="absolute inset-0 overflow-hidden"
                        style={{ clipPath: `inset(0 ${100 - sliderPosition}% 0 0)` }}
                      >
                        <img
                          src={loadedImage.originalDataUrl || loadedImage.dataUrl}
                          alt="Original layer"
                          className="w-full h-full object-contain"
                        />
                      </div>
                      <div
                        className="absolute inset-y-0 w-0.5 bg-primary pointer-events-none"
                        style={{ left: `${sliderPosition}%` }}
                      />
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      value={sliderPosition}
                      aria-label="Before and after comparison slider"
                      onChange={(e) => setSliderPosition(Number(e.target.value))}
                      className="w-full accent-[#5B4CE8] cursor-pointer"
                    />
                  </div>
                )}

                {comparisonViewMode === 'overlay' && (
                  <div className="flex flex-col gap-2">
                    <div className="flex items-center justify-between text-[12px] font-mono text-outline">
                      <span>Semi-Transparent Overlay Comparison</span>
                      <span className="tabular-nums">Reconstructed Opacity: {overlayOpacity}%</span>
                    </div>
                    <div className="relative rounded-lg overflow-hidden border border-outline-variant bg-surface-container-lowest aspect-[16/9]">
                      <img
                        src={loadedImage.originalDataUrl || loadedImage.dataUrl}
                        alt="Original base"
                        className="absolute inset-0 w-full h-full object-contain"
                      />
                      <img
                        src={comparisonImageUrl}
                        alt="Reconstructed overlay"
                        style={{ opacity: overlayOpacity / 100 }}
                        className="absolute inset-0 w-full h-full object-contain"
                      />
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      value={overlayOpacity}
                      aria-label="Overlay opacity slider"
                      onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                      className="w-full accent-[#5B4CE8] cursor-pointer"
                    />
                  </div>
                )}

                {comparisonViewMode === 'boxes' && comparisonMetrics && (
                  <div className="flex flex-col gap-3">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[12px] font-mono text-outline">
                      <span>Bounding Box Comparison (Green = Matched · Amber = Minor Drift · Red = Divergent)</span>
                      <span>
                        {comparisonMetrics.boxComparisonDeltas?.length || 0} tracked regions
                      </span>
                    </div>
                    <div className="relative rounded-lg overflow-hidden border border-outline-variant bg-surface-container-lowest aspect-[16/9]">
                      <img
                        src={comparisonImageUrl}
                        alt="Generated with expected bounding boxes"
                        className="w-full h-full object-contain"
                      />
                      <div className="absolute inset-0 pointer-events-none">
                        {(comparisonMetrics.boxComparisonDeltas || []).map((box) => {
                          const borderCls =
                            box.status === 'matched'
                              ? 'border-emerald-400 bg-emerald-400/10 text-emerald-300'
                              : box.status === 'minor_drift'
                              ? 'border-amber-400 bg-amber-400/10 text-amber-300'
                              : 'border-rose-500 bg-rose-500/15 text-rose-300';
                          return (
                            <div
                              key={box.id}
                              style={{
                                left: `${box.bounds.x}%`,
                                top: `${box.bounds.y}%`,
                                width: `${box.bounds.width}%`,
                                height: `${box.bounds.height}%`,
                              }}
                              className={`absolute border rounded-xs ${borderCls}`}
                            >
                              <span className="inline-block bg-surface-container-lowest/90 font-mono text-[9px] px-1 truncate max-w-full">
                                {box.label} ({box.regionPixelDiffPct}% diff)
                              </span>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                    {Boolean(comparisonMetrics.boxComparisonDeltas?.length) && (
                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 max-h-[180px] overflow-y-auto text-[11px] font-mono">
                        {comparisonMetrics.boxComparisonDeltas!.map((box) => (
                          <div
                            key={`tbl-${box.id}`}
                            className="rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-1.5 flex flex-col gap-0.5"
                          >
                            <div className="flex items-center justify-between gap-1">
                              <span className="text-on-surface font-semibold truncate">{box.label}</span>
                              <span
                                className={
                                  box.status === 'matched'
                                    ? 'text-success'
                                    : box.status === 'minor_drift'
                                    ? 'text-warning'
                                    : 'text-error'
                                }
                              >
                                {box.status}
                              </span>
                            </div>
                            <span className="text-outline tabular-nums">
                              SSIM {box.regionSsim} · ΔE {box.regionDeltaE} · Edge {box.regionEdgeIoU}%
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {comparisonViewMode === 'heatmap' && comparisonMetrics && (
                  <div className="flex flex-col gap-2">
                    <div className="flex items-center justify-between text-[12px] font-mono text-outline">
                      <span>CIELAB Delta E Heatmap (Teal = Accurate · Amber/Crimson = Divergent)</span>
                      <span className="tabular-nums">
                        Mean ΔE: {comparisonMetrics.meanDeltaE2000} · P95 ΔE: {comparisonMetrics.p95DeltaE2000}
                      </span>
                    </div>
                    <div className="rounded-lg overflow-hidden border border-outline-variant bg-surface-container-lowest aspect-[16/9]">
                      <img
                        src={comparisonMetrics.diffHeatmapDataUrl}
                        alt="CIELAB Delta E difference heatmap"
                        className="w-full h-full object-contain"
                      />
                    </div>
                  </div>
                )}

                {comparisonViewMode === 'mask' && comparisonMetrics && (
                  <div className="flex flex-col gap-2">
                    <div className="flex items-center justify-between text-[12px] font-mono text-outline">
                      <span>Targeted Binary Edit Mask (White = Regions to Repair · Black = Protected)</span>
                      <span className="tabular-nums">
                        Divergent Pixels: {comparisonMetrics.pixelDiffPct}%
                      </span>
                    </div>
                    <div className="rounded-lg overflow-hidden border border-outline-variant bg-surface-container-lowest aspect-[16/9]">
                      <img
                        src={comparisonMetrics.correctionMaskDataUrl}
                        alt="Binary targeted edit mask"
                        className="w-full h-full object-contain"
                      />
                    </div>
                  </div>
                )}
              </>
            )}

            {comparisonImageUrl && comparisonMetrics && (
              <div className="flex flex-col gap-5 pt-3 border-t border-outline-variant">
                {/* Honest Composite Similarity Banner */}
                <div
                  className={`rounded border px-3.5 py-2.5 flex flex-col gap-1 text-[12px] ${
                    !comparisonMetrics.orientationMatch ||
                    comparisonMetrics.horizontalFlipDetected ||
                    comparisonMetrics.verticalFlipDetected
                      ? 'bg-error-container/40 border-error/50 text-on-error-container'
                      : comparisonMetrics.pixelDiffPct <= 0.1 && comparisonMetrics.ssim >= 0.995
                      ? 'bg-success/10 border-success/40 text-success'
                      : 'bg-warning/10 border-warning/40 text-on-surface'
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold flex items-center gap-1.5">
                      {!comparisonMetrics.orientationMatch ||
                      comparisonMetrics.horizontalFlipDetected ||
                      comparisonMetrics.verticalFlipDetected ? (
                        <>
                          <AlertTriangle className="w-4 h-4 text-error shrink-0" aria-hidden="true" />
                          <span>
                            ORIENTATION / HORIZONTAL FLIP MISMATCH DETECTED: Subject direction is reversed or mirrored relative to the original reference!
                          </span>
                        </>
                      ) : comparisonMetrics.pixelDiffPct <= 0.1 && comparisonMetrics.ssim >= 0.995 ? (
                        'Verified Pixel-Identical Match'
                      ) : (
                        'Visual Differences Detected — Not a Pixel-Identical Replica'
                      )}
                    </span>
                    <span className="font-mono text-[13px] font-bold tabular-nums">
                      Overall Similarity:{' '}
                      {comparisonMetrics.compositeSimilarityPct ??
                        Number((comparisonMetrics.ssim * 100).toFixed(1))}
                      %
                    </span>
                  </div>
                  {comparisonMetrics.orientationCheckSummary && (
                    <span className="font-mono text-[11px] text-on-surface font-semibold pt-0.5">
                      {comparisonMetrics.orientationCheckSummary}
                    </span>
                  )}
                  {comparisonMetrics.metricsDisclaimer && (
                    <span className="text-[11px] text-on-surface-variant pt-0.5">
                      {comparisonMetrics.metricsDisclaimer}
                    </span>
                  )}
                </div>

                {/* 6 Sub-Score Category Cards */}
                <div className="grid grid-cols-2 sm:grid-cols-6 gap-2.5">
                  <div className="rounded bg-surface-container-lowest border border-primary/40 p-3">
                    <span className="font-mono text-[10px] text-outline block">Overall Similarity</span>
                    <span className="font-mono text-[16px] font-bold text-primary tabular-nums">
                      {comparisonMetrics.compositeSimilarityPct ??
                        Number((comparisonMetrics.ssim * 100).toFixed(1))}%
                    </span>
                  </div>
                  <div className="rounded bg-surface-container-lowest border border-outline-variant p-3">
                    <span className="font-mono text-[10px] text-outline block">Color Similarity</span>
                    <span className="font-mono text-[16px] font-bold text-on-surface tabular-nums">
                      {comparisonMetrics.colorSimilarityPct ?? comparisonMetrics.colorDistributionPct}%
                    </span>
                  </div>
                  <div className="rounded bg-surface-container-lowest border border-outline-variant p-3">
                    <span className="font-mono text-[10px] text-outline block">Text Accuracy</span>
                    <span className="font-mono text-[16px] font-bold text-on-surface tabular-nums">
                      {comparisonMetrics.textSimilarityPct ?? comparisonMetrics.edgeSimilarityPct}%
                    </span>
                  </div>
                  <div className="rounded bg-surface-container-lowest border border-outline-variant p-3">
                    <span className="font-mono text-[10px] text-outline block">Composition</span>
                    <span className="font-mono text-[16px] font-bold text-on-surface tabular-nums">
                      {comparisonMetrics.compositionSimilarityPct ?? comparisonMetrics.spatialAlignmentPct}%
                    </span>
                  </div>
                  <div className="rounded bg-surface-container-lowest border border-outline-variant p-3">
                    <span className="font-mono text-[10px] text-outline block">Character Match</span>
                    <span className="font-mono text-[16px] font-bold text-on-surface tabular-nums">
                      {comparisonMetrics.characterSimilarityPct ?? comparisonMetrics.spatialAlignmentPct}%
                    </span>
                  </div>
                  <div className="rounded bg-surface-container-lowest border border-outline-variant p-3">
                    <span className="font-mono text-[10px] text-outline block">Object Position</span>
                    <span className="font-mono text-[16px] font-bold text-on-surface tabular-nums">
                      {comparisonMetrics.objectPositionSimilarityPct ?? comparisonMetrics.spatialAlignmentPct}%
                    </span>
                  </div>
                </div>

                {/* Low-level Signal Telemetry */}
                <div className="grid grid-cols-2 sm:grid-cols-6 gap-2.5 text-[11px] font-mono">
                  <div className="rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-2">
                    <span className="text-outline block text-[10px]">SSIM</span>
                    <span className="text-on-surface font-bold tabular-nums">{comparisonMetrics.ssim.toFixed(3)}</span>
                  </div>
                  <div className="rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-2">
                    <span className="text-outline block text-[10px]">Mean / P95 ΔE</span>
                    <span className="text-on-surface font-bold tabular-nums">
                      {comparisonMetrics.meanDeltaE2000} / {comparisonMetrics.p95DeltaE2000}
                    </span>
                  </div>
                  <div className="rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-2">
                    <span className="text-outline block text-[10px]">Pixel Diff (&gt;5ΔE)</span>
                    <span className="text-on-surface font-bold tabular-nums">{comparisonMetrics.pixelDiffPct}%</span>
                  </div>
                  <div className="rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-2">
                    <span className="text-outline block text-[10px]">Sobel Edge IoU</span>
                    <span className="text-on-surface font-bold tabular-nums">{comparisonMetrics.edgeSimilarityPct}%</span>
                  </div>
                  <div className="rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-2">
                    <span className="text-outline block text-[10px]">Brightness / Sat Δ</span>
                    <span className="text-on-surface font-bold tabular-nums">
                      {comparisonMetrics.brightnessDeltaPct ?? 0}% / {comparisonMetrics.saturationDeltaPct ?? 0}%
                    </span>
                  </div>
                  <div className="rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-2">
                    <span className="text-outline block text-[10px]">PSNR / Dimensions</span>
                    <span className="text-on-surface font-bold tabular-nums">
                      {comparisonMetrics.psnrDb} dB ·{' '}
                      {comparisonMetrics.widthMatch && comparisonMetrics.heightMatch
                        ? 'Exact'
                        : comparisonMetrics.aspectMatch
                        ? 'Matched AR'
                        : 'Differs'}
                    </span>
                  </div>
                </div>

                {/* Regional Delta E Sector Analysis */}
                {comparisonMetrics.regionDeltas.length > 0 && (
                  <div className="grid grid-cols-1 sm:grid-cols-5 gap-2 text-[11px] font-mono">
                    {comparisonMetrics.regionDeltas.map((rd) => (
                      <div
                        key={rd.region}
                        className="rounded bg-surface-container-lowest border border-outline-variant px-2.5 py-2 flex flex-col gap-0.5"
                      >
                        <span className="text-outline truncate" title={rd.region}>
                          {rd.region}
                        </span>
                        <span className="text-on-surface tabular-nums">
                          ΔE {rd.deltaE} · {rd.pixelDiffPct}% diff
                        </span>
                      </div>
                    ))}
                  </div>
                )}

                {/* AI Discrepancy Audit & Priority-Ordered Correction */}
                <div className="rounded-lg bg-surface-container-lowest border border-outline-variant p-4 flex flex-col gap-3">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <h3 className="font-headline text-[16px] font-semibold text-on-surface">
                        AI Discrepancy Audit &amp; Priority-Ordered Mask Correction
                      </h3>
                      <p className="text-[12px] text-on-surface-variant">
                        Detects OCR text errors, typography drift, character identity mismatches, layout shifts, and color Delta E drift.
                      </p>
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        disabled={isRunningAiDiff}
                        onClick={() => void handleRunAiVisualDiff()}
                        className="inline-flex items-center gap-2 px-4 py-2 rounded bg-surface-container-high border border-outline-variant text-on-surface text-[13px] font-semibold hover:border-primary disabled:opacity-50 whitespace-nowrap"
                      >
                        {isRunningAiDiff ? (
                          <>
                            <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
                            <span>Auditing Differences...</span>
                          </>
                        ) : (
                          <>
                            <ScanEye className="w-4 h-4 text-primary" aria-hidden="true" />
                            <span>Detect Mismatches</span>
                          </>
                        )}
                      </button>
                      <button
                        type="button"
                        disabled={isRunningAutoLoop || isReconstructing}
                        onClick={() => void handleAnalyzeDifferencesAndImprove()}
                        className="inline-flex items-center gap-2 px-4 py-2 rounded bg-primary-container text-on-primary-container text-[13px] font-semibold hover:opacity-95 disabled:opacity-50 whitespace-nowrap"
                      >
                        <Sparkles className={`w-4 h-4 ${isRunningAutoLoop ? 'animate-spin' : ''}`} aria-hidden="true" />
                        <span>Analyze Differences &amp; Improve</span>
                      </button>
                    </div>
                  </div>

                  {diffReport && (
                    <div className="flex flex-col gap-3 pt-2 border-t border-outline-variant text-[13px]">
                      <p className="text-on-surface">{diffReport.summary}</p>

                      {diffReport.ocrDiffSummary && (
                        <div className="rounded bg-surface-container/60 border border-outline-variant px-3 py-2 flex flex-wrap gap-4 text-[11px] font-mono">
                          <span className="text-success tabular-nums">
                            Matched OCR: {diffReport.ocrDiffSummary.matchedCount}
                          </span>
                          <span className="text-error tabular-nums">
                            Missing OCR: {diffReport.ocrDiffSummary.missingTexts.length}
                          </span>
                          <span className="text-warning tabular-nums">
                            Altered OCR: {diffReport.ocrDiffSummary.alteredTexts.length}
                          </span>
                          <span className="text-primary tabular-nums">
                            Shifted OCR: {diffReport.ocrDiffSummary.shiftedTexts.length}
                          </span>
                        </div>
                      )}

                      {Boolean(diffReport.prioritizedCorrections?.length) && (
                        <div className="rounded bg-surface-container/60 border border-outline-variant p-3 flex flex-col gap-1.5">
                          <span className="font-mono text-[11px] text-primary">
                            Priority-Ordered Correction Plan (1 = Text → 8 = Shadows/Reflections)
                          </span>
                          <ol className="space-y-1 text-[12px]">
                            {diffReport.prioritizedCorrections!.map((c, idx) => (
                              <li key={idx} className="text-on-surface-variant">
                                <span className="font-mono text-primary mr-1.5">
                                  #{c.priority} [{c.category}]
                                </span>
                                {c.targetRegion ? (
                                  <span className="font-mono text-outline mr-1.5">
                                    ({c.targetRegion})
                                  </span>
                                ) : null}
                                {c.issue}
                              </li>
                            ))}
                          </ol>
                        </div>
                      )}

                      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                        {[
                          { label: 'Color Difference Report', items: diffReport.colorMismatches },
                          {
                            label: 'Typography Difference Report',
                            items:
                              diffReport.typographyReport && diffReport.typographyReport.length > 0
                                ? diffReport.typographyReport
                                : diffReport.textMismatches,
                          },
                          {
                            label: 'Character Difference Report',
                            items: diffReport.characterMismatches || [],
                          },
                          { label: 'Object & Spatial Shifts', items: diffReport.spatialMismatches },
                          { label: 'OCR Text Mismatches', items: diffReport.textMismatches },
                          { label: 'Missing or Added Elements', items: diffReport.missingOrAddedElements },
                        ].map((group) => (
                          <div
                            key={group.label}
                            className="rounded bg-surface-container/60 border border-outline-variant p-3 flex flex-col gap-1"
                          >
                            <span className="font-mono text-[11px] text-primary">{group.label}</span>
                            {group.items.length > 0 ? (
                              <ul className="list-disc list-inside text-[12px] text-on-surface-variant space-y-1">
                                {group.items.map((item, i) => (
                                  <li key={i}>{item}</li>
                                ))}
                              </ul>
                            ) : (
                              <span className="text-[12px] text-outline">No mismatches detected.</span>
                            )}
                          </div>
                        ))}
                      </div>

                      {diffReport.correctionPrompt && (
                        <div className="flex flex-col gap-2 pt-2">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="font-mono text-[12px] text-success">
                              Targeted Correction Prompt (Anchored to Original Image + Crops + Mask)
                            </span>
                            <div className="flex items-center gap-3">
                              <button
                                type="button"
                                disabled={isReconstructing}
                                onClick={() =>
                                  void handleInAppReconstruct(diffReport.correctionPrompt, true)
                                }
                                className="inline-flex items-center gap-1 text-[12px] font-semibold text-on-surface hover:text-primary disabled:opacity-50"
                              >
                                <Wand2 className="w-3.5 h-3.5" aria-hidden="true" />
                                <span>Apply Mask Correction In-App</span>
                              </button>
                              <button
                                type="button"
                                onClick={() => void copyText(diffReport.correctionPrompt, 'correction')}
                                className="inline-flex items-center gap-1 text-[12px] font-semibold text-primary hover:underline"
                              >
                                {copiedKey === 'correction' ? 'Copied Fix Prompt' : 'Copy Correction Prompt'}
                              </button>
                            </div>
                          </div>
                          <p className="rounded bg-surface-container border border-outline-variant p-3 font-mono text-[12px] leading-[19px] text-on-surface">
                            {diffReport.correctionPrompt}
                          </p>
                        </div>
                      )}
                    </div>
                  )}

                  {correctionHistory.length > 0 && (
                    <div className="pt-2 border-t border-outline-variant flex flex-col gap-1.5">
                      <span className="font-mono text-[11px] text-outline">
                        Automated Correction Passes ({correctionHistory.length})
                      </span>
                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 text-[11px] font-mono">
                        {correctionHistory.map((pass) => (
                          <div
                            key={pass.attempt}
                            className="rounded bg-surface-container border border-outline-variant px-2.5 py-2 flex flex-col gap-0.5"
                          >
                            <span className="text-primary font-semibold">
                              Pass #{pass.attempt} · Overall {pass.metrics.compositeSimilarityPct}%
                            </span>
                            <span className="text-outline">
                              SSIM {pass.metrics.ssim} · ΔE {pass.metrics.meanDeltaE2000} · {pass.modelUsed}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            <div className="flex justify-end pt-2 border-t border-outline-variant">
              <button
                type="button"
                onClick={() => setShowComparisonModal(false)}
                className="px-5 py-2.5 rounded bg-primary-container text-on-primary-container text-[14px] font-semibold hover:opacity-95"
              >
                Close Verification
              </button>
            </div>
          </div>
        </div>
      )}
    </main>
  );
}
