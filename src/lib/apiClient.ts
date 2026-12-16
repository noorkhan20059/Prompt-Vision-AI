import type {
  AnalysisGranularity,
  AnalysisStageId,
  ApiHealthStatus,
  ComparisonMetrics,
  PromptAnalysisResult,
  PromptLayers,
  SpatialColorMap,
  StructuredVisualSpec,
  TargetModel,
  VisualDiffReport,
} from '../types/promptvision';

import type { QuotaAvailabilityStatus } from '../types/promptvision';

export interface ConnectionTestResult {
  success: boolean;
  connected: boolean;
  visionConnected?: boolean;
  visionModel?: string;
  imageGenerationAvailable?: boolean;
  imageModel?: string;
  imageModelSupported?: boolean;
  quotaStatus?: QuotaAvailabilityStatus;
  statusMessage?: string;
  model?: string;
  latencyMs?: number;
  error?: { code?: string; message?: string; retryable?: boolean };
}

export interface AnalyzeResponsePayload {
  result: PromptAnalysisResult;
  timings?: {
    geminiMs: number;
    totalMs: number;
  };
}

export class ApiClientError extends Error {
  code?: string;
  retryable?: boolean;

  constructor(message: string, code?: string, retryable?: boolean) {
    super(message);
    this.name = 'ApiClientError';
    this.code = code;
    this.retryable = retryable;
  }
}

const clientAnalysisCache = new Map<string, AnalyzeResponsePayload>();

async function parseJsonResponse<T>(response: Response): Promise<T> {
  const contentType = response.headers.get('content-type') || '';
  if (!contentType.includes('application/json')) {
    const responseText = await response.text();
    const isHtml = /^\s*<!doctype|^\s*<html/i.test(responseText);
    console.error('[PromptVision API] Unexpected non-JSON response:', {
      url: response.url,
      status: response.status,
      contentType,
      preview: responseText.slice(0, 200),
    });
    throw new ApiClientError(
      isHtml
        ? `Server returned an HTML error page (HTTP ${response.status}) instead of JSON.`
        : `Invalid API response (HTTP ${response.status}). Expected JSON.`
    );
  }
  return (await response.json()) as T;
}

export async function fetchApiHealth(params?: {
  visionModel?: string;
  imageModel?: string;
}): Promise<ApiHealthStatus> {
  const qs = new URLSearchParams();
  if (params?.visionModel) qs.set('visionModel', params.visionModel);
  if (params?.imageModel) qs.set('imageModel', params.imageModel);
  const query = qs.toString();
  const response = await fetch(`/api/health${query ? `?${query}` : ''}`);
  if (!response.ok) {
    throw new ApiClientError(`Health check failed (HTTP ${response.status}).`);
  }
  return parseJsonResponse<ApiHealthStatus>(response);
}

export async function testGeminiConnection(params?: {
  visionModel?: string;
  imageModel?: string;
  probeImageModel?: boolean;
}): Promise<ConnectionTestResult> {
  const response = await fetch('/api/test-connection', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params ?? {}),
  });
  return parseJsonResponse<ConnectionTestResult>(response);
}

export async function analyzeImageRequest(
  payload: {
    imageBase64: string;
    mimeType: string;
    targetModel: TargetModel;
    granularity: AnalysisGranularity;
    focusNotes: string;
    aspectRatio: string;
    reconstructionMode: 'reference' | 'precision';
    visionModel?: string;
    imageWidth?: number;
    imageHeight?: number;
    imageHash?: string;
    spatialColorMap?: SpatialColorMap;
    forceRefresh?: boolean;
  },
  signal?: AbortSignal,
  onStageChange?: (stage: AnalysisStageId) => void
): Promise<AnalyzeResponsePayload> {
  const cacheKey = payload.imageHash
    ? `${payload.imageHash}:${payload.visionModel || 'default'}:${payload.targetModel}:${payload.granularity}:${payload.reconstructionMode}:${payload.focusNotes}`
    : '';

  if (!payload.forceRefresh && cacheKey && clientAnalysisCache.has(cacheKey)) {
    const hit = clientAnalysisCache.get(cacheKey)!;
    onStageChange?.('specification');
    return {
      result: { ...hit.result, cached: true },
      timings: { geminiMs: 0, totalMs: 0 },
    };
  }

  const timeoutController = new AbortController();
  const timeoutId = setTimeout(() => timeoutController.abort(), 95_000);

  const onExternalAbort = () => timeoutController.abort();
  if (signal) {
    if (signal.aborted) {
      clearTimeout(timeoutId);
      throw new DOMException('Analysis cancelled.', 'AbortError');
    }
    signal.addEventListener('abort', onExternalAbort, { once: true });
  }

  try {
    const response = await fetch('/api/analyze-stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: timeoutController.signal,
    });

    const contentType = response.headers.get('content-type') || '';

    if (contentType.includes('application/json')) {
      const data = await parseJsonResponse<{
        success: boolean;
        timings?: { geminiMs: number; totalMs: number };
        data?: PromptAnalysisResult;
        error?: { code?: string; message?: string; retryable?: boolean };
      }>(response);

      if (!response.ok || !data.success || !data.data) {
        throw new ApiClientError(
          data.error?.message || `Analysis failed with status ${response.status}.`,
          data.error?.code,
          data.error?.retryable
        );
      }

      const out = { result: data.data, timings: data.timings };
      if (cacheKey) clientAnalysisCache.set(cacheKey, out);
      return out;
    }

    if (!contentType.includes('application/x-ndjson') || !response.body) {
      const preview = await response.text();
      const isHtml = /^\s*<!doctype|^\s*<html/i.test(preview);
      throw new Error(
        isHtml
          ? `Server returned an HTML error page (HTTP ${response.status}).`
          : `Unexpected response format (${contentType || 'unknown'}, HTTP ${response.status}).`
      );
    }

    if (!response.ok) {
      throw new Error(`Analysis request failed with status ${response.status}.`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let finalPayload: AnalyzeResponsePayload | null = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let newlineIdx = buffer.indexOf('\n');
      while (newlineIdx !== -1) {
        const line = buffer.slice(0, newlineIdx).trim();
        buffer = buffer.slice(newlineIdx + 1);
        if (line) {
          const evt = JSON.parse(line) as {
            type: 'stage' | 'complete' | 'error';
            stage?: AnalysisStageId;
            timings?: { geminiMs: number; totalMs: number };
            data?: PromptAnalysisResult;
            error?: { code?: string; message?: string; retryable?: boolean };
          };
          if (evt.type === 'stage' && evt.stage && onStageChange) {
            onStageChange(evt.stage);
          } else if (evt.type === 'error') {
            throw new ApiClientError(
              evt.error?.message || 'Image analysis failed.',
              evt.error?.code,
              evt.error?.retryable
            );
          } else if (evt.type === 'complete' && evt.data) {
            finalPayload = {
              result: evt.data,
              timings: evt.timings,
            };
          }
        }
        newlineIdx = buffer.indexOf('\n');
      }
    }

    if (!finalPayload) {
      throw new Error('Analysis stream ended before returning a complete result.');
    }

    if (cacheKey) clientAnalysisCache.set(cacheKey, finalPayload);
    return finalPayload;
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      if (signal?.aborted) {
        throw new Error('Analysis cancelled by user.');
      }
      throw new Error('Request timed out waiting for server response.');
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
    signal?.removeEventListener('abort', onExternalAbort);
  }
}

export async function reformatPromptRequest(payload: {
  layers: PromptLayers;
  structuredSpec?: StructuredVisualSpec;
  currentPrompt: string;
  targetModel: TargetModel;
  aspectRatio: string;
  reconstructionMode?: 'reference' | 'precision';
}): Promise<{ masterPrompt: string; negativePrompt: string; targetModel: TargetModel }> {
  const response = await fetch('/api/reformat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });

  const data = await parseJsonResponse<{
    success: boolean;
    data?: { masterPrompt: string; negativePrompt: string; targetModel: TargetModel };
    error?: { message?: string };
  }>(response);

  if (!response.ok || !data.success || !data.data) {
    throw new Error(data.error?.message || 'Could not adapt prompt to target model.');
  }

  return data.data;
}

export interface ReconstructResponsePayload {
  imageDataUrl: string;
  mimeType: string;
  model: string;
  referenceImageVerified: boolean;
  referenceBytes: number;
  referenceDimensions: string;
  aspectRatioUsed: string;
  outputDimensions?: string;
  sameDimensionsAsOriginal?: boolean;
  referenceCropsCount?: number;
  maskUsed?: boolean;
  conditioningSummary?: string;
}

export async function reconstructReferenceImageRequest(payload: {
  imageBase64: string;
  mimeType: string;
  prompt: string;
  aspectRatio: string;
  originalWidth: number;
  originalHeight: number;
  imageModel?: string;
  referenceStrength: number;
  transformationStrength: number;
  currentReconstructedBase64?: string;
  currentReconstructedMimeType?: string;
  maskBase64?: string;
  referenceCrops?: Array<{
    label: string;
    category: string;
    base64: string;
    mimeType: string;
    bounds: { x: number; y: number; width: number; height: number };
  }>;
  targetImageSize?: '1K' | '2K' | '4K';
}): Promise<ReconstructResponsePayload> {
  if (!payload.imageBase64 || !payload.imageBase64.trim()) {
    throw new Error('Reference image missing. Original image data was not attached to the request.');
  }
  if (!payload.prompt || !payload.prompt.trim()) {
    throw new Error('Reconstruction prompt is empty. Analyze the image or write a prompt first.');
  }
  if (!payload.originalWidth || payload.originalWidth <= 0 || !payload.originalHeight || payload.originalHeight <= 0) {
    throw new Error('Reference image dimensions are invalid (> 0 required).');
  }

  const timeoutController = new AbortController();
  const timeoutId = setTimeout(() => timeoutController.abort(), 95_000);

  try {
    const response = await fetch('/api/reconstruct', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: timeoutController.signal,
    });

    const data = await parseJsonResponse<{
      success: boolean;
      data?: ReconstructResponsePayload;
      error?: { code?: string; message?: string; retryable?: boolean };
    }>(response);

    if (!response.ok || !data.success || !data.data) {
      throw new ApiClientError(
        data.error?.message || 'Image-generation API error during reference reconstruction.',
        data.error?.code,
        data.error?.retryable
      );
    }

    if (!data.data.imageDataUrl || !data.data.referenceImageVerified) {
      throw new ApiClientError('Server did not return a verified generated image.');
    }

    return data.data;
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error('Generation timeout: server image generation took longer than 95 seconds.');
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
  }
}

export async function verifyVisualDiffRequest(payload: {
  originalBase64: string;
  originalMimeType: string;
  generatedBase64: string;
  generatedMimeType: string;
  extractedText?: string[];
  structuredSpec?: StructuredVisualSpec;
  comparisonMetrics?: ComparisonMetrics | null;
}): Promise<VisualDiffReport> {
  const response = await fetch('/api/verify-diff', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });

  const data = await parseJsonResponse<{
    success: boolean;
    data?: VisualDiffReport;
    error?: { message?: string };
  }>(response);

  if (!response.ok || !data.success || !data.data) {
    throw new Error(data.error?.message || 'Visual verification analysis failed.');
  }

  return data.data;
}
