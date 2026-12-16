import type { LoadedImageAsset, PromptAnalysisResult, SampleShowcaseItem } from '../types/promptvision';
import { extractSpatialColorMapFromImage } from './pixelVision';
import { createZipBlob } from './zipBuilder';

export const MAX_UPLOAD_BYTES = 20 * 1024 * 1024; // 20 MB
const MAX_DIMENSION_PX = 1600;
const PREVIEW_MAX_PX = 720;
export const SUPPORTED_IMAGE_MIME_TYPES = ['image/png', 'image/jpeg', 'image/webp'] as const;

export function normalizeImageMimeType(rawMime?: string | null): string {
  const lowered = (rawMime || '').trim().toLowerCase();
  if (lowered === 'image/jpg') return 'image/jpeg';
  return lowered;
}

export function isSupportedImageMimeType(mime?: string | null): boolean {
  const normalized = normalizeImageMimeType(mime);
  return (SUPPORTED_IMAGE_MIME_TYPES as readonly string[]).includes(normalized);
}

export const SHOWCASE_SAMPLES: SampleShowcaseItem[] = [
  {
    id: 'pavilion',
    title: 'Lakeside Travertine Pavilion',
    category: 'Architecture · Dusk',
    imageUrl: '/src/assets/images/sample_architecture_pavilion_1797071691770.jpg',
    aspectRatio: '4:3',
    recommendedModel: 'Flux.1 Pro',
    summary: 'Cantilevered concrete, warm interior tungsten glow, mirror-calm alpine reflection.',
  },
  {
    id: 'botanical',
    title: 'Amber Resin & Silver Fern',
    category: 'Macro Studio · Natural',
    imageUrl: '/src/assets/images/sample_botanical_macro_1797071691563.jpg',
    aspectRatio: '4:3',
    recommendedModel: 'Midjourney v6.1',
    summary: 'Translucent fossil amber, dark cleaved slate, precision rim lighting and micro-texture.',
  },
  {
    id: 'ceramic',
    title: 'Indigo Stoneware Vessel',
    category: 'Editorial Still Life',
    imageUrl: '/src/assets/images/sample_ceramic_vessel_1797071691763.jpg',
    aspectRatio: '4:3',
    recommendedModel: 'DALL-E 3',
    summary: 'Matte mineral stoneware on raw basalt plinth with diffused north-window softness.',
  },
  {
    id: 'observatory',
    title: 'Volcanic Ridge Observatory',
    category: 'Landscape · Blue Hour',
    imageUrl: '/src/assets/images/sample_alpine_observatory_1797071693231.jpg',
    aspectRatio: '16:9',
    recommendedModel: 'Stable Diffusion XL',
    summary: 'Brushed titanium dome above low inversion clouds with subtle interior slit illumination.',
  },
];

function computeAspectRatioLabel(width: number, height: number): string {
  const ratio = width / height;
  const known: Array<[string, number]> = [
    ['1:1', 1],
    ['4:3', 4 / 3],
    ['3:4', 3 / 4],
    ['4:5', 4 / 5],
    ['5:4', 5 / 4],
    ['3:2', 3 / 2],
    ['2:3', 2 / 3],
    ['16:9', 16 / 9],
    ['9:16', 9 / 16],
    ['21:9', 21 / 9],
  ];
  let best = '4:3';
  let bestDiff = Infinity;
  for (const [label, val] of known) {
    const diff = Math.abs(ratio - val);
    if (diff < bestDiff) {
      bestDiff = diff;
      best = label;
    }
  }
  return best;
}

async function computeSha256Hex(blob: Blob): Promise<string> {
  try {
    if (typeof crypto !== 'undefined' && crypto.subtle) {
      const buf = await blob.arrayBuffer();
      const digest = await crypto.subtle.digest('SHA-256', buf);
      return Array.from(new Uint8Array(digest))
        .map((b) => b.toString(16).padStart(2, '0'))
        .join('');
    }
  } catch {
    // Fallback below if subtle crypto unavailable
  }
  return `len_${blob.size}_${Date.now()}`;
}

function readBlobAsDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error('Could not read original image file bytes.'));
    reader.readAsDataURL(blob);
  });
}

function loadHtmlImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Could not decode image file.'));
    img.src = src;
  });
}

function renderCanvasDataUrl(
  img: HTMLImageElement,
  targetWidth: number,
  targetHeight: number,
  mimeType: string,
  quality: number
): string {
  const canvas = document.createElement('canvas');
  canvas.width = targetWidth;
  canvas.height = targetHeight;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Canvas 2D context is unavailable.');
  }
  ctx.drawImage(img, 0, 0, targetWidth, targetHeight);
  return canvas.toDataURL(mimeType, quality);
}

function supportsWebpEncoding(): boolean {
  try {
    const canvas = document.createElement('canvas');
    return canvas.toDataURL('image/webp').startsWith('data:image/webp');
  } catch {
    return false;
  }
}

export async function processImageBlob(
  blob: Blob,
  fileName: string,
  autoResizeUploads: boolean
): Promise<LoadedImageAsset> {
  if (!blob || blob.size === 0) {
    throw new Error('Reference image file is empty or unreadable.');
  }
  if (blob.size > MAX_UPLOAD_BYTES) {
    throw new Error('Image exceeds the 20 MB maximum payload limit.');
  }

  const normalizedOriginalMime = normalizeImageMimeType(blob.type);
  if (normalizedOriginalMime && !isSupportedImageMimeType(normalizedOriginalMime)) {
    throw new Error(
      `Unsupported image format "${blob.type}". Please upload a PNG, JPG/JPEG, or WebP image.`
    );
  }

  const [originalDataUrl, imageHash] = await Promise.all([
    readBlobAsDataUrl(blob),
    computeSha256Hex(blob),
  ]);
  const dataUrlHeaderMime = originalDataUrl.match(/^data:([^;]+);base64,/i)?.[1];
  const originalMimeType = normalizeImageMimeType(
    normalizedOriginalMime || dataUrlHeaderMime || 'image/png'
  );
  if (!isSupportedImageMimeType(originalMimeType)) {
    throw new Error(
      `Unsupported image format "${originalMimeType}". Please upload a PNG, JPG/JPEG, or WebP image.`
    );
  }
  const originalSizeBytes = blob.size;

  const objectUrl = URL.createObjectURL(blob);
  try {
    const img = await loadHtmlImage(objectUrl);
    const originalWidth = img.naturalWidth;
    const originalHeight = img.naturalHeight;

    if (!originalWidth || !originalHeight || originalWidth <= 0 || originalHeight <= 0) {
      throw new Error('Image dimensions could not be verified (width or height is 0).');
    }

    let targetWidth = originalWidth;
    let targetHeight = originalHeight;
    let wasResized = false;

    if (autoResizeUploads && Math.max(originalWidth, originalHeight) > MAX_DIMENSION_PX) {
      const scale = MAX_DIMENSION_PX / Math.max(originalWidth, originalHeight);
      targetWidth = Math.round(originalWidth * scale);
      targetHeight = Math.round(originalHeight * scale);
      wasResized = true;
    }

    const preferWebp =
      (originalMimeType === 'image/png' || originalMimeType === 'image/webp') &&
      supportsWebpEncoding();
    const targetMime = preferWebp ? 'image/webp' : 'image/jpeg';
    const dataUrl = renderCanvasDataUrl(img, targetWidth, targetHeight, targetMime, 0.92);

    const previewScale = Math.min(1, PREVIEW_MAX_PX / Math.max(originalWidth, originalHeight));
    const previewW = Math.max(1, Math.round(originalWidth * previewScale));
    const previewH = Math.max(1, Math.round(originalHeight * previewScale));
    const previewDataUrl = renderCanvasDataUrl(img, previewW, previewH, 'image/jpeg', 0.85);

    const commaIndex = dataUrl.indexOf(',');
    const base64 = commaIndex >= 0 ? dataUrl.slice(commaIndex + 1) : dataUrl;
    const sizeBytes = Math.ceil((base64.length * 3) / 4);

    if (sizeBytes > MAX_UPLOAD_BYTES) {
      throw new Error('Processed image exceeds 20 MB limit. Please try a smaller image.');
    }

    const spatialColorMap = extractSpatialColorMapFromImage(img);

    return {
      fileName,
      mimeType: targetMime,
      base64,
      dataUrl,
      originalBlob: blob,
      originalDataUrl,
      originalMimeType,
      originalSizeBytes,
      previewDataUrl,
      imageHash,
      spatialColorMap,
      width: targetWidth,
      height: targetHeight,
      originalWidth,
      originalHeight,
      wasResized,
      sizeBytes,
      aspectRatio: computeAspectRatioLabel(originalWidth, originalHeight),
    };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

export function base64ToUint8Array(base64: string): Uint8Array {
  const clean = base64.replace(/^data:[^;]+;base64,/i, '').replace(/\s+/g, '');
  const binary = atob(clean);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

export function getExtensionFromMime(mimeType: string, fallbackFileName?: string): string {
  const normalized = normalizeImageMimeType(mimeType);
  if (normalized === 'image/png') return 'png';
  if (normalized === 'image/jpeg') return 'jpg';
  if (normalized === 'image/webp') return 'webp';
  const extMatch = fallbackFileName?.match(/\.([a-z0-9]+)$/i)?.[1];
  return extMatch ? extMatch.toLowerCase() : 'png';
}

export function getUntouchedOriginalBlob(asset: LoadedImageAsset): Blob {
  if (asset.originalBlob && asset.originalBlob.size > 0) {
    return asset.originalBlob;
  }
  const orig = extractOriginalImagePayload(asset);
  const bytes = base64ToUint8Array(orig.base64);
  return new Blob([bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer], {
    type: orig.mimeType,
  });
}

export function downloadOriginalReferenceAsset(asset: LoadedImageAsset): void {
  const blob = getUntouchedOriginalBlob(asset);
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  const ext = getExtensionFromMime(asset.originalMimeType, asset.fileName);
  const baseName = (asset.fileName || 'reference-image').replace(/\.[^.]+$/, '');
  link.download = asset.fileName || `${baseName}.${ext}`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function downloadPromptReferencePackageZip(params: {
  asset: LoadedImageAsset;
  prompt: string;
  negativePrompt?: string;
  analysisResult?: PromptAnalysisResult | null;
  targetModel?: string;
}): Promise<string> {
  const { asset, prompt, negativePrompt, analysisResult, targetModel } = params;
  const origBlob = getUntouchedOriginalBlob(asset);
  const origBytes = new Uint8Array(await origBlob.arrayBuffer());
  const ext = getExtensionFromMime(asset.originalMimeType, asset.fileName);
  const safeBase =
    (asset.fileName || 'reference-image')
      .replace(/\.[^.]+$/, '')
      .replace(/[^a-zA-Z0-9._-]+/g, '_') || 'reference';

  const originalEntryName = `original-reference.${ext}`;
  const instructionsText = [
    'PROMPTVISION AI — REFERENCE IMAGE & RECONSTRUCTION PACKAGE',
    '==========================================================',
    '',
    'IMPORTANT NOTE:',
    'Copying text to your clipboard CANNOT automatically attach binary image files into ChatGPT, Gemini, or external image generators.',
    'Use this package so your target AI receives BOTH the untouched original reference image AND the reconstruction prompt.',
    '',
    'STEP-BY-STEP WORKFLOW (ChatGPT / Gemini / Flux / Midjourney):',
    `STEP 1: Locate the untouched image file "${originalEntryName}" inside this ZIP archive (${asset.originalWidth} x ${asset.originalHeight} px, ${asset.aspectRatio}, ${asset.originalMimeType}).`,
    'STEP 2: Open "reconstruction-prompt.txt" and copy the entire prompt.',
    `STEP 3: Open your target AI platform (${targetModel || analysisResult?.targetModel || 'ChatGPT / Gemini / External Generator'}).`,
    `STEP 4: Click the upload/attach button (+) in the composer and upload "${originalEntryName}".`,
    'STEP 5: Paste the copied reconstruction prompt into the same message.',
    'STEP 6: Submit the request to generate a reference-conditioned reconstruction.',
    '',
    'PLATFORM TIPS:',
    '- ChatGPT Image Generation: Attach the original PNG/JPG first, then paste the prompt verbatim.',
    '- Google Gemini: Upload the original image with the prompt and specify "Use the attached reference image as the primary visual source."',
    '- Flux / Midjourney: Use the uploaded original as image prompt / img2img reference (--iw / reference strength high) alongside the prompt.',
  ].join('\n');

  const promptFileText = [
    prompt.trim(),
    negativePrompt?.trim() ? `\n\nNEGATIVE CONSTRAINTS:\n${negativePrompt.trim()}` : '',
  ].join('');

  const metadataJson = JSON.stringify(
    {
      packageCreatedAt: new Date().toISOString(),
      sourceImage: {
        fileName: asset.fileName,
        bundledImageFile: originalEntryName,
        mimeType: asset.originalMimeType,
        width: asset.originalWidth,
        height: asset.originalHeight,
        aspectRatio: asset.aspectRatio,
        originalSizeBytes: asset.originalSizeBytes,
        sha256: asset.imageHash || null,
        pixelIdenticalUntouched: true,
      },
      targetModel: targetModel || analysisResult?.targetModel || 'General AI Image Generators',
      reconstructionMode: analysisResult?.reconstructionMode || 'reference',
      orientationReport: analysisResult?.structuredSpec?.orientationReport || null,
      extractedText: analysisResult?.extractedText || [],
      colorPalette: analysisResult?.structuredSpec?.colorPalette || [],
      uncertainties: analysisResult?.structuredSpec?.uncertainties || [],
    },
    null,
    2
  );

  const zipBlob = createZipBlob([
    { name: originalEntryName, data: origBytes },
    { name: 'reconstruction-prompt.txt', data: promptFileText },
    { name: 'README-REFERENCE-INSTRUCTIONS.txt', data: instructionsText },
    { name: 'reference-metadata.json', data: metadataJson },
  ]);

  const zipFileName = `${safeBase}-promptvision-package.zip`;
  const url = URL.createObjectURL(zipBlob);
  const link = document.createElement('a');
  link.href = url;
  link.download = zipFileName;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  return zipFileName;
}

export function extractOriginalImagePayload(asset: LoadedImageAsset | null): {
  base64: string;
  mimeType: string;
  dataUrl: string;
  width: number;
  height: number;
  aspectRatio: string;
  sizeBytes: number;
} {
  if (!asset) {
    throw new Error('Reference image missing. Upload or load a reference image before generating.');
  }

  const rawDataUrl = (asset.originalDataUrl || '').trim();
  if (!rawDataUrl) {
    throw new Error('Original reference image data is missing. Please re-upload the image.');
  }

  const match = rawDataUrl.match(/^data:([^;]+);base64,(.+)$/i);
  if (!match) {
    throw new Error('Original reference image is corrupted or not base64-encoded.');
  }

  const detectedMime = normalizeImageMimeType(match[1] || asset.originalMimeType);
  if (!isSupportedImageMimeType(detectedMime)) {
    throw new Error(
      `Unsupported reference image format "${detectedMime}". Supported formats: PNG, JPEG, WebP.`
    );
  }

  const base64 = match[2].replace(/\s+/g, '');
  if (!base64 || base64.length < 32) {
    throw new Error('Original reference image payload is empty or truncated.');
  }

  if (!asset.originalWidth || asset.originalWidth <= 0 || !asset.originalHeight || asset.originalHeight <= 0) {
    throw new Error('Reference image dimensions are invalid (width and height must be > 0).');
  }

  const sizeBytes = Math.ceil((base64.length * 3) / 4);
  if (sizeBytes > MAX_UPLOAD_BYTES) {
    throw new Error('Original reference image exceeds the 20 MB server limit.');
  }

  return {
    base64,
    mimeType: detectedMime,
    dataUrl: rawDataUrl,
    width: asset.originalWidth,
    height: asset.originalHeight,
    aspectRatio: asset.aspectRatio || computeAspectRatioLabel(asset.originalWidth, asset.originalHeight),
    sizeBytes,
  };
}

export async function copyImageDataUrlAsPng(dataUrl: string): Promise<void> {
  if (typeof navigator === 'undefined' || !navigator.clipboard || typeof ClipboardItem === 'undefined') {
    throw new Error('Clipboard image copy is not supported in this browser. Use Download Original instead.');
  }
  const img = await loadHtmlImage(dataUrl);
  const canvas = document.createElement('canvas');
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Canvas 2D context is unavailable.');
  }
  ctx.drawImage(img, 0, 0);
  const pngBlob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error('Could not encode PNG image for clipboard.'));
    }, 'image/png');
  });
  await navigator.clipboard.write([new ClipboardItem({ 'image/png': pngBlob })]);
}

export async function encodeImageDataUrlForApi(
  dataUrl: string,
  maxDim = 1280
): Promise<{ base64: string; mimeType: string }> {
  const img = await loadHtmlImage(dataUrl);
  const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
  const w = Math.max(1, Math.round(img.naturalWidth * scale));
  const h = Math.max(1, Math.round(img.naturalHeight * scale));
  const mime = supportsWebpEncoding() ? 'image/webp' : 'image/jpeg';
  const encoded = renderCanvasDataUrl(img, w, h, mime, 0.88);
  const commaIdx = encoded.indexOf(',');
  return {
    base64: commaIdx >= 0 ? encoded.slice(commaIdx + 1) : encoded,
    mimeType: mime,
  };
}

export async function loadSampleImageAsset(
  sample: SampleShowcaseItem,
  autoResizeUploads: boolean
): Promise<LoadedImageAsset> {
  const response = await fetch(sample.imageUrl);
  if (!response.ok) {
    throw new Error(`Unable to load sample image (${response.status}).`);
  }
  const blob = await response.blob();
  const ext = blob.type === 'image/png' ? 'png' : blob.type === 'image/webp' ? 'webp' : 'jpg';
  return processImageBlob(blob, `${sample.id}.${ext}`, autoResizeUploads);
}
