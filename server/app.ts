import { createHash } from 'crypto';
import dns from 'dns';
import express from 'express';
import type { Request, Response, NextFunction } from 'express';
import { URL as NodeURL } from 'url';
import { promisify } from 'util';
import { GoogleGenAI, ThinkingLevel } from '@google/genai';
import {
  CharacterIdentitySchema,
  hexToHsvString,
  hexToRgbString,
  LogicalRegionSchema,
  OrientationLockSchema,
  RawAnalysisResponseSchema,
  stripRedundantIntroFromPrompt,
  StructuredObjectSchema,
  TextElementSchema,
} from '../src/lib/specSchema.js';

const dnsLookupAsync = promisify(dns.lookup);

const BUILTIN_DEFAULT_VISION_MODEL = 'gemini-3.5-flash-lite';
const BUILTIN_VISION_FALLBACKS = [
  'gemini-3.5-flash-lite',
  'gemini-3.8-flash',
  'gemini-4-hydrogen',
] as const;

const MAX_PAYLOAD_BYTES = 20 * 1024 * 1024;
const REQUEST_TIMEOUT_MS = process.env.VERCEL ? 50_000 : 90_000;
const HEALTH_CACHE_TTL_MS = 60_000;
const CACHE_TTL_MS = 30 * 60 * 1000;
const MAX_CACHE_ENTRIES = 50;

const NON_VISION_MODEL_PATTERN =
  /(?:embedding|imagen|veo|-tts\b|tts-|speech|audio-only|aqa\b|bison|gecko)/i;

export function getConfiguredServerVisionModel(): string {
  return (
    process.env.GEMINI_MODEL?.trim() ||
    process.env.GEMINI_VISION_MODEL?.trim() ||
    ''
  );
}

export function getConfiguredServerImageModel(): string {
  return process.env.GEMINI_IMAGE_MODEL?.trim() || '';
}

export function isVisionCapableModelName(modelId: string): boolean {
  const clean = modelId.trim();
  if (!clean || clean === 'none' || clean === 'auto') return false;
  if (NON_VISION_MODEL_PATTERN.test(clean)) return false;
  return true;
}

export function resolveActiveVisionModel(requestedModel?: unknown): {
  model: string;
  explicitlyConfigured: boolean;
} {
  const requested = typeof requestedModel === 'string' ? requestedModel.trim() : '';
  if (requested && requested !== 'auto') {
    return { model: requested, explicitlyConfigured: true };
  }
  const serverEnvModel = getConfiguredServerVisionModel();
  if (serverEnvModel) {
    return { model: serverEnvModel, explicitlyConfigured: true };
  }
  return { model: BUILTIN_DEFAULT_VISION_MODEL, explicitlyConfigured: false };
}

interface ServerImageModelCapability {
  id: string;
  supportsImageGeneration: boolean;
  supportsImageToImage: boolean;
  supportsMaskEditing: boolean;
  requiresPaidKey: boolean;
}

const IMAGE_MODEL_CAPABILITIES: Record<string, ServerImageModelCapability> = {
  'gemini-nano-banana-2.1': {
    id: 'gemini-nano-banana-2.1',
    supportsImageGeneration: true,
    supportsImageToImage: true,
    supportsMaskEditing: true,
    requiresPaidKey: true,
  },
  'gemini-3.1-flash-lite-image': {
    id: 'gemini-3.1-flash-lite-image',
    supportsImageGeneration: true,
    supportsImageToImage: true,
    supportsMaskEditing: true,
    requiresPaidKey: true,
  },
  'gemini-nano-banana-3': {
    id: 'gemini-nano-banana-3',
    supportsImageGeneration: true,
    supportsImageToImage: true,
    supportsMaskEditing: true,
    requiresPaidKey: true,
  },
  'gemini-3-pro-image': {
    id: 'gemini-3-pro-image',
    supportsImageGeneration: true,
    supportsImageToImage: true,
    supportsMaskEditing: true,
    requiresPaidKey: true,
  },
  'gemini-3.5-flash-lite': {
    id: 'gemini-3.5-flash-lite',
    supportsImageGeneration: false,
    supportsImageToImage: false,
    supportsMaskEditing: false,
    requiresPaidKey: false,
  },
  'gemini-3.8-flash': {
    id: 'gemini-3.8-flash',
    supportsImageGeneration: false,
    supportsImageToImage: false,
    supportsMaskEditing: false,
    requiresPaidKey: false,
  },
  'gemini-4-hydrogen': {
    id: 'gemini-4-hydrogen',
    supportsImageGeneration: false,
    supportsImageToImage: false,
    supportsMaskEditing: false,
    requiresPaidKey: false,
  },
  none: {
    id: 'none',
    supportsImageGeneration: false,
    supportsImageToImage: false,
    supportsMaskEditing: false,
    requiresPaidKey: false,
  },
};

function getServerImageModelCapability(modelId?: string | null): ServerImageModelCapability {
  const clean = (modelId || '').trim() || 'none';
  if (IMAGE_MODEL_CAPABILITIES[clean]) {
    return IMAGE_MODEL_CAPABILITIES[clean];
  }
  const looksLikeImageModel = /(?:image|nano-banana|imagen)/i.test(clean);
  return {
    id: clean,
    supportsImageGeneration: looksLikeImageModel,
    supportsImageToImage: looksLikeImageModel,
    supportsMaskEditing: looksLikeImageModel,
    requiresPaidKey: true,
  };
}

type ServerQuotaStatus =
  | 'available'
  | 'exhausted'
  | 'billing_required'
  | 'invalid_key'
  | 'unsupported_model'
  | 'unconfigured'
  | 'unknown';

interface HealthCheckCacheEntry {
  checkedAt: number;
  apiKeyHash: string;
  visionConnected: boolean;
  visionError: string | null;
  errorCode?: string;
}

const visionHealthCache = new Map<string, HealthCheckCacheEntry>();

const runtimeStatusState: {
  imageQuotaStatus: ServerQuotaStatus;
  imageStatusReason: string | null;
  lastCheckedAt: number;
} = {
  imageQuotaStatus: 'unknown',
  imageStatusReason: null,
  lastCheckedAt: 0,
};

const REFERENCE_LOCK_DIRECTIVE =
  'Reconstruct the supplied reference image as faithfully as possible. Treat the reference as a fixed visual blueprint, not as creative inspiration. Preserve the original composition, object positions, relative scale, typography, colors, spacing, lighting, background, and visual hierarchy.';

const FILLER_REGEX =
  /\b(masterpiece|world-class|stunning|ultra-amazing|breathtaking|jaw-dropping|hyper-amazing|award-winning)\b,?\s*/gi;

interface CachedAnalysisEntry {
  createdAt: number;
  data: ReturnType<typeof normalizeValidatedPayload>;
}

const analysisCache = new Map<string, CachedAnalysisEntry>();
const inFlightAnalyses = new Map<string, Promise<ReturnType<typeof normalizeValidatedPayload>>>();
const inFlightReconstructs = new Map<
  string,
  Promise<{
    imageDataUrl: string;
    mimeType: string;
    model: string;
    referenceImageVerified: boolean;
    referenceBytes: number;
    referenceDimensions: string;
    aspectRatioUsed: string;
    referenceCropsCount: number;
    maskUsed: boolean;
    conditioningSummary: string;
  }>
>();

function getCachedAnalysis(cacheKey: string) {
  const entry = analysisCache.get(cacheKey);
  if (!entry) return null;
  if (Date.now() - entry.createdAt > CACHE_TTL_MS) {
    analysisCache.delete(cacheKey);
    return null;
  }
  return entry.data;
}

function setCachedAnalysis(cacheKey: string, data: ReturnType<typeof normalizeValidatedPayload>) {
  if (analysisCache.size >= MAX_CACHE_ENTRIES) {
    const oldestKey = analysisCache.keys().next().value;
    if (oldestKey) analysisCache.delete(oldestKey);
  }
  analysisCache.set(cacheKey, { createdAt: Date.now(), data });
}

function getApiKey(): string {
  return process.env.GEMINI_API_KEY?.trim() || '';
}

function createAiClient() {
  const apiKey = getApiKey();
  if (!apiKey) {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'promptvision-ai',
      },
    },
  });
}

function createImageBetaClient() {
  const apiKey = getApiKey();
  if (!apiKey) {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    apiVersion: 'v1beta',
    httpOptions: {
      timeout: process.env.VERCEL ? 55_000 : 300_000,
      headers: {
        'User-Agent': 'promptvision-ai',
      },
    },
  });
}

function getTargetModelInstructions(
  targetModel: string,
  aspectRatio?: string,
  reconstructionMode: 'reference' | 'precision' = 'reference'
): string {
  const arHint = aspectRatio ? `Source aspect ratio is ${aspectRatio}.` : '';
  const modeHint =
    reconstructionMode === 'precision'
      ? 'Generate a non-repetitive, high-precision masterPrompt starting directly with "1. DIMENSIONS & ASPECT RATIO:" (no introductory paragraph or preamble) across: 1) Dimensions & aspect ratio, 2) Composition & Orientation Lock, 3) 0-100% object coordinates, 4) Verbatim quoted OCR text, 5) Typography specs, 6) HEX color palette, 7) Subject orientation, pose & identity lock, 8) UI component coordinates, 9) Lighting/shadows, 10) Background/depth, 11) Preservation rules, 12) Negative constraints.'
      : 'Begin masterPrompt directly with "1. DIMENSIONS & ASPECT RATIO:" without any introductory paragraph, preamble, or "Reconstruct the supplied reference image..." sentence. Organize concisely across: 1) Dimensions & aspect ratio, 2) Composition & Orientation Lock, 3) 0-100% object coordinates, 4) Verbatim quoted OCR text, 5) Typography specs, 6) HEX color palette, 7) Subject orientation, pose & identity lock, 8) UI component coordinates, 9) Lighting/shadows, 10) Background/depth, 11) Preservation rules, 12) Negative constraints.';

  let syntaxHint = '';
  switch (targetModel) {
    case 'Midjourney v6.1':
      syntaxHint = `Format masterPrompt for Midjourney v6.1 preserving exact positions, colors, and quoted verbatim text, ending with --ar ${aspectRatio || '16:9'} --v 6.1 --style raw.`;
      break;
    case 'Flux.1 Pro':
      syntaxHint =
        'Format masterPrompt for Flux.1 Pro using explicit spatial coordinates, HEX color anchors, and exact quoted text without creative alterations.';
      break;
    case 'Stable Diffusion XL':
      syntaxHint =
        'Format masterPrompt for Stable Diffusion XL (SDXL) with position-locked visual clauses paired with strict negativePrompt avoiding layout shifts or altered text.';
      break;
    case 'DALL-E 3':
      syntaxHint =
        'Format masterPrompt for DALL-E 3 / ChatGPT Image Generation with explicit reference-conditioning instructions, exact quadrant coordinates, quoted text, and UI/layout hierarchy.';
      break;
    default:
      syntaxHint =
        'Format masterPrompt for multimodal reference-conditioned image generators, locking composition, object locations, typography, and colors.';
      break;
  }

  return [modeHint, syntaxHint, arHint].filter(Boolean).join(' ');
}

function cleanFiller(text: string): string {
  return text.replace(FILLER_REGEX, '').replace(/\s{2,}/g, ' ').trim();
}

function detectRunawayRepetition(text: string): boolean {
  if (text.length > 75_000) return true;
  if (/(\b[A-Za-z]{4,20}\b(?:\s+\b[A-Za-z]{4,20}\b){2})\s+\1/i.test(text.slice(-1500))) {
    const tail = text.slice(-1200);
    const words = tail.split(/\s+/).filter(Boolean);
    if (words.length > 40) {
      const uniqueRatio = new Set(words.map((w) => w.toLowerCase())).size / words.length;
      if (uniqueRatio < 0.25) return true;
    }
  }
  return false;
}

function escapeUnescapedControlCharsInJsonStrings(input: string): string {
  let out = '';
  let inString = false;
  let escaped = false;
  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    if (escaped) {
      out += ch;
      escaped = false;
      continue;
    }
    if (ch === '\\' && inString) {
      out += ch;
      escaped = true;
      continue;
    }
    if (ch === '"') {
      inString = !inString;
      out += ch;
      continue;
    }
    if (inString) {
      if (ch === '\n') {
        out += '\\n';
        continue;
      }
      if (ch === '\r') {
        out += '\\r';
        continue;
      }
      if (ch === '\t') {
        out += '\\t';
        continue;
      }
      if (ch.charCodeAt(0) < 0x20) {
        out += ' ';
        continue;
      }
    }
    out += ch;
  }
  return out;
}

function attemptTruncatedJsonClose(input: string): string {
  let inString = false;
  let escaped = false;
  const stack: string[] = [];
  let lastCleanIndex = 0;

  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if (ch === '\\' && inString) {
      escaped = true;
      continue;
    }
    if (ch === '"') {
      inString = !inString;
      if (!inString) lastCleanIndex = i + 1;
      continue;
    }
    if (!inString) {
      if (ch === '{' || ch === '[') {
        stack.push(ch === '{' ? '}' : ']');
        lastCleanIndex = i + 1;
      } else if ((ch === '}' || ch === ']') && stack.length > 0) {
        stack.pop();
        lastCleanIndex = i + 1;
      } else if (ch === ',' || ch === ':') {
        lastCleanIndex = i;
      }
    }
  }

  let repaired = input;
  if (inString) {
    if (escaped) repaired = repaired.slice(0, -1);
    repaired += '"';
  } else {
    repaired = repaired.slice(0, Math.max(lastCleanIndex, repaired.length)).replace(/,\s*$/, '');
  }
  repaired = repaired.replace(/,\s*$/, '');
  while (stack.length > 0) {
    repaired += stack.pop();
  }
  return repaired;
}

function parseJsonSafely(text: string): Record<string, unknown> {
  const trimmed = (text || '').trim();
  if (!trimmed) {
    throw new Error('Model returned an empty response instead of JSON.');
  }
  if (detectRunawayRepetition(trimmed)) {
    throw new Error('Model response entered a repetitive loop and was truncated.');
  }

  const fenceMatch = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = (fenceMatch ? fenceMatch[1] : trimmed)
    .replace(/^```json\s*/i, '')
    .replace(/^```\s*/i, '')
    .replace(/\s*```$/, '')
    .trim();

  const firstBrace = candidate.indexOf('{');
  if (firstBrace === -1) {
    throw new Error('Model returned non-JSON output (missing JSON object).');
  }

  const jsonSlice = candidate.slice(firstBrace);
  const sanitized = escapeUnescapedControlCharsInJsonStrings(jsonSlice);

  try {
    return JSON.parse(sanitized) as Record<string, unknown>;
  } catch {
    const lastBrace = sanitized.lastIndexOf('}');
    if (lastBrace > 0) {
      const bounded = sanitized.slice(0, lastBrace + 1);
      try {
        return JSON.parse(bounded) as Record<string, unknown>;
      } catch {
        // Fall through to truncated closer
      }
    }

    const closed = attemptTruncatedJsonClose(sanitized);
    try {
      return JSON.parse(closed) as Record<string, unknown>;
    } catch (finalErr) {
      const msg = finalErr instanceof Error ? finalErr.message : 'Malformed JSON';
      throw new Error(`Malformed or incomplete JSON from model: ${msg}`);
    }
  }
}

type BoxPosition = { x: number; y: number; width: number; height: number };

function resolveAxisScale(values: number[], dimPx: number, otherAxisMax: number, otherAxisDimPx: number): number {
  const maxVal = Math.max(...values, 0);
  if (maxVal > 0 && maxVal <= 1.05) {
    return 1;
  }
  if (maxVal <= 115) {
    return 100;
  }
  let over105 = 0;
  for (let i = 0; i < values.length; i += 2) {
    if (Math.max(values[i] ?? 0, values[i + 1] ?? 0) > 105) over105++;
  }
  const pairCount = Math.max(1, Math.floor(values.length / 2));
  if (over105 < Math.ceil(pairCount * 0.65)) {
    return 100;
  }
  if (dimPx > 0) {
    if (maxVal <= 1005 && (maxVal > dimPx * 1.05 || (otherAxisDimPx > 0 && otherAxisMax > otherAxisDimPx * 1.05 && otherAxisMax <= 1005))) {
      return 1000;
    }
    if (maxVal <= dimPx * 1.05) {
      return dimPx;
    }
    return Math.max(dimPx, maxVal);
  }
  return maxVal <= 1005 ? 1000 : maxVal;
}

function normalizePositionBatch<T extends { position: BoxPosition }>(
  items: T[],
  imageWidth?: number,
  imageHeight?: number
): T[] {
  if (items.length === 0) return items;

  const xs = items.flatMap((it) => [it.position.x, it.position.width]);
  const ys = items.flatMap((it) => [it.position.y, it.position.height]);
  const maxX = Math.max(...xs, 0);
  const maxY = Math.max(...ys, 0);

  const w = imageWidth && imageWidth > 120 ? imageWidth : 0;
  const h = imageHeight && imageHeight > 120 ? imageHeight : 0;

  const scaleX = resolveAxisScale(xs, w, maxY, h);
  const scaleY = resolveAxisScale(ys, h, maxX, w);

  const clampPct = (v: number) => Math.max(0, Math.min(100, Math.round(v)));
  return items.map((it) => {
    const p = it.position;
    let itemScaleX = scaleX;
    let itemScaleY = scaleY;

    if (scaleX === 100 && Math.max(p.x, p.width) > 115) {
      const m = Math.max(p.x, p.width);
      itemScaleX = w > 0 && m <= w * 1.05 ? w : m <= 1005 ? 1000 : m;
    }
    if (scaleY === 100 && Math.max(p.y, p.height) > 115) {
      const m = Math.max(p.y, p.height);
      itemScaleY = h > 0 && m <= h * 1.05 ? h : m <= 1005 ? 1000 : m;
    }

    return {
      ...it,
      position: {
        x: clampPct((p.x / itemScaleX) * 100),
        y: clampPct((p.y / itemScaleY) * 100),
        width: Math.max(1, clampPct((p.width / itemScaleX) * 100)),
        height: Math.max(1, clampPct((p.height / itemScaleY) * 100)),
      },
    };
  });
}

function build12SectionReconstructionPrompt(input: {
  reconstructionMode: 'reference' | 'precision';
  targetModel: string;
  canvasWidth: number;
  canvasHeight: number;
  aspectRatio: string;
  composition: string;
  background: string;
  subjectAndAction: string;
  lightingAndAtmosphere: string;
  cameraAndOptics: string;
  objects: Array<{
    name?: string;
    objectType?: string;
    description?: string;
    appearance?: string;
    layer?: string;
    rotation?: number;
    confidence?: number;
    position?: BoxPosition;
  }>;
  textElements: Array<{
    content: string;
    fontCategory?: string;
    fontFamily?: string;
    style?: string;
    fontWeight?: string;
    fontSizePct?: number;
    color?: string;
    alignment?: string;
    letterSpacing?: string;
    lineSpacing?: string;
    shadow?: string;
    glow?: string;
    effects?: string;
    position?: BoxPosition;
  }>;
  orientationReport?: ReturnType<typeof OrientationLockSchema.parse>;
  characterIdentities?: Array<ReturnType<typeof CharacterIdentitySchema.parse>>;
  logicalRegions?: Array<ReturnType<typeof LogicalRegionSchema.parse>>;
  colorPalette: Array<{
    hex: string;
    rgb?: string;
    hsv?: string;
    region?: string;
    name?: string;
  }>;
  negativePrompt: string;
}): string {
  const {
    targetModel,
    canvasWidth,
    canvasHeight,
    aspectRatio,
    composition,
    background,
    subjectAndAction,
    lightingAndAtmosphere,
    cameraAndOptics,
    objects,
    textElements,
    orientationReport,
    characterIdentities = [],
    logicalRegions = [],
    colorPalette,
    negativePrompt,
  } = input;

  const dimLine =
    canvasWidth > 0 && canvasHeight > 0
      ? `${canvasWidth}x${canvasHeight} px (${aspectRatio} aspect ratio)`
      : `${aspectRatio} aspect ratio`;

  const objLines = objects.map((o) => {
    const p = o.position ?? { x: 50, y: 50, width: 20, height: 20 };
    const typeLabel = o.objectType ? ` [${o.objectType}]` : '';
    const confLabel = typeof o.confidence === 'number' ? `, conf=${o.confidence.toFixed(2)}` : '';
    return `- ${o.name || 'Element'}${typeLabel}: center (${p.x}%, ${p.y}%), size ${p.width}%x${p.height}%, layer=${o.layer || 'foreground'}, rot=${o.rotation ?? 0}°${confLabel} — ${o.description || o.appearance || ''}`.trim();
  });

  const uiObjects = objects.filter((o) =>
    /button|panel|pill|card|tablet|badge|list|header|screen|ui|icon|menu|chat|bar/i.test(
      `${o.objectType || ''} ${o.name || ''} ${o.description || ''}`
    )
  );
  const uiLines = uiObjects.map((o) => {
    const p = o.position ?? { x: 50, y: 50, width: 20, height: 10 };
    return `- ${o.name || 'UI Element'}: (${p.x}%, ${p.y}%), ${p.width}%x${p.height}%`;
  });

  const regionLines = logicalRegions.map(
    (r) =>
      `- ${r.regionType} (${r.label}) @(${r.bounds.x}%, ${r.bounds.y}%, ${r.bounds.width}%x${r.bounds.height}%): ${r.description}${r.dominantColors.length ? ` [colors: ${r.dominantColors.join(', ')}]` : ''}`
  );

  const exactTexts = textElements.map((t) => `"${t.content}"`).join(', ') || 'None';

  const typoLines = textElements.map((t) => {
    const p = t.position ?? { x: 50, y: 50, width: 20, height: 8 };
    const fx = [t.shadow, t.glow, t.effects].filter(Boolean).join(', ');
    return `- "${t.content}" @(${p.x}%, ${p.y}%, ${p.width}%x${p.height}%): ${t.fontCategory || t.style || 'sans-serif'} / ${t.fontFamily || 'matched sans'}, ${t.fontWeight || 'bold'}, size=${t.fontSizePct ?? 'auto'}%H, color=${t.color || '#FFFFFF'}, align=${t.alignment || 'left'}, tracking=${t.letterSpacing || 'normal'}, leading=${t.lineSpacing || 'normal'}${fx ? `, fx=${fx}` : ''}`;
  });

  const orientationLines = orientationReport
    ? [
        `- Facing & Head Lock: ${orientationReport.subjectFacingDirection}; head direction=${orientationReport.headDirection}; head positioned on ${orientationReport.headSideInFrame} side of frame; head rotation=${orientationReport.headRotation}; eyes=${orientationReport.eyeDirection}.`,
        `- Body & Extension Lock: ${orientationReport.bodyDirection}; body extends toward ${orientationReport.bodyExtension}; body rotation=${orientationReport.bodyRotation}; neck=${orientationReport.neckPosition}${orientationReport.tailDirection ? `; tail=${orientationReport.tailDirection}` : ''}.`,
        `- Camera & Axis Lock: horizontal=${orientationReport.horizontalOrientation}; vertical=${orientationReport.verticalOrientation}; cameraAngle=${orientationReport.cameraAngle}${orientationReport.walkingOrMovementDirection ? `; movement=${orientationReport.walkingOrMovementDirection}` : ''}.`,
        orientationReport.limbPositions?.length
          ? `- Limb & Pose Anchors: ${orientationReport.limbPositions.join('; ')}.`
          : '',
        `- Pose Summary: ${orientationReport.poseSummary}`,
        `- MANDATORY NO-FLIP CONSTRAINT: ${orientationReport.strictNoFlipRule}`,
      ].filter(Boolean)
    : [
        '- MANDATORY NO-FLIP CONSTRAINT: Preserve exact left/right subject facing direction, head position, body extension, pose, and limb placement. NEVER mirror, horizontally flip, vertically flip, rotate, or reverse subject orientation.',
      ];

  const charLines = characterIdentities.map((ch) => {
    const p = ch.position;
    if (ch.kind === 'robot' && ch.robotTraits) {
      const rt = ch.robotTraits;
      const details = [
        rt.headShape && `head=${rt.headShape}`,
        rt.eyeGeometry && `eyes=${rt.eyeGeometry}`,
        rt.eyeGlowColor && `eyeGlow=${rt.eyeGlowColor}`,
        rt.headphones && `headphones=${rt.headphones}`,
        rt.antennaAndAccessories && `accessories=${rt.antennaAndAccessories}`,
        rt.chestLogo && `chest=${rt.chestLogo}`,
        rt.armAndLegProportions && `limbs=${rt.armAndLegProportions}`,
        rt.materialAndSurfaceFinish && `finish=${rt.materialAndSurfaceFinish}`,
        rt.poseAndOrientation && `poseAndOrientation=${rt.poseAndOrientation}`,
      ]
        .filter(Boolean)
        .join('; ');
      return `- ${ch.name} [ROBOT] @(${p.x}%, ${p.y}%, ${p.width}%x${p.height}%): ${details || ch.preserveNotes || 'Preserve exact robot chassis, glowing screen eyes, and direction.'}`;
    }
    if (ch.kind === 'creature' && ch.creatureTraits) {
      const ct = ch.creatureTraits;
      const details = [
        ct.speciesOrType && `species=${ct.speciesOrType}`,
        ct.facingDirection && `FACING=${ct.facingDirection}`,
        ct.coatAndMarkings && `markings=${ct.coatAndMarkings}`,
        ct.bodyPosture && `posture=${ct.bodyPosture}`,
        ct.headHeightAndAngle && `headAngle=${ct.headHeightAndAngle}`,
        ct.shoulderAndBackCurvature && `backCurve=${ct.shoulderAndBackCurvature}`,
        ct.earAndEyePlacement && `ears/eyes=${ct.earAndEyePlacement}`,
        ct.noseAndMouth && `snout=${ct.noseAndMouth}`,
        ct.frontLeftLeg && `frontLeftLeg=${ct.frontLeftLeg}`,
        ct.frontRightLeg && `frontRightLeg=${ct.frontRightLeg}`,
        ct.backLeftLeg && `backLeftLeg=${ct.backLeftLeg}`,
        ct.backRightLeg && `backRightLeg=${ct.backRightLeg}`,
        ct.tailPosition && `tail=${ct.tailPosition}`,
        ct.weightDistribution && `weight=${ct.weightDistribution}`,
        ct.walkingStance && `stance=${ct.walkingStance}`,
        ct.orientationLockNotes && `orientationLock=${ct.orientationLockNotes}`,
      ]
        .filter(Boolean)
        .join('; ');
      return `- ${ch.name} [CREATURE/ANIMAL] @(${p.x}%, ${p.y}%, ${p.width}%x${p.height}%): ${details || ch.preserveNotes || 'Preserve exact markings, limb stance, head direction, and non-mirrored body orientation.'}`;
    }
    if (ch.kind === 'object' && ch.productPoseTraits) {
      const pt = ch.productPoseTraits;
      const details = [
        pt.objectCategory && `category=${pt.objectCategory}`,
        pt.facingDirection && `FACING=${pt.facingDirection}`,
        pt.rotationAngle && `rotation=${pt.rotationAngle}`,
        pt.cameraPerspective && `perspective=${pt.cameraPerspective}`,
        pt.tiltAndLean && `tilt=${pt.tiltAndLean}`,
        pt.placementRegion && `region=${pt.placementRegion}`,
        pt.surfaceContactAndShadow && `contact=${pt.surfaceContactAndShadow}`,
        pt.proportionNotes && `proportions=${pt.proportionNotes}`,
      ]
        .filter(Boolean)
        .join('; ');
      return `- ${ch.name} [PRIMARY OBJECT] @(${p.x}%, ${p.y}%, ${p.width}%x${p.height}%): ${details || ch.preserveNotes || 'Preserve exact angle, left/right facing, and surface orientation.'}`;
    }
    const ht = ch.humanTraits || {};
    const details = [
      ht.faceShape && `face=${ht.faceShape}`,
      ht.eyeShapeAndSize && `eyes=${ht.eyeShapeAndSize}`,
      ht.eyebrows && `eyebrows=${ht.eyebrows}`,
      ht.noseAndMouth && `nose/mouth=${ht.noseAndMouth}`,
      ht.facialExpression && `expression=${ht.facialExpression}`,
      ht.skinShading && `skin=${ht.skinShading}`,
      ht.hairColor && `hairColor=${ht.hairColor}`,
      ht.hairLength && `hairLen=${ht.hairLength}`,
      ht.hairstyle && `hairstyle=${ht.hairstyle}`,
      ht.glassesDesign && `glasses=${ht.glassesDesign}`,
      ht.headToBodyRatio && `ratio=${ht.headToBodyRatio}`,
      ht.bodyProportions && `body=${ht.bodyProportions}`,
      ht.clothingColorAndDesign && `clothing=${ht.clothingColorAndDesign}`,
      ht.pose && `pose=${ht.pose}`,
      ht.handAndFingerPositions && `hands=${ht.handAndFingerPositions}`,
      ht.cameraAngle && `angle=${ht.cameraAngle}`,
      ht.orientation && `FACING=${ht.orientation}`,
    ]
      .filter(Boolean)
      .join('; ');
    return `- ${ch.name} [${ch.kind.toUpperCase()}] @(${p.x}%, ${p.y}%, ${p.width}%x${p.height}%): ${details || ch.preserveNotes || 'Preserve exact face, hair, clothing, pose, and non-mirrored direction.'}`;
  });

  const paletteLine =
    colorPalette
      .map(
        (c) =>
          `${c.hex}${c.rgb ? ` ${c.rgb}` : ''}${c.hsv ? ` ${c.hsv}` : ''} (${c.region || c.name || 'tone'})`
      )
      .join('; ') || 'Preserve original reference palette';

  const orientationNegativeAdditions =
    /mirror|flip|reversed/i.test(negativePrompt)
      ? ''
      : ', mirrored subject, horizontally flipped pose, vertically inverted frame, reversed facing direction, swapped left/right limbs or head';

  const sections = [
    ...(input.reconstructionMode === 'reference' ? [REFERENCE_LOCK_DIRECTIVE] : []),
    `1. DIMENSIONS & ASPECT RATIO: ${dimLine}`,
    `2. COMPOSITION, ORIENTATION LOCK & LOGICAL REGIONS: ${composition || 'Preserve exact original grid, spacing, and visual hierarchy.'}\n${orientationLines[0]}${regionLines.length ? `\n${regionLines.join('\n')}` : ''}`,
    `3. OBJECT COORDINATES (0-100%):\n${objLines.join('\n') || '- Preserve all reference elements in place.'}`,
    `4. EXACT EXTRACTED TEXT (VERBATIM): ${exactTexts}`,
    `5. TYPOGRAPHY SPECIFICATIONS:\n${typoLines.join('\n') || '- No visible text elements.'}`,
    `6. EXACT COLOR PALETTE (HEX / RGB / HSV): ${paletteLine}`,
    `7. SUBJECT ORIENTATION, POSE & IDENTITY LOCK:\n${[...orientationLines, ...charLines].join('\n') || subjectAndAction || 'Preserve exact subject identity, pose, direction, and proportions.'}`,
    `8. UI COMPONENT POSITIONING:\n${uiLines.join('\n') || '- Preserve any detected interface elements at exact source coordinates.'}`,
    `9. LIGHTING & SHADOWS: ${lightingAndAtmosphere || 'Preserve original lighting direction, glow, shadows, and reflections.'}`,
    `10. BACKGROUND & DEPTH: ${[background, cameraAndOptics].filter(Boolean).join(' · ') || 'Preserve original background gradients, perspective, and depth of field.'}`,
    `11. PRESERVATION RULES: Target=${targetModel}. Reconstruct exact source composition, subject orientation (left/right facing, head side, body extension, limb placement), proportions, colors, typography, and layout hierarchy without creative redesign, mirroring, flipping, added props, or missing details.`,
    `12. NEGATIVE CONSTRAINTS: ${negativePrompt}${orientationNegativeAdditions}`,
  ];

  if (targetModel === 'Midjourney v6.1') {
    sections.push(`--ar ${aspectRatio || '16:9'} --v 6.1 --style raw`);
  }

  return sections.join('\n\n');
}

function normalizeValidatedPayload(
  validated: ReturnType<typeof RawAnalysisResponseSchema.parse>,
  params: {
    targetModel: string;
    granularity: string;
    reconstructionMode: 'reference' | 'precision';
    imageWidth?: number;
    imageHeight?: number;
    aspectRatio?: string;
    imageHash: string;
    spatialColorMap?: Record<string, unknown>;
  }
) {
  const spec = validated.structuredSpec;
  const aspect =
    validated.suggestedAspectRatio?.trim() ||
    spec.canvas.aspectRatio?.trim() ||
    params.aspectRatio ||
    '16:9';

  const rawColors = spec.colorPalette ?? spec.colors ?? [];
  const colorPalette = rawColors.slice(0, 12).map((c) => ({
    hex: c.hex,
    rgb: c.rgb?.trim() || hexToRgbString(c.hex),
    hsv: c.hsv?.trim() || hexToHsvString(c.hex),
    name: c.name || 'Observed Tone',
    role: c.role || 'accent',
    region: c.region,
    sharePct: c.sharePct,
  }));

  const layerSwatches = (validated.layers.colorSwatches || []).slice(0, 8).map((s) => ({
    hex: s.hex,
    rgb: s.rgb?.trim() || hexToRgbString(s.hex),
    hsv: s.hsv?.trim() || hexToHsvString(s.hex),
    name: s.name || 'Observed Tone',
  }));

  const colorSwatches =
    layerSwatches.length > 0
      ? layerSwatches
      : colorPalette.slice(0, 8).map((c) => ({ hex: c.hex, rgb: c.rgb, hsv: c.hsv, name: c.name }));

  const normalizedObjectsInput = normalizePositionBatch(
    spec.objects || [],
    params.imageWidth,
    params.imageHeight
  );

  const objects = normalizedObjectsInput.slice(0, 28).map((o, idx) => ({
    id: o.id || `object_${idx + 1}`,
    name: o.name || o.id.replace(/_/g, ' '),
    objectType: o.objectType || 'element',
    description: cleanFiller(o.description || o.appearance || o.name || 'Visual element'),
    position: o.position,
    center_x: o.position.x,
    center_y: o.position.y,
    width: o.position.width,
    height: o.position.height,
    rotation: o.rotation ?? 0,
    layer: o.layer || 'foreground',
    confidence: o.confidence ?? 0.95,
    appearance: cleanFiller(o.appearance || o.description || ''),
    color: o.color || '',
    relationships: o.relationships || [],
    importance: o.importance || 'high',
  }));

  const boundingBoxes = objects.map((o) => ({
    object: o.name || o.id.replace(/_/g, ' '),
    objectType: o.objectType,
    x: o.position.x,
    y: o.position.y,
    width: o.position.width,
    height: o.position.height,
    layer: o.layer,
    alignment: o.position.x < 35 ? 'left' : o.position.x > 65 ? 'right' : 'center',
    confidence: o.confidence,
  }));

  const rawTextElements = normalizePositionBatch(
    spec.textElements ?? spec.typography ?? [],
    params.imageWidth,
    params.imageHeight
  );
  const textElements = rawTextElements
    .map((t) => ({
      content: (t.content ?? t.text ?? '').trim(),
      style: t.style || t.fontStyle || 'sans-serif',
      fontCategory: t.fontCategory || t.style || 'sans-serif',
      fontFamily: t.fontFamily,
      fontSizePct: t.fontSizePct,
      fontWeight: t.fontWeight || 'bold',
      color: t.color || t.colorHex || '#FFFFFF',
      alignment: t.alignment || 'left',
      letterSpacing: t.letterSpacing,
      lineSpacing: t.lineSpacing,
      outline: t.outline,
      shadow: t.shadow,
      glow: t.glow,
      effects: t.effects || [t.outline, t.shadow, t.glow].filter(Boolean).join(', ') || undefined,
      rotation: t.rotation ?? 0,
      position: t.position,
    }))
    .filter((t) => t.content.length > 0);

  const normalizedCharacters = normalizePositionBatch(
    spec.characterIdentities || [],
    params.imageWidth,
    params.imageHeight
  ).slice(0, 8);

  const normalizedRegionsWrapped = normalizePositionBatch(
    (spec.logicalRegions || []).map((r) => ({ ...r, position: r.bounds })),
    params.imageWidth,
    params.imageHeight
  );
  const logicalRegions = normalizedRegionsWrapped.slice(0, 10).map(({ position, ...rest }) => ({
    ...rest,
    bounds: position,
  }));

  const extractedText =
    textElements.length > 0
      ? Array.from(new Set(textElements.map((t) => t.content)))
      : validated.extractedText.filter((s) => s.trim().length > 0);

  const lightingArr = Array.isArray(spec.lighting) ? spec.lighting : [];
  const negativePrompt =
    cleanFiller(validated.negativePrompt) ||
    (spec.negativeConstraints.length > 0
      ? spec.negativeConstraints.join(', ')
      : 'altered composition, moved objects, changed proportions, modified text, replaced background, missing UI buttons, color palette shift');

  const canvasWidth = params.imageWidth || spec.canvas.width || 0;
  const canvasHeight = params.imageHeight || spec.canvas.height || 0;
  const resolvedPalette =
    colorPalette.length > 0
      ? colorPalette
      : colorSwatches.map((sw, i) => ({
          hex: sw.hex,
          rgb: sw.rgb || hexToRgbString(sw.hex),
          hsv: sw.hsv || hexToHsvString(sw.hex),
          name: sw.name,
          role: i === 0 ? 'primary' : 'accent',
          region: sw.name,
        }));

  const masterPrompt = build12SectionReconstructionPrompt({
    reconstructionMode: params.reconstructionMode,
    targetModel: params.targetModel,
    canvasWidth,
    canvasHeight,
    aspectRatio: aspect,
    composition: cleanFiller(spec.canvas.composition) || cleanFiller(validated.layers.compositionAndFraming),
    background: cleanFiller(spec.canvas.background),
    subjectAndAction: cleanFiller(validated.layers.subjectAndAction),
    lightingAndAtmosphere: lightingArr.join('; ') || cleanFiller(validated.layers.lightingAndAtmosphere),
    cameraAndOptics: cleanFiller(validated.layers.cameraAndOptics),
    objects,
    textElements,
    orientationReport: spec.orientationReport,
    characterIdentities: normalizedCharacters,
    logicalRegions,
    colorPalette: resolvedPalette,
    negativePrompt,
  });

  return {
    title: cleanFiller(validated.title),
    masterPrompt,
    negativePrompt,
    suggestedAspectRatio: aspect,
    keywords: validated.keywords.slice(0, 14),
    extractedText,
    boundingBoxes,
    structuredSpec: {
      canvas: {
        width: params.imageWidth || spec.canvas.width || 0,
        height: params.imageHeight || spec.canvas.height || 0,
        aspectRatio: aspect,
        background: cleanFiller(spec.canvas.background),
        composition: cleanFiller(spec.canvas.composition),
        visualHierarchy: spec.canvas.visualHierarchy || [],
      },
      objects,
      textElements,
      ...(spec.orientationReport ? { orientationReport: spec.orientationReport } : {}),
      characterIdentities: normalizedCharacters,
      logicalRegions,
      colorPalette:
        colorPalette.length > 0
          ? colorPalette
          : colorSwatches.map((sw, i) => ({
              hex: sw.hex,
              rgb: sw.rgb || hexToRgbString(sw.hex),
              hsv: sw.hsv || hexToHsvString(sw.hex),
              name: sw.name,
              role: i === 0 ? 'primary' : 'accent',
            })),
      ...(params.spatialColorMap ? { spatialColorMap: params.spatialColorMap } : {}),
      lighting: lightingArr,
      effects: spec.effects || [],
      relationships: spec.relationships || [],
      negativeConstraints: spec.negativeConstraints || [],
      uncertainties: spec.uncertainties || [],
    },
    layers: {
      subjectAndAction: cleanFiller(validated.layers.subjectAndAction),
      compositionAndFraming: cleanFiller(validated.layers.compositionAndFraming),
      lightingAndAtmosphere: cleanFiller(validated.layers.lightingAndAtmosphere),
      colorPaletteSummary: cleanFiller(validated.layers.colorPaletteSummary),
      colorSwatches,
      materialsAndTextures: cleanFiller(validated.layers.materialsAndTextures),
      cameraAndOptics: cleanFiller(validated.layers.cameraAndOptics),
      styleAndMedium: cleanFiller(validated.layers.styleAndMedium),
    },
    targetModel: params.targetModel,
    granularity: params.granularity,
    reconstructionMode: params.reconstructionMode,
    imageHash: params.imageHash,
    cached: false,
    analyzedAt: new Date().toISOString(),
  };
}

function isPermanentQuotaOrBillingError(err: unknown): boolean {
  const message = err instanceof Error ? err.message : String(err);
  const status = (err as { status?: number })?.status;
  if (status === 401 || status === 403) return true;
  if (/API_KEY_INVALID|API key not valid|PERMISSION_DENIED|billing|free_tier|FreeTier|PerDay|limit:\s*0/i.test(message)) {
    return true;
  }
  return false;
}

function isQuotaOrRateLimitError(err: unknown): boolean {
  const message = err instanceof Error ? err.message : String(err);
  const status = (err as { status?: number })?.status;
  return status === 429 || /RESOURCE_EXHAUSTED|quota|rate limit|429/i.test(message);
}

function isModelNotFoundError(err: unknown): boolean {
  const message = err instanceof Error ? err.message : String(err);
  const status = (err as { status?: number })?.status;
  return status === 404 || /NOT_FOUND|is not found for API version|unsupported model|not supported for generateContent/i.test(message);
}

function isUnsupportedImageInputError(err: unknown): boolean {
  const message = err instanceof Error ? err.message : String(err);
  return /unsupported image|unable to process input image|image.*not supported|mime.*type|invalid image|inlineData/i.test(
    message
  );
}

function isThinkingUnsupportedError(err: unknown): boolean {
  const message = err instanceof Error ? err.message : String(err);
  const status = (err as { status?: number })?.status;
  return (status === 400 || /INVALID_ARGUMENT/i.test(message)) && /thinking/i.test(message);
}

function isRetryableError(err: unknown): boolean {
  const message = err instanceof Error ? err.message : String(err);
  const status = (err as { status?: number })?.status;
  if (isPermanentQuotaOrBillingError(err) || isModelNotFoundError(err)) {
    return false;
  }
  if (isQuotaOrRateLimitError(err)) {
    return true;
  }
  if (status === 500 || status === 502 || status === 503 || status === 504) {
    return true;
  }
  return /temporarily|ECONNRESET|ETIMEDOUT|503|502|504/i.test(message);
}

function classifyGeminiError(error: unknown): {
  status: number;
  code: string;
  message: string;
  retryable: boolean;
  quotaStatus?: ServerQuotaStatus;
} {
  const errObj = error as { status?: number; message?: string };
  const rawMessage = errObj?.message || 'Gemini API request failed.';

  if (/API_KEY_INVALID|API key not valid|invalid api key/i.test(rawMessage) || errObj?.status === 401) {
    return {
      status: 401,
      code: 'INVALID_API_KEY',
      message: 'API key rejected by Gemini. Verify GEMINI_API_KEY in your server environment variables.',
      retryable: false,
      quotaStatus: 'invalid_key',
    };
  }
  if (
    /billing|paid|free_tier|FreeTier|limit:\s*0/i.test(rawMessage) ||
    (/PERMISSION_DENIED|403/i.test(rawMessage) && /billing|tier|quota|image/i.test(rawMessage))
  ) {
    return {
      status: 403,
      code: 'BILLING_REQUIRED',
      message:
        'Billing or paid API access is required for this Gemini model. Use a billing-enabled API key or use the downloadable Prompt + Reference Package for external AI generators.',
      retryable: false,
      quotaStatus: 'billing_required',
    };
  }
  if (/PERMISSION_DENIED|403/i.test(rawMessage) || errObj?.status === 403) {
    return {
      status: 403,
      code: 'PERMISSION_DENIED',
      message: 'Permission denied by Gemini API. Check that your GEMINI_API_KEY has access to the configured model.',
      retryable: false,
      quotaStatus: 'billing_required',
    };
  }
  if (/PerDay|daily/i.test(rawMessage)) {
    return {
      status: 429,
      code: 'QUOTA_EXHAUSTED',
      message:
        'Gemini API daily quota exhausted for this model. Wait for quota reset, upgrade your plan, or use the Prompt + Reference Package externally.',
      retryable: false,
      quotaStatus: 'exhausted',
    };
  }
  if (/RESOURCE_EXHAUSTED|quota|rate limit|429/i.test(rawMessage) || errObj?.status === 429) {
    return {
      status: 429,
      code: 'RATE_LIMITED',
      message: 'Gemini API rate limit or quota exceeded. Wait a moment before retrying.',
      retryable: true,
      quotaStatus: 'exhausted',
    };
  }
  if (isModelNotFoundError(error)) {
    return {
      status: 400,
      code: 'MODEL_UNAVAILABLE',
      message:
        'Configured Gemini model is unavailable or unsupported. Check GEMINI_MODEL in your server environment variables (recommended: gemini-3.5-flash-lite, gemini-3.8-flash, or gemini-4-hydrogen).',
      retryable: false,
      quotaStatus: 'unsupported_model',
    };
  }
  if (isUnsupportedImageInputError(error)) {
    return {
      status: 400,
      code: 'UNSUPPORTED_IMAGE_INPUT',
      message: 'The selected model or request could not process this image format. Upload a PNG, JPEG, or WebP image.',
      retryable: false,
    };
  }
  if (/returned an empty response/i.test(rawMessage)) {
    return {
      status: 502,
      code: 'EMPTY_AI_RESPONSE',
      message: 'Gemini Vision returned an empty response. Please retry analysis.',
      retryable: true,
    };
  }
  if (/timed out/i.test(rawMessage)) {
    return {
      status: 504,
      code: 'GEMINI_TIMEOUT',
      message: 'Gemini API request timed out. Try "Balanced Detail" granularity or retry.',
      retryable: true,
    };
  }

  const status =
    typeof errObj?.status === 'number' && errObj.status >= 400 && errObj.status < 600
      ? errObj.status
      : 500;

  return {
    status,
    code: 'ANALYSIS_FAILED',
    message: status >= 500 ? 'Gemini analysis failed due to a server or upstream error. Please retry.' : rawMessage,
    retryable: status >= 500,
  };
}

async function withRetryAndTimeout<T>(fn: () => Promise<T>, signal?: AbortSignal, timeoutMs = REQUEST_TIMEOUT_MS): Promise<T> {
  const maxAttempts = 3;
  let lastError: unknown;

  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    if (signal?.aborted) {
      throw new Error('Request cancelled.');
    }
    let timer: ReturnType<typeof setTimeout> | undefined;
    let onAbort: (() => void) | undefined;
    try {
      const timeoutPromise = new Promise<never>((_, reject) => {
        timer = setTimeout(() => {
          reject(new Error(`Gemini request timed out after ${Math.round(timeoutMs / 1000)}s.`));
        }, timeoutMs);
        timer.unref?.();
      });
      const racers: Array<Promise<T>> = [fn(), timeoutPromise];
      if (signal) {
        racers.push(
          new Promise<never>((_, reject) => {
            onAbort = () => reject(new Error('Request cancelled.'));
            signal.addEventListener('abort', onAbort, { once: true });
          })
        );
      }
      return await Promise.race(racers);
    } catch (error) {
      lastError = error;
      if (!isPermanentQuotaOrBillingError(error)) {
        console.warn(
          `[PromptVision] Gemini attempt ${attempt + 1} failed:`,
          error instanceof Error ? error.message : error
        );
      }
      if (attempt < maxAttempts - 1 && isRetryableError(error) && !signal?.aborted) {
        const delayMs = 900 * Math.pow(2, attempt);
        await new Promise((resolve) => setTimeout(resolve, delayMs));
        continue;
      }
      throw error;
    } finally {
      if (timer) clearTimeout(timer);
      if (signal && onAbort) {
        signal.removeEventListener('abort', onAbort);
      }
    }
  }
  throw lastError;
}

async function generateContentAdaptive(
  ai: GoogleGenAI,
  params: {
    model: string;
    contents: unknown;
    config?: Record<string, unknown>;
  }
) {
  try {
    return await ai.models.generateContent(params as never);
  } catch (err) {
    if (isThinkingUnsupportedError(err) && params.config && 'thinkingConfig' in params.config) {
      const { thinkingConfig: _omit, ...restConfig } = params.config;
      return await ai.models.generateContent({
        ...params,
        config: restConfig,
      } as never);
    }
    throw err;
  }
}

async function generateContentStreamAdaptive(
  ai: GoogleGenAI,
  params: {
    model: string;
    contents: unknown;
    config?: Record<string, unknown>;
  }
) {
  try {
    return await ai.models.generateContentStream(params as never);
  } catch (err) {
    if (isThinkingUnsupportedError(err) && params.config && 'thinkingConfig' in params.config) {
      const { thinkingConfig: _omit, ...restConfig } = params.config;
      return await ai.models.generateContentStream({
        ...params,
        config: restConfig,
      } as never);
    }
    throw err;
  }
}

let primaryCooldownUntil = 0;

async function runWithModelFallback<T>(
  fn: (modelName: string) => Promise<T>,
  signal?: AbortSignal,
  preferredModel?: string
): Promise<{ result: T; modelUsed: string }> {
  const { model: primaryModel, explicitlyConfigured } = resolveActiveVisionModel(preferredModel);

  if (!isVisionCapableModelName(primaryModel)) {
    throw Object.assign(
      new Error(`Model "${primaryModel}" does not support vision image analysis.`),
      { status: 400 }
    );
  }

  const fallbacks = BUILTIN_VISION_FALLBACKS.filter((m) => m !== primaryModel);

  if (!explicitlyConfigured && Date.now() < primaryCooldownUntil && fallbacks.length > 0) {
    const fallbackModel = fallbacks[0];
    const result = await withRetryAndTimeout(() => fn(fallbackModel), signal);
    return { result, modelUsed: fallbackModel };
  }

  try {
    const result = await withRetryAndTimeout(() => fn(primaryModel), signal);
    return { result, modelUsed: primaryModel };
  } catch (primaryErr) {
    // Only auto-fallback when using the built-in default or on quota/transient errors across verified vision models;
    // If an explicit invalid model was configured (e.g., via GEMINI_MODEL), surface the exact model error instead of hiding it.
    const isQuota = isQuotaOrRateLimitError(primaryErr);
    const isTransient = isRetryableError(primaryErr);
    const canFallback =
      !signal?.aborted &&
      fallbacks.length > 0 &&
      (isQuota || isTransient || (!explicitlyConfigured && isModelNotFoundError(primaryErr)));

    if (canFallback) {
      const msg = primaryErr instanceof Error ? primaryErr.message : String(primaryErr);
      if (isQuota && !explicitlyConfigured) {
        const cooldownMs = /PerDay|daily/i.test(msg) ? 60 * 60 * 1000 : 60 * 1000;
        primaryCooldownUntil = Date.now() + cooldownMs;
      }
      for (const fallbackModel of fallbacks) {
        try {
          console.log(
            `[PromptVision] Vision model ${primaryModel} unavailable; trying vision fallback ${fallbackModel}`
          );
          const result = await withRetryAndTimeout(() => fn(fallbackModel), signal);
          return { result, modelUsed: fallbackModel };
        } catch (fbErr) {
          if (fallbackModel === fallbacks[fallbacks.length - 1]) {
            throw fbErr;
          }
        }
      }
    }
    throw primaryErr;
  }
}

async function checkVisionConnectivity(
  ai: GoogleGenAI,
  visionModel: string,
  forceRefresh = false
): Promise<{
  connected: boolean;
  modelAvailable: boolean;
  error: string | null;
  code?: string;
}> {
  if (!isVisionCapableModelName(visionModel)) {
    return {
      connected: false,
      modelAvailable: false,
      error: `Model "${visionModel}" does not support vision image analysis.`,
      code: 'UNSUPPORTED_MODEL',
    };
  }

  const keyHash = createHash('sha256').update(getApiKey()).digest('hex').slice(0, 12);
  const cacheKey = `${keyHash}:${visionModel}`;
  const cached = visionHealthCache.get(cacheKey);
  if (!forceRefresh && cached && Date.now() - cached.checkedAt < HEALTH_CACHE_TTL_MS) {
    return {
      connected: cached.visionConnected,
      modelAvailable: cached.visionConnected,
      error: cached.visionError,
      code: cached.errorCode,
    };
  }

  try {
    const timeoutPromise = new Promise<never>((_, reject) => {
      const t = setTimeout(() => reject(new Error('Gemini health check timed out.')), 10_000);
      t.unref?.();
    });
    await Promise.race([ai.models.get({ model: visionModel }), timeoutPromise]);
    visionHealthCache.set(cacheKey, {
      checkedAt: Date.now(),
      apiKeyHash: keyHash,
      visionConnected: true,
      visionError: null,
    });
    return { connected: true, modelAvailable: true, error: null };
  } catch (err) {
    const classified = classifyGeminiError(err);
    const modelAvailable =
      classified.code !== 'MODEL_UNAVAILABLE' &&
      classified.code !== 'UNSUPPORTED_MODEL' &&
      classified.code !== 'INVALID_API_KEY' &&
      classified.code !== 'PERMISSION_DENIED';
    visionHealthCache.set(cacheKey, {
      checkedAt: Date.now(),
      apiKeyHash: keyHash,
      visionConnected: false,
      visionError: classified.message,
      errorCode: classified.code,
    });
    return {
      connected: false,
      modelAvailable,
      error: classified.message,
      code: classified.code,
    };
  }
}

async function validateAndRepairAnalysisJson(
  ai: GoogleGenAI,
  rawText: string,
  modelUsed: string,
  signal?: AbortSignal,
  regenerateFn?: () => Promise<string>
) {
  let validationIssue = '';
  const isRunaway = detectRunawayRepetition(rawText);

  if (!isRunaway) {
    try {
      const parsed = parseJsonSafely(rawText);
      const check = RawAnalysisResponseSchema.safeParse(parsed);
      if (check.success) {
        return check.data;
      }
      validationIssue = check.error.issues
        .slice(0, 6)
        .map((i) => `${i.path.join('.')}: ${i.message}`)
        .join('; ');
    } catch (err) {
      validationIssue = err instanceof Error ? err.message : 'Invalid JSON syntax';
    }
  } else {
    validationIssue = 'Runaway repetitive JSON stream detected; clean regeneration required.';
  }

  console.warn('[PromptVision] JSON validation issue:', validationIssue);

  if (!isRunaway) {
    try {
      const repairResponse = await withRetryAndTimeout(
        () =>
          generateContentAdaptive(ai, {
            model: modelUsed,
            contents: `Repair the following JSON so it is valid JSON matching the required PromptVision schema. Keep descriptions concise so output does not truncate.
Validation issues found: ${validationIssue}
Malformed output:
${rawText.slice(0, 18000)}

Return ONLY the repaired valid JSON object with fields: structuredSpec (canvas, objects, textElements, colorPalette, lighting, effects, relationships, negativeConstraints, uncertainties), layers (subjectAndAction, compositionAndFraming, lightingAndAtmosphere, colorPaletteSummary, colorSwatches, materialsAndTextures, cameraAndOptics, styleAndMedium), title, masterPrompt, negativePrompt, suggestedAspectRatio, keywords.`,
            config: {
              thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
              responseMimeType: 'application/json',
              temperature: 0.1,
              maxOutputTokens: 6144,
            },
          }),
        signal
      );

      const repairedParsed = parseJsonSafely((repairResponse.text ?? '').trim());
      const recheck = RawAnalysisResponseSchema.safeParse(repairedParsed);
      if (recheck.success) {
        return recheck.data;
      }
      validationIssue = recheck.error.issues
        .slice(0, 4)
        .map((i) => `${i.path.join('.')}: ${i.message}`)
        .join('; ');
    } catch (repairErr) {
      validationIssue = repairErr instanceof Error ? repairErr.message : validationIssue;
    }
  }

  if (regenerateFn && !signal?.aborted) {
    console.warn('[PromptVision] Triggering controlled clean regeneration after malformed JSON...');
    const freshText = await regenerateFn();
    const freshParsed = parseJsonSafely(freshText);
    const freshCheck = RawAnalysisResponseSchema.safeParse(freshParsed);
    if (freshCheck.success) {
      return freshCheck.data;
    }
  }

  console.warn('[PromptVision] Final JSON validation failed:', validationIssue);
  throw new Error(
    `Incomplete or malformed JSON analysis returned (${validationIssue}). Click Retry Analysis to regenerate cleanly.`
  );
}

async function enrichSpecRegionsIfSparse(params: {
  ai: GoogleGenAI;
  modelUsed: string;
  safeMime: string;
  imageBase64: string;
  imageWidth?: number;
  imageHeight?: number;
  validated: ReturnType<typeof RawAnalysisResponseSchema.parse>;
  signal?: AbortSignal;
}) {
  const { ai, modelUsed, safeMime, imageBase64, imageWidth, imageHeight, validated, signal } = params;
  const existingObjects = normalizePositionBatch(
    validated.structuredSpec.objects || [],
    imageWidth,
    imageHeight
  );
  const existingTexts = normalizePositionBatch(
    validated.structuredSpec.textElements ?? validated.structuredSpec.typography ?? [],
    imageWidth,
    imageHeight
  );
  validated.structuredSpec.objects = existingObjects;
  validated.structuredSpec.textElements = existingTexts;

  if (existingObjects.length >= 7 && existingTexts.length >= 5) {
    return validated;
  }

  try {
    const existingTextSet = new Set(
      existingTexts.map((t) => (t.content ?? t.text ?? '').trim().toLowerCase()).filter(Boolean)
    );
    const existingObjSet = new Set(
      existingObjects.map((o) => (o.name || o.id).trim().toLowerCase())
    );

    const regionResponse = await withRetryAndTimeout(
      () =>
        generateContentAdaptive(ai, {
          model: modelUsed,
          contents: {
            parts: [
              { inlineData: { mimeType: safeMime, data: imageBase64 } },
              {
                text: `Perform a regional OCR and object completeness sweep across all 5 image zones (Header/Top, Left Subject, Center UI/Buttons, Right Display/Panel, Bottom Foreground/Badges) to catch any missed items.
CRITICAL COORDINATE SCALE RULE: ALL position {x, y, width, height} values MUST be percentages 0 to 100 of canvas width/height (e.g. canvas center is x:50, y:50). NEVER output pixel coordinates and NEVER use 0-1000 scale.
Already recorded texts: ${JSON.stringify(Array.from(existingTextSet))}
Already recorded objects: ${JSON.stringify(Array.from(existingObjSet))}

Return ONLY valid JSON listing ONLY newly discovered additional objects and additional textElements (do not duplicate existing ones):
{
  "additionalObjects": [
    { "id": "extra_obj_1", "name": "Object/Button/Panel Name", "description": "appearance and contents", "position": { "x": 50, "y": 50, "width": 15, "height": 10 }, "rotation": 0, "layer": "foreground|middle-ground|background", "appearance": "details", "color": "#HEX", "relationships": ["relative location"], "importance": "high|supporting" }
  ],
  "additionalTextElements": [
    { "content": "Exact verbatim text", "style": "sans-serif|serif", "fontFamily": "closest font family", "fontSizePct": 3.5, "fontWeight": "bold|semibold|regular", "color": "#FFFFFF", "alignment": "left|center|right", "letterSpacing": "normal", "outline": "none", "shadow": "subtle drop shadow", "glow": "none", "rotation": 0, "position": { "x": 50, "y": 50, "width": 20, "height": 6 } }
  ]
}`,
              },
            ],
          },
          config: {
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            responseMimeType: 'application/json',
            maxOutputTokens: 4096,
          },
        }),
      signal,
      18_000
    );

    const parsed = parseJsonSafely((regionResponse.text ?? '{}').trim());
    const extraObjs = Array.isArray(parsed.additionalObjects) ? parsed.additionalObjects : [];
    const extraTexts = Array.isArray(parsed.additionalTextElements)
      ? parsed.additionalTextElements
      : [];

    const parsedExtraObjs = [];
    for (const rawObj of extraObjs) {
      if (!rawObj || typeof rawObj !== 'object') continue;
      const candidate = rawObj as Record<string, unknown>;
      const name = String(candidate.name || '').trim();
      if (!name || existingObjSet.has(name.toLowerCase())) continue;
      const objCheck = StructuredObjectSchema.safeParse(candidate);
      if (objCheck.success) {
        existingObjSet.add(name.toLowerCase());
        parsedExtraObjs.push(objCheck.data);
      }
    }

    const parsedExtraTexts = [];
    for (const rawTxt of extraTexts) {
      if (!rawTxt || typeof rawTxt !== 'object') continue;
      const candidate = rawTxt as Record<string, unknown>;
      const txtStr = String(candidate.content || candidate.text || '').trim();
      if (!txtStr || existingTextSet.has(txtStr.toLowerCase())) continue;
      const txtCheck = TextElementSchema.safeParse(candidate);
      if (txtCheck.success) {
        existingTextSet.add(txtStr.toLowerCase());
        parsedExtraTexts.push(txtCheck.data);
      }
    }

    validated.structuredSpec.objects = [
      ...existingObjects,
      ...normalizePositionBatch(parsedExtraObjs, imageWidth, imageHeight),
    ];
    validated.structuredSpec.textElements = [
      ...existingTexts,
      ...normalizePositionBatch(parsedExtraTexts, imageWidth, imageHeight),
    ];
  } catch (err) {
    console.warn(
      '[PromptVision] Optional multi-region enrichment skipped:',
      err instanceof Error ? err.message : err
    );
  }
  return validated;
}

function buildAnalysisPrompts(params: {
  safeTargetModel: string;
  safeGranularity: string;
  safeFocusNotes: string;
  reconstructionMode: 'reference' | 'precision';
  aspectRatio?: string;
  imageWidth?: number;
  imageHeight?: number;
  spatialColorMap?: unknown;
}) {
  const {
    safeTargetModel,
    safeGranularity,
    safeFocusNotes,
    reconstructionMode,
    aspectRatio,
    imageWidth,
    imageHeight,
    spatialColorMap,
  } = params;
  const detailInstruction =
    safeGranularity === 'Maximum Micro-Detail (7-Layer)'
      ? 'Perform exhaustive visual extraction across all 7 layers: canvas/composition, 0-100% object bounding boxes with rotation & relationships, HEX + RGB colors & gradient directions, verbatim OCR text with font family/size/weight/alignment/letter-spacing/shadow/glow, character/mascot identity, lighting/shadows/glow, and technical rendering.'
      : 'Extract crisp, factual structured details across all 7 layers, spatial objects, HEX/RGB colors, and exact OCR text.';

  const measuredColorHint = spatialColorMap
    ? `Measured reference pixel color map (use these exact sampled HEX/RGB values for regional background, gradient stops, glow, shadow, and borders): ${JSON.stringify(spatialColorMap).slice(0, 1800)}`
    : '';

  const systemInstruction = [
    'You are PromptVision AI, an ultra-precise visual reconstruction and computer vision analysis engine.',
    'Never invent missing details or text, never paraphrase visible text, never change positions, and never use generic filler like masterpiece, stunning, world-class, or beautiful.',
    'CRITICAL COORDINATE SCALE RULE: ALL x, y, width, height coordinates in objects and textElements MUST be percentages 0 to 100 of canvas width/height (e.g. canvas center is x:50, y:50, full span is 100). NEVER output pixel coordinates and NEVER output 0-1000 normalized boxes.',
    'If any small text or occluded detail is illegible, omit guessing and record it inside structuredSpec.uncertainties.',
    detailInstruction,
    measuredColorHint,
    getTargetModelInstructions(safeTargetModel, aspectRatio, reconstructionMode),
    safeFocusNotes,
    'Return ONLY a single valid JSON object under 22000 characters total without truncating objects or textElements.',
  ]
    .filter(Boolean)
    .join(' ');

  const userPrompt = `Inspect this reference image (aspectRatio ${aspectRatio || '16:9'}) thoroughly and return ONLY valid JSON matching this schema.
CRITICAL COORDINATE SCALE RULE: Every position {x, y, width, height} MUST be a 0-100 percentage of canvas width/height (e.g. center x=50, y=50; left column x=20; right column x=80). NEVER use pixels (${imageWidth || 0} or ${imageHeight || 0}) or 0-1000 coordinates for x, y, width, height!
Completeness requirements:
- In "orientationReport": MANDATORY FOR EVERY IMAGE (animals, humans, robots, products, buildings, banners, scenes). Lock exact left-vs-right and front-vs-back orientation so the subject is NEVER mirrored, horizontally flipped, vertically flipped, rotated, or re-centered! Explicitly state which side of the frame the head/front sits on ("left", "right", "center"), which side the body/tail extends toward ("extending right", "extending left"), exact facing direction ("facing left / front-left / right / straight toward camera"), head/body/neck rotation, eye direction, tail direction, every limb/leg/arm/paw position, and walking/movement direction.
- In "objects": detect EVERY distinct visible subject, animal, character, product, vehicle, building, crown/icon, device/tablet, UI panel, button pill, badge, prop, and key background structure with objectType, center x/y/width/height (0-100%), and confidence (0.0-1.0).
- In "textElements": extract EVERY readable headline, subtitle, CTA button label, difficulty option, badge, and card text verbatim as separate entries with fontCategory, fontFamily approximation, fontSizePct, fontWeight, alignment, letterSpacing, lineSpacing, outline, shadow, glow, and rotation (preserve exact capitalization and punctuation; do not merge separate UI buttons).
- In "characterIdentities": extract rich identity & pose traits for EVERY human ("kind":"human" + humanTraits), robot ("kind":"robot" + robotTraits), animal/creature ("kind":"creature" + creatureTraits with speciesOrType, coatAndMarkings, bodyPosture, headHeightAndAngle, shoulderAndBackCurvature, frontLeftLeg, frontRightLeg, backLeftLeg, backRightLeg, earAndEyePlacement, noseAndMouth, tailPosition, weightDistribution, walkingStance, facingDirection, orientationLockNotes), AND primary foreground object/product ("kind":"object" + productPoseTraits) + 0-100% position + primaryColors.
- In "logicalRegions": decompose the image into logical visual regions using regionType from [header_title, left_features, main_character, right_interface, background, bottom_branding, decorative_objects] with top-left bounds {x, y, width, height} (0-100%), dominantColors, objectIds, and textContents.
- In "colorPalette": extract 6-12 colors tied explicitly to their visual "region" with exact HEX, RGB, and HSV strings.
{
  "structuredSpec": {
    "canvas": {
      "width": ${imageWidth || 0},
      "height": ${imageHeight || 0},
      "aspectRatio": "${aspectRatio || '16:9'}",
      "background": "exact background color/gradient directions and backdrop details",
      "composition": "layout grid, focal point, margins, negative space, foreground/midground/background",
      "visualHierarchy": ["primary focal element", "secondary elements", "supporting badges/UI"]
    },
    "orientationReport": {
      "subjectFacingDirection": "exact facing direction in viewer frame coordinates, e.g. facing toward the LEFT edge / front-left",
      "headDirection": "e.g. head angled toward left/front-left looking forward-left",
      "headSideInFrame": "left|center-left|center|center-right|right",
      "bodyDirection": "e.g. side-three-quarter profile oriented left-to-right",
      "bodyExtension": "e.g. torso and hindquarters extend toward the RIGHT side of the frame",
      "horizontalOrientation": "strictly non-mirrored left-to-right orientation matching reference",
      "verticalOrientation": "upright non-inverted vertical orientation",
      "cameraAngle": "eye-level / slight downward / low angle",
      "headRotation": "exact head yaw/tilt, e.g. slight 15deg turn toward viewer-left",
      "bodyRotation": "exact torso angle in frame",
      "neckPosition": "e.g. lowered slightly forward toward left",
      "eyeDirection": "gaze toward viewer-left / camera / down-right",
      "tailDirection": "trailing on right / tucked / n/a",
      "limbPositions": ["front-left leg stepped forward", "front-right leg supporting weight", "rear legs trailing toward right"],
      "walkingOrMovementDirection": "walking toward left / stationary facing right / etc.",
      "poseSummary": "concise exact summary of head, body, weight, and limb placement",
      "strictNoFlipRule": "NEVER mirror, horizontally flip, vertically flip, rotate, or re-center the subject."
    },
    "objects": [
      {
        "id": "object_1",
        "name": "Human-readable object name",
        "objectType": "character|robot|animal|product|button|tablet|book|badge|icon|panel|background",
        "description": "exact appearance, facing direction, pose/orientation, UI contents, details",
        "position": { "x": 50, "y": 50, "width": 30, "height": 40 },
        "rotation": 0,
        "layer": "foreground|middle-ground|background",
        "confidence": 0.95,
        "appearance": "coat/clothing/materials/expressions/icons",
        "color": "primary object colors",
        "relationships": ["adjacent/overlapping relationships to nearby objects"],
        "importance": "critical|high|supporting"
      }
    ],
    "characterIdentities": [
      {
        "id": "char_1",
        "name": "Subject / Character Name",
        "kind": "human|robot|creature|object",
        "position": { "x": 45, "y": 45, "width": 22, "height": 50 },
        "primaryColors": ["#HEX1", "#HEX2"],
        "preserveNotes": "key visual identity and orientation lock notes"
      }
    ],
    "logicalRegions": [
      {
        "id": "reg_header",
        "regionType": "header_title|left_features|main_character|right_interface|background|bottom_branding|decorative_objects",
        "label": "Human-readable region label",
        "bounds": { "x": 0, "y": 0, "width": 100, "height": 22 },
        "description": "What occupies this region",
        "dominantColors": ["#HEX1", "#HEX2"],
        "objectIds": ["object_1"],
        "textContents": ["Exact text inside region"]
      }
    ],
    "textElements": [
      {
        "content": "EXACT verbatim spelling, capitalization, punctuation",
        "style": "sans-serif|serif|handwritten|monospace",
        "fontCategory": "geometric sans-serif|display sans|serif|monospace",
        "fontFamily": "closest identifiable font family, e.g. Cinzel Serif or Plus Jakarta Sans",
        "fontSizePct": 5.5,
        "fontWeight": "bold|semibold|regular",
        "color": "#FFFFFF",
        "alignment": "left|center|right",
        "letterSpacing": "normal|wide|tight",
        "lineSpacing": "normal|tight|relaxed",
        "outline": "none or stroke color/width",
        "shadow": "drop shadow description",
        "glow": "outer glow color if present",
        "effects": "combined visual text effects",
        "rotation": 0,
        "position": { "x": 25, "y": 15, "width": 35, "height": 10 }
      }
    ],
    "colorPalette": [
      { "hex": "#0A1026", "rgb": "rgb(10, 16, 38)", "hsv": "hsv(227°, 74%, 15%)", "name": "Color Name", "role": "background|primary|accent|glow|text|border|shadow", "region": "Exact visual region where this color appears", "sharePct": 40 }
    ],
    "lighting": ["light direction, shadow angles, glow colors, rim highlights"],
    "effects": ["blur, depth of field, glow, reflections"],
    "relationships": ["distances and alignment constraints between objects and UI cards"],
    "negativeConstraints": ["specific layout shifts, horizontal mirroring/flipping, or text alterations to forbid"],
    "uncertainties": ["any illegible micro-text, uncertain font match, or occluded region"]
  },
  "layers": {
    "subjectAndAction": "Every person/character/object identity, pose, clothing, expression, and UI content",
    "compositionAndFraming": "Global layout, coordinates, margins, spacing, and hierarchy",
    "lightingAndAtmosphere": "Lighting direction, shadows, glow, highlights, and depth of field",
    "colorPaletteSummary": "Dominant colors, gradients, transition points, and regional color distribution",
    "colorSwatches": [{ "hex": "#000000", "rgb": "rgb(0, 0, 0)", "hsv": "hsv(0°, 0%, 0%)", "name": "Color Name" }],
    "materialsAndTextures": "Surface finishes, materials, sharpness, and micro-textures",
    "cameraAndOptics": "Perspective, camera angle, framing, and depth of field",
    "styleAndMedium": "Exact rendering medium, UI style, and visual fidelity"
  },
  "title": "3 to 6 word descriptive title",
  "masterPrompt": "Complete ${reconstructionMode === 'precision' ? 'concise high-signal' : 'reference-locked'} reconstruction prompt formatted for ${safeTargetModel}",
  "negativePrompt": "Comma-separated drift constraints to forbid",
  "suggestedAspectRatio": "${aspectRatio || '16:9'}",
  "keywords": ["6 to 10 factual visual descriptors"]
}`;

  return { systemInstruction, userPrompt };
}

function detectImageMimeFromBuffer(buf: Buffer, declaredMime?: string): string | null {
  if (buf.length < 12) return null;
  if (buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) return 'image/png';
  if (buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) return 'image/jpeg';
  if (
    buf.subarray(0, 4).toString('ascii') === 'RIFF' &&
    buf.subarray(8, 12).toString('ascii') === 'WEBP'
  ) {
    return 'image/webp';
  }
  const headAscii = buf.subarray(0, 6).toString('ascii');
  if (headAscii === 'GIF87a' || headAscii === 'GIF89a') return 'image/gif';

  // Reject HTML / XML / text masquerading as an image
  const trimmedHead = buf.subarray(0, 64).toString('utf-8').trimStart().toLowerCase();
  if (trimmedHead.startsWith('<html') || trimmedHead.startsWith('<!doctype') || trimmedHead.startsWith('<svg')) {
    return null;
  }

  const normalized = (declaredMime || '').trim().toLowerCase().split(';')[0];
  if (normalized === 'image/jpg') return 'image/jpeg';
  if (['image/png', 'image/jpeg', 'image/webp', 'image/gif'].includes(normalized)) {
    return normalized;
  }
  return null;
}

type ParsedAnalyzeInput =
  | {
      ok: true;
      imageBase64: string;
      safeMime: string;
      safeTargetModel: string;
      safeGranularity: string;
      safeMode: 'reference' | 'precision';
      safeVisionModel?: string;
      safeFocusNotes: string;
      aspectRatio?: string;
      imageWidth?: number;
      imageHeight?: number;
      spatialColorMap?: Record<string, unknown>;
      forceRefresh: boolean;
      imageHash: string;
      cacheKey: string;
    }
  | {
      ok: false;
      status: number;
      code: string;
      message: string;
    };

function parseAndValidateAnalyzeRequest(body: Record<string, unknown>): ParsedAnalyzeInput {
  const rawInput =
    typeof body.imageBase64 === 'string' && body.imageBase64.trim()
      ? body.imageBase64
      : typeof body.imageDataUrl === 'string' && body.imageDataUrl.trim()
        ? body.imageDataUrl
        : '';

  if (!rawInput) {
    return { ok: false, status: 400, code: 'INVALID_IMAGE', message: 'Missing image data.' };
  }

  const dataUrlMime = rawInput.match(/^data:([^;]+);base64,/i)?.[1];
  const cleanBase64 = rawInput.replace(/^data:[^;]+;base64,/i, '').replace(/\s+/g, '');

  if (!cleanBase64 || !/^[A-Za-z0-9+/=]+$/.test(cleanBase64)) {
    return {
      ok: false,
      status: 400,
      code: 'INVALID_IMAGE',
      message: 'Image data is not valid base64.',
    };
  }

  const estimatedBytes = Math.ceil((cleanBase64.length * 3) / 4);
  if (estimatedBytes > MAX_PAYLOAD_BYTES) {
    return {
      ok: false,
      status: 413,
      code: 'PAYLOAD_TOO_LARGE',
      message: 'Image payload exceeds the 20 MB maximum limit.',
    };
  }

  const decodedBuf = Buffer.from(cleanBase64, 'base64');
  const declaredMime =
    typeof body.mimeType === 'string' ? body.mimeType : dataUrlMime;
  const detectedMime = detectImageMimeFromBuffer(decodedBuf, declaredMime);
  if (!detectedMime) {
    return {
      ok: false,
      status: 400,
      code: 'INVALID_IMAGE',
      message: 'Unrecognized or unsupported image bytes. Please upload a PNG, JPEG, WebP, or GIF image.',
    };
  }

  const safeTargetModel =
    typeof body.targetModel === 'string' && body.targetModel.trim()
      ? body.targetModel.trim()
      : 'General AI Image Generators';
  const safeGranularity =
    body.granularity === 'Balanced Detail' ? 'Balanced Detail' : 'Maximum Micro-Detail (7-Layer)';
  const safeMode: 'reference' | 'precision' =
    body.reconstructionMode === 'precision' ? 'precision' : 'reference';
  const safeVisionModel =
    typeof body.visionModel === 'string' && body.visionModel.trim() && body.visionModel.trim() !== 'auto'
      ? body.visionModel.trim()
      : undefined;
  const safeFocusNotes =
    typeof body.focusNotes === 'string' && body.focusNotes.trim()
      ? `Additional constraints: ${body.focusNotes.trim()}`
      : '';

  const effectiveModelLabel = resolveActiveVisionModel(safeVisionModel).model;
  const imageHash = createHash('sha256').update(cleanBase64).digest('hex');
  const cacheKey = `${imageHash}:${effectiveModelLabel}:${safeTargetModel}:${safeGranularity}:${safeMode}:${safeFocusNotes}`;

  return {
    ok: true,
    imageBase64: cleanBase64,
    safeMime: detectedMime,
    safeTargetModel,
    safeGranularity,
    safeMode,
    safeVisionModel,
    safeFocusNotes,
    aspectRatio: typeof body.aspectRatio === 'string' ? body.aspectRatio : undefined,
    imageWidth: typeof body.imageWidth === 'number' ? body.imageWidth : undefined,
    imageHeight: typeof body.imageHeight === 'number' ? body.imageHeight : undefined,
    spatialColorMap:
      body.spatialColorMap && typeof body.spatialColorMap === 'object'
        ? (body.spatialColorMap as Record<string, unknown>)
        : undefined,
    forceRefresh: Boolean(body.forceRefresh),
    imageHash,
    cacheKey,
  };
}

async function isSafePublicUrl(targetUrl: string): Promise<boolean> {
  try {
    const parsed = new NodeURL(targetUrl);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return false;
    }
    const hostname = parsed.hostname.toLowerCase();
    if (
      hostname === 'localhost' ||
      hostname === '127.0.0.1' ||
      hostname === '0.0.0.0' ||
      hostname === '[::1]' ||
      hostname === '::1' ||
      hostname.endsWith('.local') ||
      hostname.endsWith('.internal')
    ) {
      return false;
    }

    const lookup = await dnsLookupAsync(hostname).catch(() => null);
    if (!lookup || !lookup.address) return false;
    const ip = lookup.address.toLowerCase();

    const checkIpv4Private = (v4: string) => {
      if (
        v4.startsWith('10.') ||
        v4.startsWith('192.168.') ||
        v4.startsWith('127.') ||
        v4.startsWith('169.254.') ||
        v4.startsWith('0.') ||
        v4.startsWith('100.64.')
      ) {
        return true;
      }
      if (v4.startsWith('172.')) {
        const second = parseInt(v4.split('.')[1], 10);
        return second >= 16 && second <= 31;
      }
      return false;
    };

    if (ip.includes(':')) {
      if (ip === '::1' || ip === '::' || ip.startsWith('fe80:') || ip.startsWith('fc') || ip.startsWith('fd')) {
        return false;
      }
      if (ip.startsWith('::ffff:')) {
        const mappedV4 = ip.slice(7);
        if (checkIpv4Private(mappedV4)) return false;
      }
      return true;
    }

    return !checkIpv4Private(ip);
  } catch {
    return false;
  }
}

async function fetchAndValidateImageFromUrl(rawUrl: string): Promise<
  | {
      ok: true;
      base64: string;
      mimeType: string;
      sizeBytes: number;
      sourceUrl: string;
      fileName: string;
    }
  | {
      ok: false;
      status: number;
      code: string;
      message: string;
    }
> {
  if (/instagram\.com|instagr\.am/i.test(rawUrl)) {
    return {
      ok: false,
      status: 400,
      code: 'RESTRICTED_URL',
      message:
        'Instagram restricted access to this image. Please upload the original image or provide a direct public image URL.',
    };
  }

  const safe = await isSafePublicUrl(rawUrl);
  if (!safe) {
    return {
      ok: false,
      status: 400,
      code: 'INVALID_URL',
      message: 'Provided URL is invalid, unreachable, or blocked by server security policy.',
    };
  }

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 15_000);

  try {
    const response = await fetch(rawUrl, {
      headers: {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) PromptVisionBot/1.0',
        Accept: 'image/avif,image/webp,image/apng,image/*,*/*;q=0.8',
      },
      signal: controller.signal,
      redirect: 'follow',
    });

    if (!response.ok) {
      const errStatus = response.status;
      const msg =
        errStatus === 403 || errStatus === 401
          ? 'Website blocked the image request (HTTP 403/401 Forbidden).'
          : errStatus === 404
            ? 'Image or webpage not found at the provided URL (HTTP 404).'
            : `Failed to fetch URL (HTTP ${errStatus} ${response.statusText}).`;
      return { ok: false, status: 400, code: 'URL_FETCH_FAILED', message: msg };
    }

    const contentType = (response.headers.get('content-type') || '').toLowerCase();
    const buf = Buffer.from(await response.arrayBuffer());

    if (buf.length > MAX_PAYLOAD_BYTES) {
      return {
        ok: false,
        status: 413,
        code: 'PAYLOAD_TOO_LARGE',
        message: 'Fetched image exceeds 20 MB size limit.',
      };
    }

    let finalBuffer = buf;
    let declaredMime = contentType;
    let resolvedUrl = rawUrl;

    if (contentType.includes('text/html') || contentType.includes('application/xhtml+xml')) {
      const htmlText = buf.toString('utf-8');
      const ogMatch =
        htmlText.match(/<meta[^>]*property=["']og:image["'][^>]*content=["']([^"']+)["']/i) ||
        htmlText.match(/<meta[^>]*content=["']([^"']+)["'][^>]*property=["']og:image["']/i) ||
        htmlText.match(/<meta[^>]*name=["']twitter:image["'][^>]*content=["']([^"']+)["']/i) ||
        htmlText.match(/<meta[^>]*content=["']([^"']+)["'][^>]*name=["']twitter:image["']/i);

      if (!ogMatch || !ogMatch[1]) {
        return {
          ok: false,
          status: 400,
          code: 'NO_IMAGE_FOUND',
          message: 'Could not locate an OpenGraph (og:image) or Twitter image on the webpage URL.',
        };
      }

      let extractedImageUrl = ogMatch[1].trim();
      if (extractedImageUrl.startsWith('//')) {
        extractedImageUrl = `https:${extractedImageUrl}`;
      } else if (extractedImageUrl.startsWith('/')) {
        const parsedBase = new NodeURL(rawUrl);
        extractedImageUrl = `${parsedBase.protocol}//${parsedBase.host}${extractedImageUrl}`;
      }

      if (!(await isSafePublicUrl(extractedImageUrl))) {
        return {
          ok: false,
          status: 400,
          code: 'INVALID_URL',
          message: 'Extracted webpage image URL failed security checks.',
        };
      }

      const imgRes = await fetch(extractedImageUrl, {
        headers: { 'User-Agent': 'Mozilla/5.0 PromptVisionBot/1.0', Accept: 'image/*' },
        signal: controller.signal,
        redirect: 'follow',
      });
      if (!imgRes.ok) {
        return {
          ok: false,
          status: 400,
          code: 'URL_FETCH_FAILED',
          message: `Could not download extracted image from webpage (HTTP ${imgRes.status}).`,
        };
      }
      declaredMime = (imgRes.headers.get('content-type') || '').toLowerCase();
      finalBuffer = Buffer.from(await imgRes.arrayBuffer());
      resolvedUrl = extractedImageUrl;
    }

    if (finalBuffer.length > MAX_PAYLOAD_BYTES) {
      return {
        ok: false,
        status: 413,
        code: 'PAYLOAD_TOO_LARGE',
        message: 'Fetched image exceeds 20 MB size limit.',
      };
    }

    const detectedMime = detectImageMimeFromBuffer(finalBuffer, declaredMime);
    if (!detectedMime) {
      return {
        ok: false,
        status: 400,
        code: 'INVALID_IMAGE',
        message: 'URL did not return a supported image (PNG, JPEG, WebP, or GIF).',
      };
    }

    const ext = detectedMime.split('/')[1] === 'jpeg' ? 'jpg' : detectedMime.split('/')[1];
    let fileName = `url-image.${ext}`;
    try {
      const pathPart = new NodeURL(resolvedUrl).pathname.split('/').filter(Boolean).pop();
      if (pathPart && /\.(png|jpe?g|webp|gif)$/i.test(pathPart)) {
        fileName = pathPart.slice(0, 80);
      }
    } catch {
      // Keep default filename
    }

    return {
      ok: true,
      base64: finalBuffer.toString('base64'),
      mimeType: detectedMime,
      sizeBytes: finalBuffer.length,
      sourceUrl: rawUrl,
      fileName,
    };
  } catch (err) {
    const isTimeout = err instanceof Error && err.name === 'AbortError';
    return {
      ok: false,
      status: isTimeout ? 504 : 500,
      code: isTimeout ? 'URL_TIMEOUT' : 'URL_FETCH_FAILED',
      message: isTimeout
        ? 'Timed out while fetching image from URL (exceeded 15s).'
        : 'Failed to download image from the provided URL.',
    };
  } finally {
    clearTimeout(timeoutId);
  }
}

async function runFullAnalysisPipeline(
  ai: GoogleGenAI,
  parsed: Extract<ParsedAnalyzeInput, { ok: true }>,
  signal?: AbortSignal
) {
  const { systemInstruction, userPrompt } = buildAnalysisPrompts({
    safeTargetModel: parsed.safeTargetModel,
    safeGranularity: parsed.safeGranularity,
    safeFocusNotes: parsed.safeFocusNotes,
    reconstructionMode: parsed.safeMode,
    aspectRatio: parsed.aspectRatio,
    imageWidth: parsed.imageWidth,
    imageHeight: parsed.imageHeight,
    spatialColorMap: parsed.spatialColorMap,
  });

  const pipelineStartedAt = Date.now();
  const { result, modelUsed } = await runWithModelFallback(
    (modelName) =>
      generateContentAdaptive(ai, {
        model: modelName,
        contents: {
          parts: [
            { inlineData: { mimeType: parsed.safeMime, data: parsed.imageBase64 } },
            { text: userPrompt },
          ],
        },
        config: {
          systemInstruction,
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: 'application/json',
          temperature: 0.15,
          maxOutputTokens: 8192,
        },
      }),
    signal,
    parsed.safeVisionModel
  );

  const rawText = (result.text ?? '').trim();
  if (!rawText) {
    throw new Error('Gemini Vision returned an empty response.');
  }

  let validated = await validateAndRepairAnalysisJson(
    ai,
    rawText,
    modelUsed,
    signal,
    async () => {
      const retryRes = await withRetryAndTimeout(
        () =>
          generateContentAdaptive(ai, {
            model: modelUsed,
            contents: {
              parts: [
                { inlineData: { mimeType: parsed.safeMime, data: parsed.imageBase64 } },
                {
                  text: `${userPrompt}\n\nKeep all string values concise and strictly non-repetitive so the JSON completes cleanly.`,
                },
              ],
            },
            config: {
              systemInstruction,
              thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
              responseMimeType: 'application/json',
              temperature: 0.1,
              maxOutputTokens: 6144,
            },
          }),
        signal
      );
      return (retryRes.text ?? '').trim();
    }
  );

  const remainingMs = REQUEST_TIMEOUT_MS - (Date.now() - pipelineStartedAt);
  if (parsed.safeGranularity === 'Maximum Micro-Detail (7-Layer)' && remainingMs > 20_000) {
    validated = await enrichSpecRegionsIfSparse({
      ai,
      modelUsed,
      safeMime: parsed.safeMime,
      imageBase64: parsed.imageBase64,
      imageWidth: parsed.imageWidth,
      imageHeight: parsed.imageHeight,
      validated,
      signal,
    });
  }

  const normalized = normalizeValidatedPayload(validated, {
    targetModel: parsed.safeTargetModel,
    granularity: parsed.safeGranularity,
    reconstructionMode: parsed.safeMode,
    imageWidth: parsed.imageWidth,
    imageHeight: parsed.imageHeight,
    aspectRatio: parsed.aspectRatio,
    imageHash: parsed.imageHash,
    spatialColorMap: parsed.spatialColorMap,
  });
  setCachedAnalysis(parsed.cacheKey, normalized);
  return { normalized, modelUsed };
}

export function createApiApp() {
  const app = express();
  app.use(express.json({ limit: '40mb' }));

  const buildHealthPayload = async (opts: {
    visionModelParam?: unknown;
    imageModelParam?: unknown;
    forceRefresh?: boolean;
  }) => {
    const apiKey = getApiKey();
    const geminiConfigured = Boolean(apiKey);

    const { model: requestedVision } = resolveActiveVisionModel(opts.visionModelParam);
    const serverImageEnv = getConfiguredServerImageModel();
    const queryImage =
      typeof opts.imageModelParam === 'string' ? opts.imageModelParam.trim() : '';
    const effectiveImageModel =
      queryImage && queryImage !== 'none'
        ? queryImage
        : serverImageEnv || 'none';
    const imgCap = getServerImageModelCapability(effectiveImageModel);
    const imageGenerationConfigured =
      effectiveImageModel !== 'none' &&
      imgCap.supportsImageGeneration &&
      imgCap.supportsImageToImage;

    if (!geminiConfigured) {
      return {
        ok: true,
        backendOnline: true,
        apiKeyConfigured: false,
        geminiConfigured: false,
        visionConnected: false,
        modelAvailable: false,
        visionModel: requestedVision,
        visionError: 'Gemini API key is not configured on the server.',
        statusLabel: 'Server Configuration Missing',
        imageGenerationConfigured,
        imageGenerationAvailable: false,
        imageModel: imgCap.id,
        imageModelSupported: imgCap.supportsImageGeneration && imgCap.supportsImageToImage,
        imageModelSupportsMask: imgCap.supportsMaskEditing,
        imageModelRequiresPaidKey: imgCap.requiresPaidKey,
        quotaStatus: 'invalid_key' as ServerQuotaStatus,
        statusMessage:
          'GEMINI_API_KEY is missing on the server. Add GEMINI_API_KEY in Vercel Settings -> Environment Variables and redeploy.',
        model: requestedVision,
        maxPayloadMb: 20,
        timeoutSeconds: Math.round(REQUEST_TIMEOUT_MS / 1000),
        retryPolicy: '2x exponential backoff (transient errors only)',
      };
    }

    const ai = createAiClient()!;
    const visionCheck = await checkVisionConnectivity(ai, requestedVision, Boolean(opts.forceRefresh));

    let quotaStatus: ServerQuotaStatus = runtimeStatusState.imageQuotaStatus;
    let statusMessage = runtimeStatusState.imageStatusReason || undefined;
    let statusLabel = 'Gemini Connected';

    if (!visionCheck.connected) {
      if (visionCheck.code === 'INVALID_API_KEY' || visionCheck.code === 'PERMISSION_DENIED') {
        quotaStatus = 'invalid_key';
        statusLabel = 'Gemini Authentication Failed';
      } else if (visionCheck.code === 'MODEL_UNAVAILABLE' || visionCheck.code === 'UNSUPPORTED_MODEL') {
        statusLabel = 'Model Unavailable';
      } else if (visionCheck.code === 'QUOTA_EXHAUSTED' || visionCheck.code === 'RATE_LIMITED') {
        quotaStatus = 'exhausted';
        statusLabel = 'API Quota Exceeded';
      } else {
        statusLabel = 'API Key Configured';
      }
      statusMessage = visionCheck.error || 'Vision service is offline.';
    } else if (effectiveImageModel === 'none') {
      quotaStatus = 'unconfigured';
      statusMessage =
        'Gemini Connected. No in-app image generation model configured (Image Generation Offline).';
    } else if (!imgCap.supportsImageGeneration || !imgCap.supportsImageToImage) {
      quotaStatus = 'unsupported_model';
      statusLabel = 'Gemini Connected';
      statusMessage = `Selected model "${imgCap.id}" does not support reference-conditioned image generation.`;
    } else if (quotaStatus === 'unknown' || quotaStatus === 'unconfigured') {
      statusMessage = imgCap.requiresPaidKey
        ? `Gemini Connected. Image generation (${imgCap.id}) requires a billing-enabled key — click "Verify Gemini Connection" in Settings.`
        : 'Gemini Connected. Ready for image generation check.';
    }

    const imageGenerationAvailable =
      geminiConfigured &&
      visionCheck.connected &&
      imageGenerationConfigured &&
      quotaStatus === 'available';

    return {
      ok: true,
      backendOnline: true,
      apiKeyConfigured: true,
      geminiConfigured: true,
      visionConnected: visionCheck.connected,
      modelAvailable: visionCheck.modelAvailable,
      visionModel: requestedVision,
      visionError: visionCheck.error,
      statusLabel,
      imageGenerationConfigured,
      imageGenerationAvailable,
      imageModel: imgCap.id,
      imageModelSupported: imgCap.supportsImageGeneration && imgCap.supportsImageToImage,
      imageModelSupportsMask: imgCap.supportsMaskEditing,
      imageModelRequiresPaidKey: imgCap.requiresPaidKey,
      quotaStatus,
      statusMessage: statusMessage || (visionCheck.connected ? `Gemini Connected (${requestedVision}).` : undefined),
      model: requestedVision,
      maxPayloadMb: 20,
      timeoutSeconds: Math.round(REQUEST_TIMEOUT_MS / 1000),
      retryPolicy: '2x exponential backoff (transient errors only)',
    };
  };

  app.get(['/api/health', '/api/vision-status'], async (req, res) => {
    res.setHeader('Content-Type', 'application/json');
    const forceRefresh = req.query.refresh === '1' || req.query.refresh === 'true';
    const payload = await buildHealthPayload({
      visionModelParam: req.query.visionModel,
      imageModelParam: req.query.imageModel,
      forceRefresh,
    });
    res.json(payload);
  });

  app.post(['/api/test-connection', '/api/vision-status'], async (req, res) => {
    const startTime = Date.now();
    const ai = createAiClient();
    res.setHeader('Content-Type', 'application/json');

    const { model: requestedVision } = resolveActiveVisionModel(req.body?.visionModel);
    const serverImageEnv = getConfiguredServerImageModel();
    const bodyImage =
      typeof req.body?.imageModel === 'string' ? req.body.imageModel.trim() : '';
    const effectiveImageModel =
      bodyImage && bodyImage !== 'none' ? bodyImage : serverImageEnv || 'none';
    const probeImageModel = req.body?.probeImageModel === true && effectiveImageModel !== 'none';
    const imgCap = getServerImageModelCapability(effectiveImageModel);

    if (!ai) {
      runtimeStatusState.imageQuotaStatus = 'invalid_key';
      runtimeStatusState.imageStatusReason = 'Gemini API key is not configured on the server.';
      res.status(503).json({
        success: false,
        backendOnline: true,
        apiKeyConfigured: false,
        connected: false,
        visionConnected: false,
        modelAvailable: false,
        visionModel: requestedVision,
        statusLabel: 'Server Configuration Missing',
        imageGenerationAvailable: false,
        imageModel: imgCap.id,
        imageModelSupported: imgCap.supportsImageGeneration && imgCap.supportsImageToImage,
        quotaStatus: 'invalid_key',
        statusMessage: 'Gemini API key is not configured on the server.',
        error: {
          code: 'API_KEY_MISSING',
          message: 'Gemini API key is not configured on the server.',
          retryable: false,
        },
      });
      return;
    }

    try {
      const { result: response, modelUsed } = await runWithModelFallback(
        (modelName) =>
          generateContentAdaptive(ai, {
            model: modelName,
            contents: 'Reply with OK',
            config: {
              thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            },
          }),
        undefined,
        requestedVision
      );
      const latencyMs = Date.now() - startTime;
      const visionOk = Boolean((response.text ?? '').trim());
      runtimeStatusState.lastCheckedAt = Date.now();

      const keyHash = createHash('sha256').update(getApiKey()).digest('hex').slice(0, 12);
      visionHealthCache.set(`${keyHash}:${requestedVision}`, {
        checkedAt: Date.now(),
        apiKeyHash: keyHash,
        visionConnected: visionOk,
        visionError: visionOk ? null : 'Empty response from vision model.',
      });

      let imageGenerationAvailable = false;
      let quotaStatus: ServerQuotaStatus =
        effectiveImageModel === 'none' ? 'unconfigured' : runtimeStatusState.imageQuotaStatus;
      let statusMessage = '';

      if (effectiveImageModel === 'none') {
        quotaStatus = 'unconfigured';
        statusMessage = 'Gemini Connected. No image generation model configured.';
      } else if (!imgCap.supportsImageGeneration || !imgCap.supportsImageToImage) {
        quotaStatus = 'unsupported_model';
        statusMessage = `Selected model "${imgCap.id}" does not support image-to-image generation.`;
      } else if (probeImageModel) {
        try {
          const probe = await ai.interactions.create({
            model: imgCap.id,
            input: 'A single 1px solid navy square icon.',
            response_format: { type: 'image', aspect_ratio: '1:1' },
            store: false,
          });
          const hasImg = Boolean(
            probe.output_image?.data ||
              probe.steps?.some(
                (s) => s.type === 'model_output' && s.content?.some((b) => b.type === 'image' && b.data)
              )
          );
          if (hasImg) {
            imageGenerationAvailable = true;
            quotaStatus = 'available';
            statusMessage = `Image generation verified on ${imgCap.id}.`;
          } else {
            quotaStatus = 'unknown';
            statusMessage = `${imgCap.id} responded without image bytes.`;
          }
        } catch (imgErr) {
          const classifiedImg = classifyGeminiError(imgErr);
          quotaStatus = classifiedImg.quotaStatus || 'exhausted';
          statusMessage = classifiedImg.message;
        }
        runtimeStatusState.imageQuotaStatus = quotaStatus;
        runtimeStatusState.imageStatusReason = statusMessage;
      } else {
        imageGenerationAvailable = quotaStatus === 'available';
        statusMessage = runtimeStatusState.imageStatusReason || `Gemini Connected (${modelUsed}).`;
      }

      res.json({
        success: true,
        backendOnline: true,
        apiKeyConfigured: true,
        connected: visionOk,
        visionConnected: visionOk,
        modelAvailable: visionOk,
        visionModel: modelUsed,
        statusLabel: visionOk ? 'Gemini Connected' : 'API Key Configured',
        imageGenerationAvailable,
        imageModel: imgCap.id,
        imageModelSupported: imgCap.supportsImageGeneration && imgCap.supportsImageToImage,
        quotaStatus,
        statusMessage,
        model: modelUsed,
        latencyMs,
      });
    } catch (error) {
      const classified = classifyGeminiError(error);
      const modelAvailable =
        classified.code !== 'MODEL_UNAVAILABLE' &&
        classified.code !== 'UNSUPPORTED_MODEL' &&
        classified.code !== 'INVALID_API_KEY' &&
        classified.code !== 'PERMISSION_DENIED';
      const statusLabel =
        classified.code === 'INVALID_API_KEY' || classified.code === 'PERMISSION_DENIED'
          ? 'Gemini Authentication Failed'
          : classified.code === 'MODEL_UNAVAILABLE' || classified.code === 'UNSUPPORTED_MODEL'
            ? 'Model Unavailable'
            : classified.code === 'QUOTA_EXHAUSTED' || classified.code === 'RATE_LIMITED'
              ? 'API Quota Exceeded'
              : 'API Key Configured';

      const keyHash = createHash('sha256').update(getApiKey()).digest('hex').slice(0, 12);
      visionHealthCache.set(`${keyHash}:${requestedVision}`, {
        checkedAt: Date.now(),
        apiKeyHash: keyHash,
        visionConnected: false,
        visionError: classified.message,
        errorCode: classified.code,
      });

      if (classified.quotaStatus) {
        runtimeStatusState.imageQuotaStatus = classified.quotaStatus;
        runtimeStatusState.imageStatusReason = classified.message;
      }
      res.status(classified.status).json({
        success: false,
        backendOnline: true,
        apiKeyConfigured: true,
        connected: false,
        visionConnected: false,
        modelAvailable,
        visionModel: requestedVision,
        statusLabel,
        imageGenerationAvailable: false,
        imageModel: imgCap.id,
        imageModelSupported: imgCap.supportsImageGeneration && imgCap.supportsImageToImage,
        quotaStatus: classified.quotaStatus || 'invalid_key',
        statusMessage: classified.message,
        error: {
          code: classified.code,
          message: classified.message,
          retryable: classified.retryable,
        },
      });
    }
  });

  // Shared handler for POST /api/analyze and POST /api/analyze-image
  const handleAnalyzeJson = async (req: Request, res: Response) => {
    const startTime = Date.now();
    res.setHeader('Content-Type', 'application/json');

    const ai = createAiClient();
    if (!ai) {
      res.status(503).json({
        success: false,
        error: {
          code: 'API_KEY_MISSING',
          message: 'Gemini API key is not configured on the server.',
          retryable: false,
        },
      });
      return;
    }

    const parsed = parseAndValidateAnalyzeRequest((req.body ?? {}) as Record<string, unknown>);
    if (!parsed.ok) {
      res.status(parsed.status).json({
        success: false,
        error: { code: parsed.code, message: parsed.message, retryable: false },
      });
      return;
    }

    if (!parsed.forceRefresh) {
      const cached = getCachedAnalysis(parsed.cacheKey);
      if (cached) {
        res.json({
          success: true,
          message: 'Image analyzed successfully',
          timings: { geminiMs: 0, totalMs: Date.now() - startTime },
          data: { ...cached, cached: true },
          prompt: cached.masterPrompt,
          negativePrompt: cached.negativePrompt,
        });
        return;
      }
    }

    const abortController = new AbortController();
    res.on('close', () => {
      if (!res.writableFinished) {
        abortController.abort();
      }
    });

    try {
      const geminiStart = Date.now();
      let pending = !parsed.forceRefresh ? inFlightAnalyses.get(parsed.cacheKey) : undefined;
      if (!pending) {
        pending = (async () => {
          const { normalized } = await runFullAnalysisPipeline(
            ai,
            parsed,
            abortController.signal
          );
          return normalized;
        })();

        inFlightAnalyses.set(parsed.cacheKey, pending);
        pending
          .finally(() => {
            if (inFlightAnalyses.get(parsed.cacheKey) === pending) {
              inFlightAnalyses.delete(parsed.cacheKey);
            }
          })
          .catch(() => {});
      }

      const normalized = await pending;
      const geminiMs = Date.now() - geminiStart;
      const totalMs = Date.now() - startTime;

      res.json({
        success: true,
        message: 'Image analyzed successfully',
        timings: { geminiMs, totalMs },
        data: normalized,
        prompt: normalized.masterPrompt,
        negativePrompt: normalized.negativePrompt,
      });
    } catch (error) {
      if (abortController.signal.aborted) {
        return;
      }
      const classified = classifyGeminiError(error);
      res.status(classified.status).json({
        success: false,
        error: {
          code: classified.code,
          message: classified.message,
          retryable: classified.retryable,
        },
      });
    }
  };

  app.post('/api/analyze', handleAnalyzeJson);
  app.post('/api/analyze-image', handleAnalyzeJson);

  // Progressive NDJSON streaming endpoint
  app.post('/api/analyze-stream', async (req, res) => {
    const startTime = Date.now();
    const ai = createAiClient();
    if (!ai) {
      res.status(503).json({
        success: false,
        error: {
          code: 'API_KEY_MISSING',
          message: 'Gemini API key is not configured on the server.',
          retryable: false,
        },
      });
      return;
    }

    const parsed = parseAndValidateAnalyzeRequest((req.body ?? {}) as Record<string, unknown>);
    if (!parsed.ok) {
      res.status(parsed.status).json({
        success: false,
        error: { code: parsed.code, message: parsed.message, retryable: false },
      });
      return;
    }

    res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders?.();

    const writeEvent = (payload: Record<string, unknown>) => {
      if (!res.writableEnded) {
        res.write(`${JSON.stringify(payload)}\n`);
      }
    };

    if (!parsed.forceRefresh) {
      const cached = getCachedAnalysis(parsed.cacheKey);
      if (cached) {
        writeEvent({ type: 'stage', stage: 'specification' });
        writeEvent({
          type: 'complete',
          timings: { geminiMs: 0, totalMs: Date.now() - startTime },
          data: { ...cached, cached: true },
        });
        res.end();
        return;
      }
    }

    const abortController = new AbortController();
    res.on('close', () => {
      if (!res.writableFinished) {
        abortController.abort();
      }
    });

    const { systemInstruction, userPrompt } = buildAnalysisPrompts({
      safeTargetModel: parsed.safeTargetModel,
      safeGranularity: parsed.safeGranularity,
      safeFocusNotes: parsed.safeFocusNotes,
      reconstructionMode: parsed.safeMode,
      aspectRatio: parsed.aspectRatio,
      imageWidth: parsed.imageWidth,
      imageHeight: parsed.imageHeight,
      spatialColorMap: parsed.spatialColorMap,
    });

    writeEvent({ type: 'stage', stage: 'structure' });
    const emittedStages = new Set<string>(['structure']);

    try {
      const geminiStart = Date.now();
      const { result: fullText, modelUsed } = await runWithModelFallback(
        async (modelName) => {
          const stream = await generateContentStreamAdaptive(ai, {
            model: modelName,
            contents: {
              parts: [
                { inlineData: { mimeType: parsed.safeMime, data: parsed.imageBase64 } },
                { text: userPrompt },
              ],
            },
            config: {
              systemInstruction,
              thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
              responseMimeType: 'application/json',
              temperature: 0.15,
              maxOutputTokens: 8192,
            },
          });

          let buffer = '';
          const checkStage = (marker: string, stageName: string) => {
            if (!emittedStages.has(stageName) && buffer.includes(marker)) {
              emittedStages.add(stageName);
              writeEvent({ type: 'stage', stage: stageName });
            }
          };

          for await (const chunk of stream) {
            if (abortController.signal.aborted) {
              throw new Error('Request cancelled.');
            }
            const delta = chunk.text ?? '';
            if (delta) {
              buffer += delta;
              if (buffer.length > 78_000) {
                throw new Error('Model stream exceeded safe JSON size due to repetition.');
              }
              checkStage('"textElements"', 'text_colors');
              checkStage('"colorPalette"', 'text_colors');
              checkStage('"objects"', 'coordinates');
              checkStage('"layers"', 'specification');
              checkStage('"masterPrompt"', 'prompting');
            }
          }
          if (!buffer.trim()) {
            throw new Error('Gemini Vision returned an empty response.');
          }
          return buffer;
        },
        abortController.signal,
        parsed.safeVisionModel
      );

      if (abortController.signal.aborted) {
        return;
      }

      if (!emittedStages.has('specification')) {
        emittedStages.add('specification');
        writeEvent({ type: 'stage', stage: 'specification' });
      }

      let validated = await validateAndRepairAnalysisJson(
        ai,
        fullText,
        modelUsed,
        abortController.signal,
        async () => {
          const retryRes = await withRetryAndTimeout(
            () =>
              generateContentAdaptive(ai, {
                model: modelUsed,
                contents: {
                  parts: [
                    { inlineData: { mimeType: parsed.safeMime, data: parsed.imageBase64 } },
                    {
                      text: `${userPrompt}\n\nKeep all string values concise and strictly non-repetitive so the JSON completes cleanly.`,
                    },
                  ],
                },
                config: {
                  systemInstruction,
                  thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
                  responseMimeType: 'application/json',
                  temperature: 0.1,
                  maxOutputTokens: 6144,
                },
              }),
            abortController.signal
          );
          return (retryRes.text ?? '').trim();
        }
      );

      const remainingMs = REQUEST_TIMEOUT_MS - (Date.now() - startTime);
      if (parsed.safeGranularity === 'Maximum Micro-Detail (7-Layer)' && remainingMs > 20_000) {
        validated = await enrichSpecRegionsIfSparse({
          ai,
          modelUsed,
          safeMime: parsed.safeMime,
          imageBase64: parsed.imageBase64,
          imageWidth: parsed.imageWidth,
          imageHeight: parsed.imageHeight,
          validated,
          signal: abortController.signal,
        });
      }

      const normalized = normalizeValidatedPayload(validated, {
        targetModel: parsed.safeTargetModel,
        granularity: parsed.safeGranularity,
        reconstructionMode: parsed.safeMode,
        imageWidth: parsed.imageWidth,
        imageHeight: parsed.imageHeight,
        aspectRatio: parsed.aspectRatio,
        imageHash: parsed.imageHash,
        spatialColorMap: parsed.spatialColorMap,
      });
      setCachedAnalysis(parsed.cacheKey, normalized);

      const geminiMs = Date.now() - geminiStart;
      const totalMs = Date.now() - startTime;
      console.log(`[PromptVision] Streamed ${modelUsed} analysis in ${totalMs}ms`);

      writeEvent({
        type: 'complete',
        message: 'Image analyzed successfully',
        prompt: normalized.masterPrompt,
        timings: { geminiMs, totalMs },
        data: normalized,
      });
      res.end();
    } catch (error) {
      if (abortController.signal.aborted) {
        return;
      }
      const classified = classifyGeminiError(error);
      writeEvent({
        type: 'error',
        error: {
          code: classified.code,
          message: classified.message,
          retryable: classified.retryable,
        },
      });
      res.end();
    }
  });

  // Fetch remote image URL (or webpage og:image) securely on server
  app.post('/api/fetch-image-url', async (req, res) => {
    res.setHeader('Content-Type', 'application/json');
    const rawUrl = (req.body?.url || req.body?.imageUrl || '').toString().trim();
    if (!rawUrl) {
      res.status(400).json({
        success: false,
        error: { code: 'INVALID_URL', message: 'Image URL is required.', retryable: false },
      });
      return;
    }

    const fetched = await fetchAndValidateImageFromUrl(rawUrl);
    if (!fetched.ok) {
      res.status(fetched.status).json({
        success: false,
        error: { code: fetched.code, message: fetched.message, retryable: false },
      });
      return;
    }

    res.json({
      success: true,
      data: {
        base64: fetched.base64,
        mimeType: fetched.mimeType,
        sizeBytes: fetched.sizeBytes,
        sourceUrl: fetched.sourceUrl,
        fileName: fetched.fileName,
      },
    });
  });

  // Fetch URL + analyze directly with Gemini Vision
  app.post(['/api/analyze-url', '/api/url-to-prompt', '/api/analyze-image-url'], async (req, res) => {
    const startTime = Date.now();
    res.setHeader('Content-Type', 'application/json');

    const ai = createAiClient();
    if (!ai) {
      res.status(503).json({
        success: false,
        error: {
          code: 'API_KEY_MISSING',
          message: 'Gemini API key is not configured on the server.',
          retryable: false,
        },
      });
      return;
    }

    const rawUrl = (req.body?.imageUrl || req.body?.url || '').toString().trim();
    if (!rawUrl) {
      res.status(400).json({
        success: false,
        error: { code: 'INVALID_URL', message: 'Image URL is required.', retryable: false },
      });
      return;
    }

    const fetched = await fetchAndValidateImageFromUrl(rawUrl);
    if (!fetched.ok) {
      res.status(fetched.status).json({
        success: false,
        error: { code: fetched.code, message: fetched.message, retryable: false },
      });
      return;
    }

    const parsed = parseAndValidateAnalyzeRequest({
      ...(req.body ?? {}),
      imageBase64: fetched.base64,
      mimeType: fetched.mimeType,
    });

    if (!parsed.ok) {
      res.status(parsed.status).json({
        success: false,
        error: { code: parsed.code, message: parsed.message, retryable: false },
      });
      return;
    }

    const abortController = new AbortController();
    res.on('close', () => {
      if (!res.writableFinished) {
        abortController.abort();
      }
    });

    try {
      const geminiStart = Date.now();
      const { normalized } = await runFullAnalysisPipeline(
        ai,
        parsed,
        abortController.signal
      );

      res.json({
        success: true,
        message: 'Image analyzed successfully',
        timings: {
          geminiMs: Date.now() - geminiStart,
          totalMs: Date.now() - startTime,
        },
        prompt: normalized.masterPrompt,
        negativePrompt: normalized.negativePrompt,
        image: {
          base64: fetched.base64,
          mimeType: fetched.mimeType,
          sizeBytes: fetched.sizeBytes,
          fileName: fetched.fileName,
          sourceUrl: fetched.sourceUrl,
        },
        data: normalized,
        analysisResult: normalized,
      });
    } catch (error) {
      if (abortController.signal.aborted) return;
      const classified = classifyGeminiError(error);
      res.status(classified.status).json({
        success: false,
        error: {
          code: classified.code,
          message: classified.message,
          retryable: classified.retryable,
        },
      });
    }
  });

  // Reference-Conditioned Image Reconstruction Endpoint
  app.post('/api/reconstruct', async (req, res) => {
    res.setHeader('Content-Type', 'application/json');
    const ai = createAiClient();
    if (!ai) {
      runtimeStatusState.imageQuotaStatus = 'invalid_key';
      runtimeStatusState.imageStatusReason = 'GEMINI_API_KEY is not configured on the server.';
      res.status(503).json({
        success: false,
        error: {
          code: 'API_AUTH_FAILED',
          message: 'API authentication failed: GEMINI_API_KEY is not configured on the server.',
          retryable: false,
        },
      });
      return;
    }

    const {
      imageBase64,
      mimeType,
      prompt,
      aspectRatio,
      originalWidth,
      originalHeight,
      imageModel,
      referenceStrength,
      transformationStrength,
      currentReconstructedBase64,
      currentReconstructedMimeType,
      maskBase64,
      referenceCrops,
      targetImageSize,
    } = req.body ?? {};

    const serverImageEnv = getConfiguredServerImageModel();
    const requestedImageModel =
      typeof imageModel === 'string' && imageModel.trim() && imageModel.trim() !== 'none'
        ? imageModel.trim()
        : serverImageEnv || 'none';
    const modelCap = getServerImageModelCapability(requestedImageModel);
    if (!modelCap.supportsImageGeneration || !modelCap.supportsImageToImage) {
      runtimeStatusState.imageQuotaStatus =
        requestedImageModel === 'none' ? 'unconfigured' : 'unsupported_model';
      runtimeStatusState.imageStatusReason =
        requestedImageModel === 'none'
          ? 'No image generation model configured.'
          : `Model "${modelCap.id}" does not support image-to-image generation.`;
      res.status(400).json({
        success: false,
        error: {
          code: 'UNSUPPORTED_IMAGE_MODEL',
          message:
            requestedImageModel === 'none'
              ? 'Image generation is currently offline/unconfigured. Select a supported image model in Settings (or configure GEMINI_IMAGE_MODEL) or use the downloadable Prompt + Reference Package externally.'
              : `Selected model "${modelCap.id}" does not support reference-locked image-to-image generation. Select a supported image model in Settings or use the downloadable Prompt + Reference Package externally.`,
          retryable: false,
        },
      });
      return;
    }

    if (!imageBase64 || typeof imageBase64 !== 'string' || !imageBase64.trim()) {
      res.status(400).json({
        success: false,
        error: {
          code: 'REFERENCE_IMAGE_MISSING',
          message: 'Reference image missing. Original uploaded image bytes are required for image-to-image generation.',
          retryable: false,
        },
      });
      return;
    }

    const rawMime = typeof mimeType === 'string' ? mimeType.trim().toLowerCase() : '';
    const safeMime = rawMime === 'image/jpg' ? 'image/jpeg' : rawMime;
    const supportedMimeTypes = ['image/png', 'image/jpeg', 'image/webp'];
    if (!supportedMimeTypes.includes(safeMime)) {
      res.status(400).json({
        success: false,
        error: {
          code: 'UNSUPPORTED_IMAGE_FORMAT',
          message: `Unsupported image format "${mimeType || 'unknown'}". Supported formats are PNG, JPEG, and WebP.`,
          retryable: false,
        },
      });
      return;
    }

    const cleanBase64 = imageBase64.replace(/^data:[^;]+;base64,/i, '').replace(/\s+/g, '');
    if (!cleanBase64 || !/^[A-Za-z0-9+/=]+$/.test(cleanBase64)) {
      res.status(400).json({
        success: false,
        error: {
          code: 'CORRUPTED_IMAGE_DATA',
          message: 'Reference image data is not valid base64.',
          retryable: false,
        },
      });
      return;
    }

    const decodedBuf = Buffer.from(cleanBase64, 'base64');
    if (decodedBuf.length < 16) {
      res.status(400).json({
        success: false,
        error: {
          code: 'CORRUPTED_IMAGE_DATA',
          message: 'Reference image binary payload is empty or truncated.',
          retryable: false,
        },
      });
      return;
    }
    if (decodedBuf.length > MAX_PAYLOAD_BYTES) {
      res.status(413).json({
        success: false,
        error: {
          code: 'PAYLOAD_TOO_LARGE',
          message: 'Reference image exceeds the 20 MB maximum limit.',
          retryable: false,
        },
      });
      return;
    }

    const detectedMagic = detectImageMimeFromBuffer(decodedBuf, safeMime);
    if (!detectedMagic) {
      res.status(400).json({
        success: false,
        error: {
          code: 'CORRUPTED_IMAGE_DATA',
          message: 'Reference image bytes are unreadable or do not match PNG, JPEG, or WebP headers.',
          retryable: false,
        },
      });
      return;
    }

    const parsedW = Number(originalWidth);
    const parsedH = Number(originalHeight);
    if (
      !Number.isFinite(parsedW) ||
      !Number.isFinite(parsedH) ||
      parsedW <= 0 ||
      parsedH <= 0
    ) {
      res.status(400).json({
        success: false,
        error: {
          code: 'INVALID_IMAGE_DIMENSIONS',
          message: 'Reference image dimensions must be positive width and height values (> 0).',
          retryable: false,
        },
      });
      return;
    }

    if (typeof prompt !== 'string' || !prompt.trim()) {
      res.status(400).json({
        success: false,
        error: {
          code: 'EMPTY_PROMPT',
          message: 'Reconstruction prompt is empty. Analyze the image or enter a reconstruction prompt before generating.',
          retryable: false,
        },
      });
      return;
    }

    const refPct = typeof referenceStrength === 'number' ? referenceStrength : 95;
    const transPct = typeof transformationStrength === 'number' ? transformationStrength : 5;
    const supportedAspects: Array<[string, number]> = [
      ['1:1', 1],
      ['2:3', 2 / 3],
      ['3:2', 3 / 2],
      ['3:4', 3 / 4],
      ['4:3', 4 / 3],
      ['4:5', 4 / 5],
      ['5:4', 5 / 4],
      ['9:16', 9 / 16],
      ['16:9', 16 / 9],
      ['21:9', 21 / 9],
    ];
    let safeAr = supportedAspects.some(([label]) => label === String(aspectRatio))
      ? String(aspectRatio)
      : '16:9';
    if (!supportedAspects.some(([label]) => label === String(aspectRatio))) {
      const ratio = parsedW / parsedH;
      let bestDiff = Infinity;
      for (const [label, val] of supportedAspects) {
        const diff = Math.abs(ratio - val);
        if (diff < bestDiff) {
          bestDiff = diff;
          safeAr = label;
        }
      }
    }

    const verifiedCrops: Array<{
      label: string;
      category: string;
      base64: string;
      mimeType: string;
    }> = [];
    if (Array.isArray(referenceCrops)) {
      for (const rawCrop of referenceCrops.slice(0, 4)) {
        if (!rawCrop || typeof rawCrop !== 'object') continue;
        const c = rawCrop as Record<string, unknown>;
        const cBase64 =
          typeof c.base64 === 'string'
            ? c.base64.replace(/^data:[^;]+;base64,/i, '').replace(/\s+/g, '')
            : '';
        const cMimeRaw = typeof c.mimeType === 'string' ? c.mimeType.trim().toLowerCase() : 'image/png';
        const cMime = supportedMimeTypes.includes(cMimeRaw) ? cMimeRaw : 'image/png';
        if (cBase64.length > 24 && /^[A-Za-z0-9+/=]+$/.test(cBase64)) {
          verifiedCrops.push({
            label: typeof c.label === 'string' && c.label.trim() ? c.label.trim() : 'Reference Crop',
            category: typeof c.category === 'string' ? c.category : 'region',
            base64: cBase64,
            mimeType: cMime,
          });
        }
      }
    }

    const hasMaskCorrection =
      typeof currentReconstructedBase64 === 'string' &&
      currentReconstructedBase64.trim().length > 0 &&
      typeof maskBase64 === 'string' &&
      maskBase64.trim().length > 0;

    const cropNotes =
      verifiedCrops.length > 0
        ? `Attached cropped reference regions (${verifiedCrops.length}): ${verifiedCrops
            .map((c, idx) => `Crop ${idx + 1}: ${c.label}`)
            .join(', ')}. Match faces, character anatomy, logos, UI layout, and text from these cropped regions identically.`
        : '';

    const editInstruction = [
      REFERENCE_LOCK_DIRECTIVE,
      `MANDATORY ORIENTATION & POSE LOCK: Preserve the exact left-vs-right facing direction, head side, body extension direction, limb/leg positions, eye gaze, and camera angle from Image 1 (${parsedW}x${parsedH} px, ${safeAr}). NEVER mirror, horizontally flip, vertically invert, rotate, or re-center the subject. Preservation weight: ${refPct}% reference lock, ${transPct}% maximum allowable transformation.`,
      hasMaskCorrection
        ? modelCap.id === 'gemini-nano-banana-3'
          ? 'TARGETED HARD-MASK CORRECTION: Replace ONLY the WHITE masked pixels in base_image so they match the original untouched reference image (including exact facing direction and pose) and attached subject/UI crops identically. Do NOT alter any BLACK masked regions.'
          : 'TARGETED MASK CORRECTION: Image 1 is the original truth reference. Image 2 is the current reconstruction. Image 3 is the binary difference mask (WHITE = divergent or mis-oriented areas to correct to match Image 1 exactly, BLACK = protected accurate regions to keep unchanged). Fix any reversed orientation, flipped head/body direction, or pose drift immediately.'
        : '',
      cropNotes,
      `Reconstruction blueprint:\n${prompt.trim()}`,
    ]
      .filter(Boolean)
      .join('\n\n');

    const isNanoBanana = modelCap.id.includes('nano-banana');
    const safeImageSize =
      targetImageSize === '4K' || targetImageSize === '2K' || targetImageSize === '1K'
        ? targetImageSize
        : Math.max(parsedW, parsedH) >= 1600
          ? '2K'
          : '1K';

    type InteractionBlock =
      | {
          type: 'image';
          data: string;
          mime_type: string;
          annotations?: Array<{ type: 'image_metadata'; reference_type: string }>;
        }
      | { type: 'text'; text: string };

    const inputBlocks: InteractionBlock[] = [];

    if (hasMaskCorrection && isNanoBanana) {
      const rawCurrentMime =
        typeof currentReconstructedMimeType === 'string'
          ? currentReconstructedMimeType.trim().toLowerCase()
          : '';
      const safeCurrentMime =
        rawCurrentMime === 'image/jpg'
          ? 'image/jpeg'
          : supportedMimeTypes.includes(rawCurrentMime)
            ? rawCurrentMime
            : 'image/png';

      inputBlocks.push({
        type: 'image',
        data: currentReconstructedBase64.replace(/^data:[^;]+;base64,/i, '').replace(/\s+/g, ''),
        mime_type: safeCurrentMime,
        annotations: [{ type: 'image_metadata', reference_type: 'base_image' }],
      });
      inputBlocks.push({
        type: 'image',
        data: maskBase64.replace(/^data:[^;]+;base64,/i, '').replace(/\s+/g, ''),
        mime_type: 'image/png',
        annotations: [{ type: 'image_metadata', reference_type: 'mask' }],
      });
      inputBlocks.push({
        type: 'image',
        data: cleanBase64,
        mime_type: safeMime,
      });
    } else {
      inputBlocks.push({
        type: 'image',
        data: cleanBase64,
        mime_type: safeMime,
      });
      if (hasMaskCorrection) {
        const rawCurrentMime =
          typeof currentReconstructedMimeType === 'string'
            ? currentReconstructedMimeType.trim().toLowerCase()
            : '';
        const safeCurrentMime =
          rawCurrentMime === 'image/jpg'
            ? 'image/jpeg'
            : supportedMimeTypes.includes(rawCurrentMime)
              ? rawCurrentMime
              : 'image/png';
        inputBlocks.push({
          type: 'image',
          data: currentReconstructedBase64.replace(/^data:[^;]+;base64,/i, '').replace(/\s+/g, ''),
          mime_type: safeCurrentMime,
        });
        inputBlocks.push({
          type: 'image',
          data: maskBase64.replace(/^data:[^;]+;base64,/i, '').replace(/\s+/g, ''),
          mime_type: 'image/png',
        });
      }
    }

    for (const crop of verifiedCrops) {
      inputBlocks.push({
        type: 'image',
        data: crop.base64,
        mime_type: crop.mimeType,
      });
    }
    inputBlocks.push({ type: 'text', text: editInstruction });

    const abortController = new AbortController();
    res.on('close', () => {
      if (!res.writableFinished) {
        abortController.abort();
      }
    });

    const dedupKey = createHash('sha256')
      .update(
        `${cleanBase64.slice(0, 4096)}:${cleanBase64.length}:${modelCap.id}:${safeAr}:${refPct}:${verifiedCrops.length}:${hasMaskCorrection}:${editInstruction}`
      )
      .digest('hex');

    const conditioningSummary = `${modelCap.id} · full original (${parsedW}×${parsedH} px) + ${verifiedCrops.length} cropped region(s)${
      hasMaskCorrection
        ? isNanoBanana
          ? ' + hard binary mask (v1beta)'
          : ' + visual diff mask'
        : ''
    }`;

    try {
      let pending = inFlightReconstructs.get(dedupKey);
      if (!pending) {
        pending = (async () => {
          const betaClient = isNanoBanana ? createImageBetaClient() : null;
          const activeClient = betaClient || ai;
          const responseFormat: Record<string, unknown> = isNanoBanana
            ? {
                type: 'image',
                aspect_ratio: safeAr,
                image_size: safeImageSize,
              }
            : {
                type: 'image',
                aspect_ratio: safeAr,
              };

          const requestPayload: Record<string, unknown> = {
            model: modelCap.id,
            input: inputBlocks,
            response_format: responseFormat,
            store: false,
          };
          if (isNanoBanana) {
            requestPayload.generation_config = { thinking_level: 'high' };
          }

          const interaction = await withRetryAndTimeout(
            () => activeClient.interactions.create(requestPayload as never),
            abortController.signal
          );

          let outDataBase64 = '';
          let outMime = 'image/png';

          if (interaction.output_image?.data) {
            outDataBase64 = interaction.output_image.data;
            outMime = interaction.output_image.mime_type || 'image/png';
          } else {
            for (const step of interaction.steps ?? []) {
              if (step.type === 'model_output') {
                for (const block of step.content ?? []) {
                  if (block.type === 'image' && block.data) {
                    outDataBase64 = block.data;
                    outMime = block.mime_type || 'image/png';
                    break;
                  }
                }
              }
              if (outDataBase64) break;
            }
          }

          if (!outDataBase64) {
            throw Object.assign(
              new Error('Image-generation API error: the model completed without returning generated image bytes.'),
              { status: 502 }
            );
          }

          const generatedBuf = Buffer.from(outDataBase64, 'base64');
          if (generatedBuf.length < 16) {
            throw Object.assign(
              new Error('Image-generation API error: generated image output was empty or corrupted.'),
              { status: 502 }
            );
          }

          if (Buffer.compare(generatedBuf, decodedBuf) === 0) {
            throw Object.assign(
              new Error('Image-generation API returned raw input bytes instead of a newly generated image.'),
              { status: 502 }
            );
          }

          runtimeStatusState.imageQuotaStatus = 'available';
          runtimeStatusState.imageStatusReason = `Verified on ${modelCap.id}`;

          return {
            imageDataUrl: `data:${outMime};base64,${outDataBase64}`,
            mimeType: outMime,
            model: modelCap.id,
            referenceImageVerified: true,
            referenceBytes: decodedBuf.length,
            referenceDimensions: `${parsedW}x${parsedH}`,
            aspectRatioUsed: safeAr,
            referenceCropsCount: verifiedCrops.length,
            maskUsed: hasMaskCorrection,
            conditioningSummary,
          };
        })();

        inFlightReconstructs.set(dedupKey, pending);
        pending
          .finally(() => {
            if (inFlightReconstructs.get(dedupKey) === pending) {
              inFlightReconstructs.delete(dedupKey);
            }
          })
          .catch(() => {});
      }

      const data = await pending;
      res.json({ success: true, data });
    } catch (error) {
      if (abortController.signal.aborted) {
        return;
      }
      let classified = classifyGeminiError(error);
      if (classified.code === 'ANALYSIS_FAILED') {
        const check = await checkVisionConnectivity(ai, resolveActiveVisionModel().model, true);
        if (check.code === 'INVALID_API_KEY') {
          classified = {
            status: 401,
            code: 'INVALID_API_KEY',
            message: check.error || 'Invalid Gemini API key.',
            retryable: false,
            quotaStatus: 'invalid_key',
          };
        }
      }
      if (classified.quotaStatus) {
        runtimeStatusState.imageQuotaStatus = classified.quotaStatus;
        runtimeStatusState.imageStatusReason = classified.message;
      }
      const isAuthErr = classified.code === 'INVALID_API_KEY';
      const isBillingErr =
        classified.code === 'BILLING_REQUIRED' || classified.code === 'PERMISSION_DENIED';
      const isQuotaErr =
        classified.code === 'QUOTA_EXHAUSTED' || classified.code === 'RATE_LIMITED';
      const isTimeoutErr = classified.code === 'GEMINI_TIMEOUT';
      const mappedCode = isAuthErr
        ? 'API_AUTH_FAILED'
        : isBillingErr
          ? 'BILLING_REQUIRED'
          : isQuotaErr
            ? 'QUOTA_EXHAUSTED'
            : isTimeoutErr
              ? 'GENERATION_TIMEOUT'
              : classified.code === 'MODEL_UNAVAILABLE'
                ? 'UNSUPPORTED_IMAGE_MODEL'
                : 'IMAGE_GENERATION_FAILED';
      const mappedMessage = isAuthErr
        ? `API authentication failed: ${classified.message}`
        : isBillingErr
          ? `Billing restriction (${modelCap.id}): ${classified.message}`
          : isQuotaErr
            ? `Image-generation quota exhausted (${modelCap.id}): paid Gemini API key or available quota required. Use "Download Prompt + Reference Package" to upload the untouched original alongside the prompt in ChatGPT or Gemini.`
            : isTimeoutErr
              ? 'Generation timeout: the image-generation request exceeded the server limit.'
              : `Image-generation API error: ${classified.message}`;

      res.status(classified.status).json({
        success: false,
        error: {
          code: mappedCode,
          message: mappedMessage,
          retryable: classified.retryable,
        },
      });
    }
  });

  // Visual Difference & Priority-Ordered Correction Prompt endpoint
  app.post('/api/verify-diff', async (req, res) => {
    res.setHeader('Content-Type', 'application/json');
    const ai = createAiClient();
    if (!ai) {
      res.status(503).json({
        success: false,
        error: {
          code: 'API_KEY_MISSING',
          message: 'Gemini API key is not configured on the server.',
          retryable: false,
        },
      });
      return;
    }

    const {
      originalBase64,
      originalMimeType,
      generatedBase64,
      generatedMimeType,
      extractedText,
      structuredSpec,
      comparisonMetrics,
    } = req.body ?? {};

    if (!originalBase64 || !generatedBase64) {
      res.status(400).json({
        success: false,
        error: {
          code: 'INVALID_IMAGES',
          message: 'Both original and generated images are required for visual verification.',
          retryable: false,
        },
      });
      return;
    }

    const origMime =
      typeof originalMimeType === 'string' && originalMimeType.startsWith('image/')
        ? originalMimeType
        : 'image/jpeg';
    const genMime =
      typeof generatedMimeType === 'string' && generatedMimeType.startsWith('image/')
        ? generatedMimeType
        : 'image/jpeg';

    const referenceHints = [
      Array.isArray(extractedText) && extractedText.length > 0
        ? `Expected verbatim text strings from original: ${JSON.stringify(extractedText)}`
        : '',
      structuredSpec?.orientationReport
        ? `Mandatory Subject Orientation Lock: ${JSON.stringify(structuredSpec.orientationReport)}`
        : '',
      structuredSpec
        ? `Reference object coordinates (0-100%): ${JSON.stringify(structuredSpec.objects || []).slice(0, 1800)}`
        : '',
      structuredSpec?.characterIdentities?.length
        ? `Expected Character, Creature & Subject Identities: ${JSON.stringify(structuredSpec.characterIdentities).slice(0, 1800)}`
        : '',
      structuredSpec?.logicalRegions?.length
        ? `Expected Logical Regions: ${JSON.stringify(structuredSpec.logicalRegions).slice(0, 1200)}`
        : '',
      comparisonMetrics
        ? `Measured CV Delta metrics: SSIM=${comparisonMetrics.ssim}, MirroredSSIM=${comparisonMetrics.mirroredSsim ?? 'n/a'}, HorizontalFlipDetected=${Boolean(comparisonMetrics.horizontalFlipDetected)}, VerticalFlipDetected=${Boolean(comparisonMetrics.verticalFlipDetected)}, OrientationMatch=${comparisonMetrics.orientationMatch ?? true}, Mean Delta E 2000=${comparisonMetrics.meanDeltaE2000}, Pixel Diff=${comparisonMetrics.pixelDiffPct}%, Edge IoU=${comparisonMetrics.edgeSimilarityPct}%, ColorSim=${comparisonMetrics.colorSimilarityPct ?? comparisonMetrics.colorDistributionPct}%, CompositionSim=${comparisonMetrics.compositionSimilarityPct ?? comparisonMetrics.spatialAlignmentPct}%, Regional Deltas=${JSON.stringify(comparisonMetrics.regionDeltas || [])}`
        : '',
    ]
      .filter(Boolean)
      .join('\n');

    const diffPrompt = `Image 1 is the ORIGINAL REFERENCE IMAGE. Image 2 is the GENERATED RECONSTRUCTION.
Compare Image 2 directly against Image 1.
FIRST AND MOST CRITICAL CHECK — SUBJECT ORIENTATION & MIRROR DETECTION:
Verify whether Image 2 flipped, mirrored, rotated, or changed the facing direction, head side in frame, body extension direction, eye gaze, tail position, or limb stance of the main subject compared to Image 1!
Even if textures, lighting, and background look similar, if the subject faces the opposite direction (e.g. facing right instead of left) or has swapped/rearranged limbs, you MUST mark "orientationMismatch.detected": true and list it as Priority 1!

Also identify every discrepancy in layout, object coordinates/proportions, character/animal/robot identity & pose, regional color/HSV/Delta E drift, OCR text spelling/typography/placement, UI shapes, lighting, and reflections.
${referenceHints}

Sort prioritizedCorrections strictly in this priority order:
1 = Incorrect subject orientation / horizontal or vertical flip / reversed facing direction
2 = Incorrect pose, limb positions, head/body direction, or character/animal identity
3 = Incorrect text
4 = Incorrect text positions / typography
5 = Incorrect colors / HSV / gradients
6 = Incorrect object positions
7 = Incorrect object proportions / UI shapes
8 = Incorrect lighting, shadows, and reflections

Return ONLY valid JSON:
{
  "summary": "1-2 sentence objective summary comparing Image 2 against Image 1, explicitly noting any orientation or direction flip first",
  "orientationMismatch": {
    "detected": false,
    "flipDetected": false,
    "expectedDirection": "exact facing/head/body direction from Image 1",
    "observedDirection": "observed facing/head/body direction in Image 2",
    "affectedRegion": "e.g. Main Subject / Entire Frame",
    "reason": "exact explanation of directional or mirroring discrepancy, or 'Matches original orientation'",
    "correctionDirective": "direct instruction to restore exact original facing direction without mirroring"
  },
  "poseMismatches": ["head tilt, neck angle, limb/leg placement, walking direction, or tail position differences"],
  "structuralFindings": ["composition or layout differences"],
  "spatialMismatches": ["specific object movement or proportion shifts with coordinates"],
  "colorMismatches": ["color, gradient, brightness, or HSV differences with expected HEX/RGB values"],
  "textMismatches": ["exact OCR differences, altered spellings, missing labels, shifted text"],
  "characterMismatches": ["human character, animal/creature, or robot facial, coat/hair, clothing, anatomy, or pose differences"],
  "typographyReport": ["font category, weight, size, color, glow/shadow or line-spacing mismatches per text node"],
  "missingOrAddedElements": ["elements missing from Image 1 or unwanted additions in Image 2"],
  "ocrDiffSummary": {
    "matchedCount": 0,
    "missingTexts": ["texts present in Image 1 missing in Image 2"],
    "alteredTexts": ["texts whose wording or typography changed"],
    "shiftedTexts": ["texts that moved position"]
  },
  "prioritizedCorrections": [
    { "priority": 1, "category": "Orientation Lock", "issue": "specific correction", "targetRegion": "e.g. Main Subject" }
  ],
  "correctionPrompt": "Concise, direct iterative editing prompt referencing the attached original Image 1, subject crops, and protective region masking to fix orientation/pose/layout/broken areas in Image 2 without mirroring or regenerating accurate elements."
}`;

    try {
      const { result: response } = await runWithModelFallback((modelName) =>
        generateContentAdaptive(ai, {
          model: modelName,
          contents: {
            parts: [
              { inlineData: { mimeType: origMime, data: originalBase64 } },
              { inlineData: { mimeType: genMime, data: generatedBase64 } },
              { text: diffPrompt },
            ],
          },
          config: {
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            responseMimeType: 'application/json',
            maxOutputTokens: 3584,
          },
        })
      );

      const parsed = parseJsonSafely(response.text ?? '{}');
      const toArr = (v: unknown): string[] =>
        Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string' && x.trim().length > 0) : [];

      const rawPrioritized = Array.isArray(parsed.prioritizedCorrections)
        ? parsed.prioritizedCorrections
        : [];
      const prioritizedCorrections = rawPrioritized
        .filter((x): x is Record<string, unknown> => Boolean(x) && typeof x === 'object')
        .map((x) => ({
          priority: Number(x.priority) || 8,
          category: typeof x.category === 'string' ? x.category : 'Visual Adjustment',
          issue: typeof x.issue === 'string' ? x.issue : '',
          targetRegion: typeof x.targetRegion === 'string' ? x.targetRegion : undefined,
        }))
        .filter((x) => x.issue.trim().length > 0)
        .sort((a, b) => a.priority - b.priority);

      const rawOrient =
        parsed.orientationMismatch && typeof parsed.orientationMismatch === 'object'
          ? (parsed.orientationMismatch as Record<string, unknown>)
          : null;

      const cvFlipDetected = Boolean(
        comparisonMetrics?.horizontalFlipDetected || comparisonMetrics?.verticalFlipDetected
      );
      const orientDetected = Boolean(rawOrient?.detected) || cvFlipDetected;
      const orientFlip = Boolean(rawOrient?.flipDetected) || cvFlipDetected;

      const expectedDir =
        (typeof rawOrient?.expectedDirection === 'string' && rawOrient.expectedDirection.trim()) ||
        structuredSpec?.orientationReport?.subjectFacingDirection ||
        'Matches Image 1 direction';
      const observedDir =
        (typeof rawOrient?.observedDirection === 'string' && rawOrient.observedDirection.trim()) ||
        (cvFlipDetected ? 'Horizontally/vertically mirrored relative to Image 1' : expectedDir);
      const orientReason =
        (typeof rawOrient?.reason === 'string' && rawOrient.reason.trim()) ||
        (cvFlipDetected
          ? `CV symmetry check detected mirroring (SSIM=${comparisonMetrics?.ssim}, Mirrored SSIM=${comparisonMetrics?.mirroredSsim}).`
          : 'Subject orientation matches original reference.');
      const orientDirective =
        (typeof rawOrient?.correctionDirective === 'string' && rawOrient.correctionDirective.trim()) ||
        (orientDetected
          ? `Restore exact subject orientation from Image 1 (${expectedDir}). Never mirror or flip.`
          : '');

      if (orientDetected && !prioritizedCorrections.some((c) => c.priority === 1)) {
        prioritizedCorrections.unshift({
          priority: 1,
          category: 'Orientation / Mirror Lock',
          issue: `${orientReason} Expected: ${expectedDir}. Observed: ${observedDir}.`,
          targetRegion:
            (typeof rawOrient?.affectedRegion === 'string' && rawOrient.affectedRegion.trim()) ||
            'Main Subject',
        });
      }

      const rawOcrSummary =
        parsed.ocrDiffSummary && typeof parsed.ocrDiffSummary === 'object'
          ? (parsed.ocrDiffSummary as Record<string, unknown>)
          : null;

      res.json({
        success: true,
        data: {
          summary:
            typeof parsed.summary === 'string' && parsed.summary.trim()
              ? parsed.summary.trim()
              : orientDetected
                ? `Orientation mismatch detected: ${orientReason}`
                : 'Visual comparison completed.',
          orientationMismatch: {
            detected: orientDetected,
            flipDetected: orientFlip,
            expectedDirection: expectedDir,
            observedDirection: observedDir,
            affectedRegion:
              (typeof rawOrient?.affectedRegion === 'string' && rawOrient.affectedRegion.trim()) ||
              'Main Subject',
            reason: orientReason,
            ...(orientDirective ? { correctionDirective: orientDirective } : {}),
          },
          poseMismatches: toArr(parsed.poseMismatches),
          structuralFindings: toArr(parsed.structuralFindings),
          spatialMismatches: toArr(parsed.spatialMismatches),
          colorMismatches: toArr(parsed.colorMismatches),
          textMismatches: toArr(parsed.textMismatches),
          characterMismatches: toArr(parsed.characterMismatches),
          typographyReport: toArr(parsed.typographyReport),
          missingOrAddedElements: toArr(parsed.missingOrAddedElements),
          ocrDiffSummary: rawOcrSummary
            ? {
                matchedCount: Number(rawOcrSummary.matchedCount) || 0,
                missingTexts: toArr(rawOcrSummary.missingTexts),
                alteredTexts: toArr(rawOcrSummary.alteredTexts),
                shiftedTexts: toArr(rawOcrSummary.shiftedTexts),
              }
            : undefined,
          prioritizedCorrections,
          correctionPrompt:
            typeof parsed.correctionPrompt === 'string' && parsed.correctionPrompt.trim()
              ? orientDetected && !/mirror|flip|orientation/i.test(parsed.correctionPrompt)
                ? `${orientDirective}\n\n${parsed.correctionPrompt.trim()}`
                : parsed.correctionPrompt.trim()
              : orientDirective,
        },
      });
    } catch (error) {
      const classified = classifyGeminiError(error);
      res.status(classified.status).json({
        success: false,
        error: {
          code: classified.code,
          message: classified.message,
          retryable: classified.retryable,
        },
      });
    }
  });

  app.post('/api/reformat', async (req, res) => {
    res.setHeader('Content-Type', 'application/json');
    const ai = createAiClient();
    if (!ai) {
      res.status(503).json({
        success: false,
        error: {
          code: 'API_KEY_MISSING',
          message: 'Gemini API key is not configured on the server.',
          retryable: false,
        },
      });
      return;
    }

    const { layers, structuredSpec, currentPrompt, targetModel, aspectRatio, reconstructionMode } =
      req.body ?? {};
    if (!currentPrompt || typeof currentPrompt !== 'string') {
      res.status(400).json({
        success: false,
        error: {
          code: 'INVALID_REQUEST',
          message: 'Missing currentPrompt to reformat.',
          retryable: false,
        },
      });
      return;
    }

    const safeTargetModel =
      typeof targetModel === 'string' && targetModel.trim()
        ? targetModel.trim()
        : 'General AI Image Generators';
    const safeMode: 'reference' | 'precision' =
      reconstructionMode === 'precision' ? 'precision' : 'reference';

    try {
      const { result: response } = await runWithModelFallback((modelName) =>
        generateContentAdaptive(ai, {
          model: modelName,
          contents: [
            `Adapt the following visual analysis into an optimal prompt for "${safeTargetModel}".`,
            getTargetModelInstructions(
              safeTargetModel,
              typeof aspectRatio === 'string' ? aspectRatio : undefined,
              safeMode
            ),
            `Original prompt: ${currentPrompt}`,
            structuredSpec ? `Structured visual spec: ${JSON.stringify(structuredSpec)}` : '',
            layers ? `Structured layers: ${JSON.stringify(layers)}` : '',
            'Return ONLY valid JSON: { "masterPrompt": "...", "negativePrompt": "..." }',
          ]
            .filter(Boolean)
            .join('\n\n'),
          config: {
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            responseMimeType: 'application/json',
            maxOutputTokens: 2048,
          },
        })
      );

      const parsed = parseJsonSafely(response.text ?? '{}');
      let masterPrompt =
        typeof parsed.masterPrompt === 'string' && parsed.masterPrompt.trim()
          ? cleanFiller(parsed.masterPrompt)
          : currentPrompt;

      if (structuredSpec && typeof structuredSpec === 'object') {
        const s = structuredSpec as Record<string, unknown>;
        const c = (s.canvas && typeof s.canvas === 'object' ? s.canvas : {}) as Record<string, unknown>;
        const l = (layers && typeof layers === 'object' ? layers : {}) as Record<string, unknown>;
        masterPrompt = build12SectionReconstructionPrompt({
          reconstructionMode: safeMode,
          targetModel: safeTargetModel,
          canvasWidth: Number(c.width) || 0,
          canvasHeight: Number(c.height) || 0,
          aspectRatio: String(c.aspectRatio || aspectRatio || '16:9'),
          composition: String(c.composition || l.compositionAndFraming || ''),
          background: String(c.background || ''),
          subjectAndAction: String(l.subjectAndAction || ''),
          lightingAndAtmosphere: Array.isArray(s.lighting)
            ? s.lighting.join('; ')
            : String(l.lightingAndAtmosphere || ''),
          cameraAndOptics: String(l.cameraAndOptics || ''),
          objects: Array.isArray(s.objects) ? (s.objects as never[]) : [],
          textElements: Array.isArray(s.textElements) ? (s.textElements as never[]) : [],
          orientationReport:
            s.orientationReport && typeof s.orientationReport === 'object'
              ? (s.orientationReport as never)
              : undefined,
          characterIdentities: Array.isArray(s.characterIdentities)
            ? (s.characterIdentities as never[])
            : [],
          logicalRegions: Array.isArray(s.logicalRegions)
            ? (s.logicalRegions as never[])
            : [],
          colorPalette: Array.isArray(s.colorPalette) ? (s.colorPalette as never[]) : [],
          negativePrompt:
            typeof parsed.negativePrompt === 'string' && parsed.negativePrompt.trim()
              ? parsed.negativePrompt.trim()
              : Array.isArray(s.negativeConstraints)
                ? s.negativeConstraints.join(', ')
                : 'altered composition, moved objects, changed proportions, modified text, replaced background',
        });
      } else {
        masterPrompt = stripRedundantIntroFromPrompt(masterPrompt);
      }

      res.json({
        success: true,
        data: {
          masterPrompt: stripRedundantIntroFromPrompt(masterPrompt),
          negativePrompt:
            typeof parsed.negativePrompt === 'string' ? parsed.negativePrompt : '',
          targetModel: safeTargetModel,
        },
      });
    } catch (error) {
      const classified = classifyGeminiError(error);
      res.status(classified.status).json({
        success: false,
        error: {
          code: classified.code,
          message: classified.message,
          retryable: classified.retryable,
        },
      });
    }
  });

  // Ensure malformed JSON / oversized bodies on /api/* always return JSON instead of HTML
  app.use('/api', (err: unknown, _req: Request, res: Response, next: NextFunction) => {
    if (!err) {
      next();
      return;
    }
    const errObj = err as { status?: number; type?: string; message?: string };
    if (errObj.type === 'entity.too.large' || errObj.status === 413) {
      res.status(413).json({
        success: false,
        error: {
          code: 'PAYLOAD_TOO_LARGE',
          message: 'Request payload is too large for the server.',
          retryable: false,
        },
      });
      return;
    }
    if (errObj instanceof SyntaxError || errObj.status === 400) {
      res.status(400).json({
        success: false,
        error: {
          code: 'INVALID_JSON',
          message: 'Invalid JSON request body.',
          retryable: false,
        },
      });
      return;
    }
    res.status(500).json({
      success: false,
      error: {
        code: 'INTERNAL_SERVER_ERROR',
        message: 'Unexpected server error occurred.',
        retryable: true,
      },
    });
  });

  // Always return JSON 404 for unknown /api/* routes (registered AFTER all API routes)
  app.all('/api/*', (_req, res) => {
    res.status(404).json({
      success: false,
      error: {
        code: 'API_ROUTE_NOT_FOUND',
        message: 'Requested API endpoint does not exist.',
        retryable: false,
      },
    });
  });

  return app;
}
