import { z } from 'zod';

function parseFiniteNumber(val: unknown): number | undefined {
  if (typeof val === 'number') return Number.isFinite(val) ? val : undefined;
  if (typeof val === 'string') {
    const cleaned = val.replace(/[%px]/gi, '').trim();
    if (!cleaned) return undefined;
    const parsed = Number(cleaned);
    return Number.isFinite(parsed) ? parsed : undefined;
  }
  return undefined;
}

const pctNumber = z.preprocess(
  (v) => parseFiniteNumber(v) ?? 0,
  z.number().finite().transform((n) => Math.max(0, Math.min(100, Math.round(n))))
);

const makeCoordField = (fallback: number) =>
  z.preprocess(
    (v) => parseFiniteNumber(v) ?? fallback,
    z.number().finite().transform((n) => Math.max(0, n))
  );

const safeOptionalNumber = z.preprocess((v) => parseFiniteNumber(v), z.number().finite().optional());

const safeStringList = z.preprocess((val) => {
  if (Array.isArray(val)) {
    return val
      .map((item) => (typeof item === 'string' ? item : item ? JSON.stringify(item) : ''))
      .filter((s) => s.trim().length > 0);
  }
  if (typeof val === 'string' && val.trim().length > 0) {
    return [val.trim()];
  }
  return [];
}, z.array(z.string()));

const safeLayerString = (fallback: string) =>
  z.preprocess((val) => {
    if (typeof val === 'string' && val.trim().length > 0) return val.trim();
    if (Array.isArray(val)) return val.map((v) => String(v)).join('; ') || fallback;
    if (val && typeof val === 'object') return JSON.stringify(val);
    return fallback;
  }, z.string().min(1));

export const PositionSchema = z
  .object({
    x: makeCoordField(50),
    y: makeCoordField(50),
    width: makeCoordField(20),
    height: makeCoordField(20),
  })
  .catch({ x: 50, y: 50, width: 20, height: 20 });

export const StructuredObjectSchema = z.object({
  id: z.string().min(1).catch('object'),
  name: z.string().optional().default('Visual Element'),
  objectType: z.string().optional().default('element'),
  description: z.string().optional().default(''),
  position: PositionSchema.default({ x: 50, y: 50, width: 20, height: 20 }),
  rotation: safeOptionalNumber.default(0),
  layer: z
    .union([z.string(), z.number()])
    .transform((v) => String(v))
    .optional()
    .default('foreground'),
  confidence: z.preprocess((v) => parseFiniteNumber(v), z.number().min(0).max(1).optional()).default(0.95),
  appearance: z.string().optional().default(''),
  color: z.string().optional().default(''),
  relationships: safeStringList.optional().default([]),
  importance: z.enum(['critical', 'high', 'supporting']).catch('high'),
});

export const TextElementSchema = z.object({
  content: z.string().optional(),
  text: z.string().optional(),
  style: z.string().optional(),
  fontCategory: z.string().optional(),
  fontStyle: z.string().optional(),
  fontFamily: z.string().optional(),
  fontSizePct: safeOptionalNumber,
  fontWeight: z.string().optional().default('bold'),
  color: z.string().optional(),
  colorHex: z.string().optional(),
  alignment: z.string().optional().default('left'),
  letterSpacing: z.string().optional(),
  lineSpacing: z.string().optional(),
  outline: z.string().optional(),
  shadow: z.string().optional(),
  glow: z.string().optional(),
  effects: z.string().optional(),
  rotation: safeOptionalNumber.default(0),
  position: PositionSchema.default({ x: 50, y: 20, width: 30, height: 10 }),
});

export const ColorEntrySchema = z.object({
  hex: z.string().regex(/^#[0-9A-Fa-f]{3,8}$/).catch('#5B4CE8'),
  rgb: z.string().optional(),
  hsv: z.string().optional(),
  name: z.string().optional().default('Observed Tone'),
  role: z.string().optional().default('accent'),
  region: z.string().optional(),
  sharePct: pctNumber.optional(),
});

export const OrientationLockSchema = z.object({
  subjectFacingDirection: safeLayerString('facing original direction'),
  headDirection: safeLayerString('head facing original side'),
  headSideInFrame: safeLayerString('left or center'),
  bodyDirection: safeLayerString('body oriented identically to reference'),
  bodyExtension: safeLayerString('extends toward original opposite side'),
  horizontalOrientation: safeLayerString('locked non-mirrored left-to-right orientation'),
  verticalOrientation: safeLayerString('upright non-inverted vertical orientation'),
  cameraAngle: safeLayerString('original eye-level/camera angle'),
  headRotation: safeLayerString('original head yaw/pitch/roll'),
  bodyRotation: safeLayerString('original torso/body angle'),
  neckPosition: safeLayerString('original neck posture'),
  eyeDirection: safeLayerString('gaze matching reference'),
  tailDirection: z.string().optional(),
  limbPositions: safeStringList.optional().default([]),
  walkingOrMovementDirection: z.string().optional(),
  poseSummary: safeLayerString('Preserve exact pose, limb positions, and directional facing'),
  strictNoFlipRule: safeLayerString(
    'NEVER mirror, horizontally flip, vertically flip, rotate, or reverse subject direction.'
  ),
});

export const CharacterIdentitySchema = z.object({
  id: z.string().min(1).catch('character_1'),
  name: z.string().optional().default('Character'),
  kind: z.enum(['human', 'robot', 'creature', 'object']).catch('human'),
  position: PositionSchema.default({ x: 50, y: 50, width: 25, height: 45 }),
  humanTraits: z
    .object({
      faceShape: z.string().optional(),
      eyeShapeAndSize: z.string().optional(),
      eyebrows: z.string().optional(),
      noseAndMouth: z.string().optional(),
      facialExpression: z.string().optional(),
      skinShading: z.string().optional(),
      hairColor: z.string().optional(),
      hairLength: z.string().optional(),
      hairstyle: z.string().optional(),
      glassesDesign: z.string().optional(),
      headToBodyRatio: z.string().optional(),
      bodyProportions: z.string().optional(),
      clothingColorAndDesign: z.string().optional(),
      pose: z.string().optional(),
      handAndFingerPositions: z.string().optional(),
      cameraAngle: z.string().optional(),
      orientation: z.string().optional(),
    })
    .optional(),
  robotTraits: z
    .object({
      headShape: z.string().optional(),
      eyeGeometry: z.string().optional(),
      eyeGlowColor: z.string().optional(),
      headphones: z.string().optional(),
      antennaAndAccessories: z.string().optional(),
      chestLogo: z.string().optional(),
      armAndLegProportions: z.string().optional(),
      materialAndSurfaceFinish: z.string().optional(),
      poseAndOrientation: z.string().optional(),
    })
    .optional(),
  creatureTraits: z
    .object({
      speciesOrType: z.string().optional(),
      coatAndMarkings: z.string().optional(),
      bodyPosture: z.string().optional(),
      headHeightAndAngle: z.string().optional(),
      shoulderAndBackCurvature: z.string().optional(),
      frontLeftLeg: z.string().optional(),
      frontRightLeg: z.string().optional(),
      backLeftLeg: z.string().optional(),
      backRightLeg: z.string().optional(),
      earAndEyePlacement: z.string().optional(),
      noseAndMouth: z.string().optional(),
      tailPosition: z.string().optional(),
      weightDistribution: z.string().optional(),
      walkingStance: z.string().optional(),
      facingDirection: z.string().optional(),
      orientationLockNotes: z.string().optional(),
    })
    .optional(),
  productPoseTraits: z
    .object({
      objectCategory: z.string().optional(),
      facingDirection: z.string().optional(),
      rotationAngle: z.string().optional(),
      cameraPerspective: z.string().optional(),
      tiltAndLean: z.string().optional(),
      placementRegion: z.string().optional(),
      surfaceContactAndShadow: z.string().optional(),
      proportionNotes: z.string().optional(),
    })
    .optional(),
  primaryColors: safeStringList.optional().default([]),
  preserveNotes: z.string().optional(),
});

export const LogicalRegionSchema = z.object({
  id: z.string().min(1).catch('region_1'),
  regionType: z
    .enum([
      'header_title',
      'left_features',
      'main_character',
      'right_interface',
      'background',
      'bottom_branding',
      'decorative_objects',
    ])
    .catch('background'),
  label: z.string().optional().default('Logical Region'),
  bounds: PositionSchema.default({ x: 50, y: 50, width: 40, height: 40 }),
  description: z.string().optional().default(''),
  dominantColors: safeStringList.optional().default([]),
  objectIds: safeStringList.optional().default([]),
  textContents: safeStringList.optional().default([]),
});

export const StructuredSpecInputSchema = z.object({
  canvas: z
    .object({
      width: z.preprocess((v) => parseFiniteNumber(v) ?? 0, z.number().nonnegative()).default(0),
      height: z.preprocess((v) => parseFiniteNumber(v) ?? 0, z.number().nonnegative()).default(0),
      aspectRatio: z.string().optional().default('16:9'),
      background: z.string().optional().default('Original background preserved'),
      composition: z.string().optional().default('Original visual layout preserved'),
      visualHierarchy: safeStringList.optional().default([]),
    })
    .catch({
      width: 0,
      height: 0,
      aspectRatio: '16:9',
      background: 'Original background preserved',
      composition: 'Original visual layout preserved',
      visualHierarchy: [],
    }),
  objects: z.array(StructuredObjectSchema).optional().default([]),
  textElements: z.array(TextElementSchema).optional(),
  typography: z.array(TextElementSchema).optional(),
  orientationReport: OrientationLockSchema.optional(),
  characterIdentities: z.array(CharacterIdentitySchema).optional().default([]),
  logicalRegions: z.array(LogicalRegionSchema).optional().default([]),
  colorPalette: z.array(ColorEntrySchema).optional(),
  colors: z.array(ColorEntrySchema).optional(),
  lighting: safeStringList.optional().default([]),
  effects: safeStringList.optional().default([]),
  relationships: safeStringList.optional().default([]),
  negativeConstraints: safeStringList.optional().default([]),
  uncertainties: safeStringList.optional().default([]),
});

export function stripRedundantIntroFromPrompt(input: string): string {
  if (!input) return '';
  let text = input.trim();

  // Strip the redundant introductory blueprint paragraph or mode preamble before section 1
  text = text.replace(
    /^(?:Reconstruct the supplied reference image[\s\S]*?|Descriptive precision text reconstruction[\s\S]*?)(?=\b1\.\s*DIMENSIONS\s*&\s*ASPECT\s*RATIO\b)/i,
    ''
  );

  // Strip standalone exact occurrences of the legacy intro directive if section 1 heading wasn't present
  text = text.replace(
    /^Reconstruct the supplied reference image as faithfully as possible\.[\s\S]*?Use the attached reference image as the primary visual conditioning source\.\s*/i,
    ''
  );
  text = text.replace(
    /^Descriptive precision text reconstruction for [^\n]+\n*/i,
    ''
  );

  return text.trim();
}

export const RawAnalysisResponseSchema = z.object({
  title: safeLayerString('Visual Reference Specification'),
  masterPrompt: safeLayerString('1. DIMENSIONS & ASPECT RATIO: Preserved from original reference image.'),
  negativePrompt: z.string().optional().default(''),
  suggestedAspectRatio: z.string().optional(),
  keywords: safeStringList.optional().default([]),
  extractedText: safeStringList.optional().default([]),
  structuredSpec: StructuredSpecInputSchema,
  layers: z.object({
    subjectAndAction: safeLayerString('Primary subjects and UI elements preserved verbatim.'),
    compositionAndFraming: safeLayerString('Original framing and spatial grid preserved.'),
    lightingAndAtmosphere: safeLayerString('Original lighting and atmosphere preserved.'),
    colorPaletteSummary: safeLayerString('Original regional HEX/RGB color distribution preserved.'),
    colorSwatches: z
      .array(
        z.object({
          hex: z.string().regex(/^#[0-9A-Fa-f]{3,8}$/).catch('#5B4CE8'),
          rgb: z.string().optional(),
          hsv: z.string().optional(),
          name: z.string().optional().default('Tone'),
        })
      )
      .optional()
      .default([]),
    materialsAndTextures: safeLayerString('Original materials and surface textures preserved.'),
    cameraAndOptics: safeLayerString('Original camera angle and focal framing preserved.'),
    styleAndMedium: safeLayerString('Original rendering style and visual fidelity preserved.'),
  }),
});

export function hexToRgbString(hex: string): string {
  const clean = hex.replace('#', '');
  const full =
    clean.length === 3
      ? clean
          .split('')
          .map((c) => c + c)
          .join('')
      : clean.slice(0, 6);
  const num = Number.parseInt(full, 16);
  if (Number.isNaN(num)) return 'rgb(91, 76, 232)';
  const r = (num >> 16) & 255;
  const g = (num >> 8) & 255;
  const b = num & 255;
  return `rgb(${r}, ${g}, ${b})`;
}

export function hexToHsvString(hex: string): string {
  const clean = hex.replace('#', '');
  const full =
    clean.length === 3
      ? clean
          .split('')
          .map((c) => c + c)
          .join('')
      : clean.slice(0, 6);
  const num = Number.parseInt(full, 16);
  if (Number.isNaN(num)) return 'hsv(245°, 67%, 91%)';
  const r = ((num >> 16) & 255) / 255;
  const g = ((num >> 8) & 255) / 255;
  const b = (num & 255) / 255;
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const delta = max - min;
  let h = 0;
  if (delta > 0) {
    if (max === r) h = 60 * (((g - b) / delta) % 6);
    else if (max === g) h = 60 * ((b - r) / delta + 2);
    else h = 60 * ((r - g) / delta + 4);
  }
  if (h < 0) h += 360;
  const s = max === 0 ? 0 : (delta / max) * 100;
  const v = max * 100;
  return `hsv(${Math.round(h)}°, ${Math.round(s)}%, ${Math.round(v)}%)`;
}
