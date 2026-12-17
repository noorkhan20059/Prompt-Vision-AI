export type AppPage = 'home' | 'generate' | 'history' | 'about' | 'settings';

export type TargetModel =
  | 'General AI Image Generators'
  | 'Midjourney v6.1'
  | 'Flux.1 Pro'
  | 'Stable Diffusion XL'
  | 'DALL-E 3';

export type AnalysisGranularity =
  | 'Maximum Micro-Detail (7-Layer)'
  | 'Balanced Detail';

export type ReconstructionMode = 'exact' | 'reference' | 'precision';

export interface PrecisionControls {
  textAccuracy: number;
  objectPositionAccuracy: number;
  colorAccuracy: number;
  typographyAccuracy: number;
  compositionAccuracy: number;
  backgroundAccuracy: number;
  referenceStrength: number;
  transformationStrength: number;
  aspectRatioLock: boolean;
  ocrVerification: boolean;
  maxCorrectionAttempts?: number;
}

export interface HsvColorValue {
  h: number; // 0-360
  s: number; // 0-100
  v: number; // 0-100
  formatted: string; // hsv(h°, s%, v%)
}

export interface SpatialRegionColor {
  region: string;
  hex: string;
  rgb: string;
  hsv?: string;
  role:
    | 'background'
    | 'secondary_background'
    | 'gradient'
    | 'glow'
    | 'shadow'
    | 'border'
    | 'primary'
    | 'accent'
    | 'highlight';
  bounds: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
  coveragePct?: number;
  opacityPct?: number;
}

export interface ColorMapBuckets {
  mainBackground: string[];
  secondaryBackground: string[];
  characterColors: string[];
  clothingColors: string[];
  robotColors: string[];
  uiColors: string[];
  textColors: string[];
  borderColors: string[];
  neonGlowColors: string[];
  highlightColors: string[];
  shadowColor?: { hex: string; rgb: string; hsv: string; opacityPct: number };
}

export interface SpatialColorMap {
  regions: SpatialRegionColor[];
  gradient: {
    direction: string;
    stops: Array<{
      positionPct: number;
      hex: string;
      rgb: string;
      hsv?: string;
    }>;
  };
  statistics?: {
    brightnessPct: number;
    saturationPct: number;
    contrastPct: number;
    colorTemperature: 'cool' | 'neutral' | 'warm';
    glowIntensityPct: number;
    shadowOpacityPct: number;
  };
  buckets?: ColorMapBuckets;
  sampledAt: string;
}

export interface SampledPixelInfo {
  xPct: number;
  yPct: number;
  pxX: number;
  pxY: number;
  pointHex: string;
  pointRgb: string;
  pointHsv?: string;
  regionAvgHex: string;
  regionAvgRgb: string;
  regionAvgHsv?: string;
  lab: {
    l: number;
    a: number;
    b: number;
  };
}

export interface ObjectBoundingBox {
  object: string;
  objectType?: string;
  x: number; // 0-100 (%)
  y: number; // 0-100 (%)
  width: number; // 0-100 (%)
  height: number; // 0-100 (%)
  layer: string;
  alignment: string;
  confidence?: number;
}

export interface StructuredObjectSpec {
  id: string;
  name: string;
  objectType?: string;
  description: string;
  position: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
  center_x?: number;
  center_y?: number;
  width?: number;
  height?: number;
  rotation: number;
  layer: string;
  confidence?: number;
  appearance: string;
  color: string;
  sampledColorHex?: string;
  sampledColorRgb?: string;
  sampledColorHsv?: string;
  sampledBorderHex?: string;
  relationships: string[];
  importance: 'critical' | 'high' | 'supporting';
}

export interface StructuredTypographySpec {
  content: string;
  style: string;
  fontCategory?: string;
  fontFamily?: string;
  fontSizePct?: number;
  fontWeight: string;
  color: string;
  sampledColorHex?: string;
  sampledColorRgb?: string;
  sampledColorHsv?: string;
  sampledBackgroundHex?: string;
  alignment: string;
  letterSpacing?: string;
  lineSpacing?: string;
  outline?: string;
  shadow?: string;
  glow?: string;
  effects?: string;
  rotation?: number;
  preserveOriginalPixels?: boolean;
  position: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
}

export interface StructuredColorSpec {
  hex: string;
  rgb: string;
  hsv?: string;
  name: string;
  role: string;
  region?: string;
  sharePct?: number;
}

export interface HumanCharacterTraits {
  faceShape?: string;
  eyeShapeAndSize?: string;
  eyebrows?: string;
  noseAndMouth?: string;
  facialExpression?: string;
  skinShading?: string;
  hairColor?: string;
  hairLength?: string;
  hairstyle?: string;
  glassesDesign?: string;
  headToBodyRatio?: string;
  bodyProportions?: string;
  clothingColorAndDesign?: string;
  pose?: string;
  handAndFingerPositions?: string;
  cameraAngle?: string;
  orientation?: string;
}

export interface RobotCharacterTraits {
  headShape?: string;
  eyeGeometry?: string;
  eyeGlowColor?: string;
  headphones?: string;
  antennaAndAccessories?: string;
  chestLogo?: string;
  armAndLegProportions?: string;
  materialAndSurfaceFinish?: string;
  poseAndOrientation?: string;
}

export interface CreatureCharacterTraits {
  speciesOrType?: string;
  coatAndMarkings?: string;
  bodyPosture?: string;
  headHeightAndAngle?: string;
  shoulderAndBackCurvature?: string;
  frontLeftLeg?: string;
  frontRightLeg?: string;
  backLeftLeg?: string;
  backRightLeg?: string;
  earAndEyePlacement?: string;
  noseAndMouth?: string;
  tailPosition?: string;
  weightDistribution?: string;
  walkingStance?: string;
  facingDirection?: string;
  orientationLockNotes?: string;
}

export interface ProductOrObjectPoseTraits {
  objectCategory?: string;
  facingDirection?: string;
  rotationAngle?: string;
  cameraPerspective?: string;
  tiltAndLean?: string;
  placementRegion?: string;
  surfaceContactAndShadow?: string;
  proportionNotes?: string;
}

export interface OrientationLockSpec {
  subjectFacingDirection: string;
  headDirection: string;
  headSideInFrame: string;
  bodyDirection: string;
  bodyExtension: string;
  horizontalOrientation: string;
  verticalOrientation: string;
  cameraAngle: string;
  headRotation: string;
  bodyRotation: string;
  neckPosition: string;
  eyeDirection: string;
  tailDirection?: string;
  limbPositions: string[];
  walkingOrMovementDirection?: string;
  poseSummary: string;
  strictNoFlipRule: string;
}

export interface CharacterIdentitySpec {
  id: string;
  name: string;
  kind: 'human' | 'robot' | 'creature' | 'object';
  position: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
  humanTraits?: HumanCharacterTraits;
  robotTraits?: RobotCharacterTraits;
  creatureTraits?: CreatureCharacterTraits;
  productPoseTraits?: ProductOrObjectPoseTraits;
  primaryColors?: string[];
  preserveNotes?: string;
}

export interface LogicalImageRegion {
  id: string;
  regionType:
    | 'header_title'
    | 'left_features'
    | 'main_character'
    | 'right_interface'
    | 'background'
    | 'bottom_branding'
    | 'decorative_objects';
  label: string;
  bounds: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
  description: string;
  dominantColors: string[];
  objectIds?: string[];
  textContents?: string[];
}

export interface CroppedReferenceRegion {
  id: string;
  label: string;
  category:
    | 'character'
    | 'robot'
    | 'creature'
    | 'subject_object'
    | 'header_title'
    | 'left_features'
    | 'right_interface'
    | 'bottom_branding'
    | 'background'
    | 'ui_panel';
  bounds: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
  dataUrl: string;
  base64: string;
  mimeType: string;
  width: number;
  height: number;
  dominantHex: string;
  dominantHsv: string;
}

export interface StructuredVisualSpec {
  canvas: {
    width: number;
    height: number;
    aspectRatio: string;
    background: string;
    composition: string;
    visualHierarchy: string[];
  };
  objects: StructuredObjectSpec[];
  textElements: StructuredTypographySpec[];
  orientationReport?: OrientationLockSpec;
  characterIdentities?: CharacterIdentitySpec[];
  logicalRegions?: LogicalImageRegion[];
  colorPalette: StructuredColorSpec[];
  spatialColorMap?: SpatialColorMap;
  lighting: string[];
  effects: string[];
  relationships: string[];
  negativeConstraints: string[];
  uncertainties: string[];
}

export type VisionModelId =
  | 'auto'
  | 'gemini-3.5-flash-lite'
  | 'gemini-3.8-flash'
  | 'gemini-4-hydrogen';

export type ImageGenModelId =
  | 'gemini-nano-banana-2.1'
  | 'gemini-3.1-flash-lite-image'
  | 'gemini-nano-banana-3'
  | 'gemini-3-pro-image'
  | 'gemini-3.5-flash-lite'
  | 'none';

export interface ImageModelCapability {
  id: ImageGenModelId;
  label: string;
  supportsImageGeneration: boolean;
  supportsImageToImage: boolean;
  supportsMaskEditing?: boolean;
  requiresPaidKey: boolean;
  notes: string;
}

export type QuotaAvailabilityStatus =
  | 'available'
  | 'verified'
  | 'exhausted'
  | 'billing_required'
  | 'invalid_key'
  | 'unsupported_model'
  | 'unconfigured'
  | 'unknown';

export interface AppSettings {
  defaultTargetModel: TargetModel;
  analysisGranularity: AnalysisGranularity;
  autoResizeUploads: boolean;
  defaultReconstructionMode: ReconstructionMode;
  visionModel: VisionModelId;
  imageGenModel: ImageGenModelId;
}

export interface ColorSwatch {
  hex: string;
  rgb?: string;
  hsv?: string;
  name: string;
}

export interface PromptLayers {
  subjectAndAction: string;
  compositionAndFraming: string;
  lightingAndAtmosphere: string;
  colorPaletteSummary: string;
  colorSwatches: ColorSwatch[];
  materialsAndTextures: string;
  cameraAndOptics: string;
  styleAndMedium: string;
}

export interface PromptAnalysisResult {
  title: string;
  masterPrompt: string;
  negativePrompt: string;
  suggestedAspectRatio: string;
  keywords: string[];
  extractedText: string[];
  boundingBoxes: ObjectBoundingBox[];
  structuredSpec?: StructuredVisualSpec;
  layers: PromptLayers;
  targetModel: TargetModel;
  granularity: AnalysisGranularity;
  reconstructionMode?: ReconstructionMode;
  imageHash?: string;
  cached?: boolean;
  analyzedAt: string;
}

export interface PromptHistoryEntry extends PromptAnalysisResult {
  id: string;
  imageName: string;
  imageWidth: number;
  imageHeight: number;
  aspectRatio: string;
  imageBytes: number;
  previewDataUrl: string;
  originalDataUrl?: string;
  originalMimeType?: string;
  reconstructedImageUrl?: string;
  correctedImageUrl?: string;
}

export interface CorrectionPassRecord {
  attempt: number;
  imageUrl: string;
  metrics: ComparisonMetrics;
  appliedCorrection: string;
  modelUsed: string;
  timestamp: string;
}

export interface StudioSessionState {
  reconstructionMode: ReconstructionMode;
  precisionControls: PrecisionControls;
  focusNotes: string;
  reconstructedImageUrl: string | null;
  correctedImageUrl?: string | null;
  comparisonImageUrl: string | null;
  comparisonMetrics: ComparisonMetrics | null;
  diffReport: VisualDiffReport | null;
  correctionHistory?: CorrectionPassRecord[];
  croppedRegions?: CroppedReferenceRegion[];
  savedEntryId: string | null;
}

export interface ApiHealthStatus {
  ok: boolean;
  backendOnline?: boolean;
  apiKeyConfigured?: boolean;
  geminiConfigured: boolean;
  visionConnected: boolean;
  modelAvailable?: boolean;
  visionModel: string;
  visionError?: string | null;
  statusLabel?: string;
  imageGenerationConfigured?: boolean;
  imageGenerationAvailable: boolean;
  imageModel: string;
  imageModelSupported: boolean;
  imageModelSupportsMask?: boolean;
  imageModelRequiresPaidKey: boolean;
  quotaStatus: QuotaAvailabilityStatus;
  statusMessage?: string;
  model: string;
  maxPayloadMb: number;
  timeoutSeconds: number;
  retryPolicy: string;
}

export interface LoadedImageAsset {
  fileName: string;
  mimeType: string;
  base64: string;
  dataUrl: string;
  originalBlob?: Blob;
  originalDataUrl: string;
  originalMimeType: string;
  originalSizeBytes: number;
  previewDataUrl: string;
  imageHash?: string;
  spatialColorMap?: SpatialColorMap;
  width: number;
  height: number;
  originalWidth: number;
  originalHeight: number;
  wasResized: boolean;
  sizeBytes: number;
  aspectRatio: string;
}

export interface SampleShowcaseItem {
  id: string;
  title: string;
  category: string;
  imageUrl: string;
  aspectRatio: string;
  recommendedModel: TargetModel;
  summary: string;
}

export interface RegionalDeltaMetric {
  region: string;
  deltaE: number;
  pixelDiffPct: number;
}

export interface BoxComparisonDelta {
  id: string;
  label: string;
  kind: 'object' | 'text' | 'character';
  bounds: { x: number; y: number; width: number; height: number };
  regionSsim: number;
  regionDeltaE: number;
  regionEdgeIoU: number;
  regionPixelDiffPct: number;
  status: 'matched' | 'minor_drift' | 'divergent';
}

export interface ComparisonMetrics {
  ssim: number; // 0.000 - 1.000
  psnrDb: number; // dB
  meanDeltaE2000: number; // perceptual color delta (0 = identical)
  p95DeltaE2000: number;
  pixelDiffPct: number; // % of pixels exceeding Delta E > 5
  edgeSimilarityPct: number; // Sobel edge IoU / alignment %
  colorDistributionPct: number; // 0 - 100%
  spatialAlignmentPct: number; // 0 - 100%
  compositeSimilarityPct?: number; // 0 - 100% honest multi-metric index
  colorSimilarityPct?: number;
  textSimilarityPct?: number;
  compositionSimilarityPct?: number;
  characterSimilarityPct?: number;
  objectPositionSimilarityPct?: number;
  poseScorePct?: number;
  horizontalFlipDetected?: boolean;
  verticalFlipDetected?: boolean;
  orientationMatch?: boolean;
  mirroredSsim?: number;
  verticalMirroredSsim?: number;
  mirroredSpatialAlignmentPct?: number;
  normalVsMirroredDelta?: number;
  orientationCheckSummary?: string;
  leftRightBalanceOriginalPct?: number;
  leftRightBalanceGeneratedPct?: number;
  meanColorDelta: number; // 0 - 255
  brightnessDeltaPct?: number;
  saturationDeltaPct?: number;
  regionDeltas: RegionalDeltaMetric[];
  boxComparisonDeltas?: BoxComparisonDelta[];
  widthMatch: boolean;
  heightMatch: boolean;
  aspectMatch: boolean;
  generatedDims: string;
  originalDims: string;
  diffHeatmapDataUrl: string;
  correctionMaskDataUrl: string;
  metricsDisclaimer?: string;
}

export interface PrioritizedCorrectionItem {
  priority: number;
  category: string;
  issue: string;
  targetRegion?: string;
}

export interface OrientationMismatchReport {
  detected: boolean;
  flipDetected: boolean;
  expectedDirection: string;
  observedDirection: string;
  affectedRegion: string;
  reason: string;
  correctionDirective?: string;
}

export interface VisualDiffReport {
  summary: string;
  orientationMismatch?: OrientationMismatchReport;
  poseMismatches?: string[];
  structuralFindings: string[];
  spatialMismatches: string[];
  colorMismatches: string[];
  textMismatches: string[];
  characterMismatches?: string[];
  typographyReport?: string[];
  missingOrAddedElements: string[];
  ocrDiffSummary?: {
    matchedCount: number;
    missingTexts: string[];
    alteredTexts: string[];
    shiftedTexts: string[];
  };
  prioritizedCorrections?: PrioritizedCorrectionItem[];
  correctionPrompt: string;
}

export type AnalysisStageId =
  | 'uploading'
  | 'structure'
  | 'text_colors'
  | 'coordinates'
  | 'specification'
  | 'prompting'
  | 'comparing';
