import type {
  BoxComparisonDelta,
  ComparisonMetrics,
  RegionalDeltaMetric,
  StructuredVisualSpec,
} from '../types/promptvision';
import { deltaE2000, rgbToLab } from './pixelVision';

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Unable to decode comparison image.'));
    img.src = src;
  });
}

function computeSsim(
  lumA: Float32Array,
  lumB: Float32Array,
  width: number,
  height: number,
  x0 = 0,
  y0 = 0,
  x1 = width,
  y1 = height
): number {
  const C1 = (0.01 * 255) ** 2;
  const C2 = (0.03 * 255) ** 2;
  const boxW = x1 - x0;
  const boxH = y1 - y0;
  const win = Math.max(4, Math.min(8, boxW, boxH));

  let ssimSum = 0;
  let windows = 0;

  for (let wy = y0; wy <= y1 - win; wy += Math.max(2, Math.floor(win / 2))) {
    for (let wx = x0; wx <= x1 - win; wx += Math.max(2, Math.floor(win / 2))) {
      let meanA = 0;
      let meanB = 0;
      const n = win * win;

      for (let dy = 0; dy < win; dy++) {
        const rowOffset = (wy + dy) * width + wx;
        for (let dx = 0; dx < win; dx++) {
          meanA += lumA[rowOffset + dx];
          meanB += lumB[rowOffset + dx];
        }
      }
      meanA /= n;
      meanB /= n;

      let varA = 0;
      let varB = 0;
      let cov = 0;

      for (let dy = 0; dy < win; dy++) {
        const rowOffset = (wy + dy) * width + wx;
        for (let dx = 0; dx < win; dx++) {
          const da = lumA[rowOffset + dx] - meanA;
          const db = lumB[rowOffset + dx] - meanB;
          varA += da * da;
          varB += db * db;
          cov += da * db;
        }
      }

      varA /= Math.max(1, n - 1);
      varB /= Math.max(1, n - 1);
      cov /= Math.max(1, n - 1);

      const num = (2 * meanA * meanB + C1) * (2 * cov + C2);
      const den = (meanA * meanA + meanB * meanB + C1) * (varA + varB + C2);
      ssimSum += den > 0 ? num / den : 1;
      windows += 1;
    }
  }

  return windows > 0 ? Math.max(0, Math.min(1, ssimSum / windows)) : 0;
}

function computeColorDistributionPct(dataA: Uint8ClampedArray, dataB: Uint8ClampedArray): number {
  const bins = 512;
  const histA = new Float64Array(bins);
  const histB = new Float64Array(bins);
  const totalPixels = dataA.length / 4;

  for (let i = 0; i < dataA.length; i += 4) {
    const rA = dataA[i] >> 5;
    const gA = dataA[i + 1] >> 5;
    const bA = dataA[i + 2] >> 5;
    histA[(rA << 6) | (gA << 3) | bA] += 1;

    const rB = dataB[i] >> 5;
    const gB = dataB[i + 1] >> 5;
    const bB = dataB[i + 2] >> 5;
    histB[(rB << 6) | (gB << 3) | bB] += 1;
  }

  let overlap = 0;
  for (let b = 0; b < bins; b++) {
    overlap += Math.min(histA[b], histB[b]);
  }

  return Number(((overlap / totalPixels) * 100).toFixed(1));
}

function computeBoxEdgeIoU(
  lumA: Float32Array,
  lumB: Float32Array,
  width: number,
  height: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number
): number {
  const sx0 = Math.max(1, x0);
  const sy0 = Math.max(1, y0);
  const sx1 = Math.min(width - 1, x1);
  const sy1 = Math.min(height - 1, y1);
  let edgeIntersection = 0;
  let edgeUnion = 0;

  for (let y = sy0; y < sy1; y++) {
    for (let x = sx0; x < sx1; x++) {
      const idx = y * width + x;
      const gxA =
        -lumA[idx - width - 1] +
        lumA[idx - width + 1] -
        2 * lumA[idx - 1] +
        2 * lumA[idx + 1] -
        lumA[idx + width - 1] +
        lumA[idx + width + 1];
      const gyA =
        -lumA[idx - width - 1] -
        2 * lumA[idx - width] -
        lumA[idx - width + 1] +
        lumA[idx + width - 1] +
        2 * lumA[idx + width] +
        lumA[idx + width + 1];

      const gxB =
        -lumB[idx - width - 1] +
        lumB[idx - width + 1] -
        2 * lumB[idx - 1] +
        2 * lumB[idx + 1] -
        lumB[idx + width - 1] +
        lumB[idx + width + 1];
      const gyB =
        -lumB[idx - width - 1] -
        2 * lumB[idx - width] -
        lumB[idx - width + 1] +
        lumB[idx + width - 1] +
        2 * lumB[idx + width] +
        lumB[idx + width + 1];

      const isEdgeA = Math.hypot(gxA, gyA) > 75;
      const isEdgeB = Math.hypot(gxB, gyB) > 75;
      if (isEdgeA && isEdgeB) edgeIntersection += 1;
      if (isEdgeA || isEdgeB) edgeUnion += 1;
    }
  }

  return edgeUnion === 0 ? 100 : Number(((edgeIntersection / edgeUnion) * 100).toFixed(1));
}

function computeSpatialAndEdgeMetrics(
  lumA: Float32Array,
  lumB: Float32Array,
  width: number,
  height: number
): { spatialAlignmentPct: number; edgeSimilarityPct: number } {
  const grid = 4;
  const cellW = Math.floor(width / grid);
  const cellH = Math.floor(height / grid);
  const energyA = new Float64Array(grid * grid);
  const energyB = new Float64Array(grid * grid);

  let sumA = 0;
  let sumB = 0;
  let edgeIntersection = 0;
  let edgeUnion = 0;

  for (let gy = 0; gy < grid; gy++) {
    for (let gx = 0; gx < grid; gx++) {
      let eA = 0;
      let eB = 0;
      const startY = Math.max(1, gy * cellH);
      const endY = Math.min(height - 1, (gy + 1) * cellH);
      const startX = Math.max(1, gx * cellW);
      const endX = Math.min(width - 1, (gx + 1) * cellW);

      for (let y = startY; y < endY; y++) {
        for (let x = startX; x < endX; x++) {
          const idx = y * width + x;
          const gxA =
            -lumA[idx - width - 1] +
            lumA[idx - width + 1] -
            2 * lumA[idx - 1] +
            2 * lumA[idx + 1] -
            lumA[idx + width - 1] +
            lumA[idx + width + 1];
          const gyA =
            -lumA[idx - width - 1] -
            2 * lumA[idx - width] -
            lumA[idx - width + 1] +
            lumA[idx + width - 1] +
            2 * lumA[idx + width] +
            lumA[idx + width + 1];

          const gxB =
            -lumB[idx - width - 1] +
            lumB[idx - width + 1] -
            2 * lumB[idx - 1] +
            2 * lumB[idx + 1] -
            lumB[idx + width - 1] +
            lumB[idx + width + 1];
          const gyB =
            -lumB[idx - width - 1] -
            2 * lumB[idx - width] -
            lumB[idx - width + 1] +
            lumB[idx + width - 1] +
            2 * lumB[idx + width] +
            lumB[idx + width + 1];

          const magA = Math.hypot(gxA, gyA);
          const magB = Math.hypot(gxB, gyB);
          eA += magA;
          eB += magB;

          const isEdgeA = magA > 75;
          const isEdgeB = magB > 75;
          if (isEdgeA && isEdgeB) edgeIntersection += 1;
          if (isEdgeA || isEdgeB) edgeUnion += 1;
        }
      }
      const cellIdx = gy * grid + gx;
      energyA[cellIdx] = eA;
      energyB[cellIdx] = eB;
      sumA += eA;
      sumB += eB;
    }
  }

  let spatialAlignmentPct = 100;
  if (sumA > 0 && sumB > 0) {
    let overlap = 0;
    for (let i = 0; i < grid * grid; i++) {
      overlap += Math.min(energyA[i] / sumA, energyB[i] / sumB);
    }
    spatialAlignmentPct = Number((overlap * 100).toFixed(1));
  } else if (sumA !== sumB) {
    spatialAlignmentPct = 0;
  }

  const edgeSimilarityPct =
    edgeUnion === 0 ? 100 : Number(((edgeIntersection / edgeUnion) * 100).toFixed(1));

  return { spatialAlignmentPct, edgeSimilarityPct };
}

function flipLuminanceHorizontal(lum: Float32Array, width: number, height: number): Float32Array {
  const out = new Float32Array(lum.length);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      out[row + x] = lum[row + (width - 1 - x)];
    }
  }
  return out;
}

function flipLuminanceVertical(lum: Float32Array, width: number, height: number): Float32Array {
  const out = new Float32Array(lum.length);
  for (let y = 0; y < height; y++) {
    const srcRow = (height - 1 - y) * width;
    const dstRow = y * width;
    for (let x = 0; x < width; x++) {
      out[dstRow + x] = lum[srcRow + x];
    }
  }
  return out;
}

function flipBoxHorizontal(
  lum: Float32Array,
  width: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number
): Float32Array {
  const out = new Float32Array(lum);
  for (let y = y0; y < y1; y++) {
    const row = y * width;
    for (let x = x0; x < x1; x++) {
      const mirroredX = x0 + (x1 - 1 - x);
      out[row + x] = lum[row + mirroredX];
    }
  }
  return out;
}

function computeLeftSideEdgeBalancePct(
  lum: Float32Array,
  width: number,
  height: number
): number {
  let leftEnergy = 0;
  let rightEnergy = 0;
  const midX = Math.floor(width / 2);
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const idx = y * width + x;
      const gx =
        -lum[idx - width - 1] +
        lum[idx - width + 1] -
        2 * lum[idx - 1] +
        2 * lum[idx + 1] -
        lum[idx + width - 1] +
        lum[idx + width + 1];
      const gy =
        -lum[idx - width - 1] -
        2 * lum[idx - width] -
        lum[idx - width + 1] +
        lum[idx + width - 1] +
        2 * lum[idx + width] +
        lum[idx + width + 1];
      const mag = Math.hypot(gx, gy);
      if (x < midX) leftEnergy += mag;
      else rightEnergy += mag;
    }
  }
  const total = leftEnergy + rightEnergy;
  return total > 0 ? Number(((leftEnergy / total) * 100).toFixed(1)) : 50;
}

function buildHeatmapAndMaskDataUrls(
  deltaMap: Float32Array,
  width: number,
  height: number,
  forceSubjectBoxes?: Array<{ x: number; y: number; width: number; height: number }>
): { diffHeatmapDataUrl: string; correctionMaskDataUrl: string } {
  const heatCanvas = document.createElement('canvas');
  heatCanvas.width = width;
  heatCanvas.height = height;
  const heatCtx = heatCanvas.getContext('2d');

  const maskCanvas = document.createElement('canvas');
  maskCanvas.width = width;
  maskCanvas.height = height;
  const maskCtx = maskCanvas.getContext('2d');

  if (!heatCtx || !maskCtx) {
    return { diffHeatmapDataUrl: '', correctionMaskDataUrl: '' };
  }

  const heatOut = heatCtx.createImageData(width, height);
  const maskOut = maskCtx.createImageData(width, height);
  const hDst = heatOut.data;
  const mDst = maskOut.data;

  // Compute dilated binary mask (10+ Delta E needs targeted correction; black protects unchanged regions)
  const rawDivergent = new Uint8Array(width * height);
  for (let p = 0; p < deltaMap.length; p++) {
    rawDivergent[p] = deltaMap[p] > 10 ? 1 : 0;
  }

  if (forceSubjectBoxes && forceSubjectBoxes.length > 0) {
    for (const box of forceSubjectBoxes) {
      const leftPct = Math.max(0, box.x - box.width / 2 - 2);
      const topPct = Math.max(0, box.y - box.height / 2 - 2);
      const bx0 = Math.max(0, Math.floor((leftPct / 100) * width));
      const by0 = Math.max(0, Math.floor((topPct / 100) * height));
      const bx1 = Math.min(width, Math.ceil(((leftPct + box.width + 4) / 100) * width));
      const by1 = Math.min(height, Math.ceil(((topPct + box.height + 4) / 100) * height));
      for (let y = by0; y < by1; y++) {
        for (let x = bx0; x < bx1; x++) {
          rawDivergent[y * width + x] = 1;
        }
      }
    }
  }

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const p = y * width + x;
      const dE = deltaMap[p];
      const t = Math.min(1, dE / 42);

      let r = 16;
      let g = 28;
      let b = 48;
      if (t < 0.25) {
        const k = t / 0.25;
        r = Math.round(16 + k * 20);
        g = Math.round(28 + k * 90);
        b = Math.round(48 + k * 80);
      } else if (t < 0.6) {
        const k = (t - 0.25) / 0.35;
        r = Math.round(36 + k * 210);
        g = Math.round(118 + k * 80);
        b = Math.round(128 - k * 100);
      } else {
        const k = (t - 0.6) / 0.4;
        r = 248;
        g = Math.round(198 - k * 165);
        b = Math.round(28 + k * 95);
      }

      const i = p * 4;
      hDst[i] = r;
      hDst[i + 1] = g;
      hDst[i + 2] = b;
      hDst[i + 3] = 255;

      // 3x3 morphological dilation for clean edit mask
      let editPixel = rawDivergent[p];
      if (!editPixel) {
        for (let dy = -1; dy <= 1 && !editPixel; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= height) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx;
            if (nx >= 0 && nx < width && rawDivergent[ny * width + nx]) {
              editPixel = 1;
              break;
            }
          }
        }
      }
      const mVal = editPixel ? 255 : 0;
      mDst[i] = mVal;
      mDst[i + 1] = mVal;
      mDst[i + 2] = mVal;
      mDst[i + 3] = 255;
    }
  }

  heatCtx.putImageData(heatOut, 0, 0);
  maskCtx.putImageData(maskOut, 0, 0);

  return {
    diffHeatmapDataUrl: heatCanvas.toDataURL('image/png'),
    correctionMaskDataUrl: maskCanvas.toDataURL('image/png'),
  };
}

function computeRegionDeltas(
  deltaMap: Float32Array,
  width: number,
  height: number
): RegionalDeltaMetric[] {
  const sectors: Array<{
    region: string;
    x0: number;
    y0: number;
    x1: number;
    y1: number;
  }> = [
    { region: 'Top Header / Title Zone', x0: 0, y0: 0, x1: 1, y1: 0.25 },
    { region: 'Left Subject / Foreground', x0: 0, y0: 0.2, x1: 0.35, y1: 0.85 },
    { region: 'Center Layout / UI Buttons', x0: 0.32, y0: 0.22, x1: 0.68, y1: 0.82 },
    { region: 'Right Panel / Display', x0: 0.65, y0: 0.2, x1: 1, y1: 0.85 },
    { region: 'Bottom Foreground / Footer', x0: 0, y0: 0.78, x1: 1, y1: 1 },
  ];

  return sectors.map((sec) => {
    const sx0 = Math.floor(sec.x0 * width);
    const sy0 = Math.floor(sec.y0 * height);
    const sx1 = Math.ceil(sec.x1 * width);
    const sy1 = Math.ceil(sec.y1 * height);

    let sum = 0;
    let diffCount = 0;
    let total = 0;
    for (let y = sy0; y < sy1; y++) {
      for (let x = sx0; x < sx1; x++) {
        const dE = deltaMap[y * width + x];
        sum += dE;
        if (dE > 5) diffCount++;
        total++;
      }
    }
    return {
      region: sec.region,
      deltaE: total > 0 ? Number((sum / total).toFixed(1)) : 0,
      pixelDiffPct: total > 0 ? Number(((diffCount / total) * 100).toFixed(1)) : 0,
    };
  });
}

function computeBoxComparisonDeltas(
  spec: StructuredVisualSpec | undefined,
  deltaMap: Float32Array,
  lumA: Float32Array,
  lumB: Float32Array,
  width: number,
  height: number
): BoxComparisonDelta[] {
  if (!spec) return [];
  const tasks: Array<{
    id: string;
    label: string;
    kind: BoxComparisonDelta['kind'];
    pos: { x: number; y: number; width: number; height: number };
  }> = [];

  for (const ch of spec.characterIdentities || []) {
    tasks.push({
      id: `char-${ch.id}`,
      label: ch.name,
      kind: 'character',
      pos: ch.position,
    });
  }
  for (const obj of (spec.objects || []).slice(0, 12)) {
    tasks.push({
      id: `obj-${obj.id}`,
      label: obj.name,
      kind: 'object',
      pos: obj.position,
    });
  }
  for (const txt of (spec.textElements || []).slice(0, 12)) {
    tasks.push({
      id: `txt-${txt.content.slice(0, 24)}`,
      label: txt.content,
      kind: 'text',
      pos: txt.position,
    });
  }

  return tasks.map((task) => {
    const leftPct = Math.max(0, task.pos.x - task.pos.width / 2);
    const topPct = Math.max(0, task.pos.y - task.pos.height / 2);
    const x0 = Math.max(0, Math.floor((leftPct / 100) * width));
    const y0 = Math.max(0, Math.floor((topPct / 100) * height));
    const x1 = Math.min(width, Math.max(x0 + 6, Math.ceil(((leftPct + task.pos.width) / 100) * width)));
    const y1 = Math.min(height, Math.max(y0 + 6, Math.ceil(((topPct + task.pos.height) / 100) * height)));

    let sumDE = 0;
    let diffCount = 0;
    let total = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const dE = deltaMap[y * width + x];
        sumDE += dE;
        if (dE > 6) diffCount++;
        total++;
      }
    }

    const regionSsim = Number(computeSsim(lumA, lumB, width, height, x0, y0, x1, y1).toFixed(3));
    const regionEdgeIoU = computeBoxEdgeIoU(lumA, lumB, width, height, x0, y0, x1, y1);
    const regionDeltaE = total > 0 ? Number((sumDE / total).toFixed(1)) : 0;
    const regionPixelDiffPct = total > 0 ? Number(((diffCount / total) * 100).toFixed(1)) : 0;

    const status: BoxComparisonDelta['status'] =
      regionPixelDiffPct <= 12 && regionSsim >= 0.85
        ? 'matched'
        : regionPixelDiffPct <= 35 && regionSsim >= 0.62
        ? 'minor_drift'
        : 'divergent';

    return {
      id: task.id,
      label: task.label,
      kind: task.kind,
      bounds: {
        x: Number(leftPct.toFixed(1)),
        y: Number(topPct.toFixed(1)),
        width: Number(task.pos.width.toFixed(1)),
        height: Number(task.pos.height.toFixed(1)),
      },
      regionSsim,
      regionDeltaE,
      regionEdgeIoU,
      regionPixelDiffPct,
      status,
    };
  });
}

export async function computeVisualComparisonMetrics(
  originalSrc: string,
  generatedSrc: string,
  structuredSpec?: StructuredVisualSpec,
  ocrDiffSummary?: {
    matchedCount: number;
    missingTexts: string[];
    alteredTexts: string[];
    shiftedTexts: string[];
  }
): Promise<ComparisonMetrics> {
  const [imgA, imgB] = await Promise.all([loadImage(originalSrc), loadImage(generatedSrc)]);

  const sampleW = 240;
  const sampleH = 160;

  const canvasA = document.createElement('canvas');
  const canvasB = document.createElement('canvas');
  canvasA.width = sampleW;
  canvasA.height = sampleH;
  canvasB.width = sampleW;
  canvasB.height = sampleH;

  const ctxA = canvasA.getContext('2d');
  const ctxB = canvasB.getContext('2d');
  if (!ctxA || !ctxB) {
    throw new Error('Canvas 2D context is unavailable.');
  }

  ctxA.drawImage(imgA, 0, 0, sampleW, sampleH);
  ctxB.drawImage(imgB, 0, 0, sampleW, sampleH);

  const dataA = ctxA.getImageData(0, 0, sampleW, sampleH).data;
  const dataB = ctxB.getImageData(0, 0, sampleW, sampleH).data;

  const pixelCount = sampleW * sampleH;
  const lumA = new Float32Array(pixelCount);
  const lumB = new Float32Array(pixelCount);
  const deltaMap = new Float32Array(pixelCount);

  let mseSum = 0;
  let deltaSum = 0;
  let deltaESum = 0;
  let diffPixelCount = 0;
  let lumSumA = 0;
  let lumSumB = 0;
  let satSumA = 0;
  let satSumB = 0;

  for (let p = 0; p < pixelCount; p++) {
    const i = p * 4;
    const rA = dataA[i];
    const gA = dataA[i + 1];
    const bA = dataA[i + 2];

    const rB = dataB[i];
    const gB = dataB[i + 1];
    const bB = dataB[i + 2];

    const lA = 0.299 * rA + 0.587 * gA + 0.114 * bA;
    const lB = 0.299 * rB + 0.587 * gB + 0.114 * bB;
    lumA[p] = lA;
    lumB[p] = lB;
    lumSumA += lA;
    lumSumB += lB;

    const maxA = Math.max(rA, gA, bA);
    const minA = Math.min(rA, gA, bA);
    const maxB = Math.max(rB, gB, bB);
    const minB = Math.min(rB, gB, bB);
    satSumA += maxA > 0 ? (maxA - minA) / maxA : 0;
    satSumB += maxB > 0 ? (maxB - minB) / maxB : 0;

    const dr = rA - rB;
    const dg = gA - gB;
    const db = bA - bB;

    mseSum += (dr * dr + dg * dg + db * db) / 3;
    deltaSum += (Math.abs(dr) + Math.abs(dg) + Math.abs(db)) / 3;

    const dE =
      dr === 0 && dg === 0 && db === 0
        ? 0
        : deltaE2000(rgbToLab(rA, gA, bA), rgbToLab(rB, gB, bB));
    deltaMap[p] = dE;
    deltaESum += dE;
    if (dE > 5) diffPixelCount += 1;
  }

  const sortedDelta = Float32Array.from(deltaMap).sort();
  const p95DeltaE2000 = Number(
    sortedDelta[Math.min(pixelCount - 1, Math.floor(pixelCount * 0.95))].toFixed(1)
  );
  const meanDeltaE2000 = Number((deltaESum / pixelCount).toFixed(1));
  const pixelDiffPct = Number(((diffPixelCount / pixelCount) * 100).toFixed(1));

  const mse = mseSum / pixelCount;
  const psnrDb = mse <= 1e-6 ? 99.9 : Number((10 * Math.log10((255 * 255) / mse)).toFixed(2));
  const ssim = Number(computeSsim(lumA, lumB, sampleW, sampleH).toFixed(3));
  const colorDistributionPct = computeColorDistributionPct(dataA, dataB);
  const { spatialAlignmentPct, edgeSimilarityPct } = computeSpatialAndEdgeMetrics(
    lumA,
    lumB,
    sampleW,
    sampleH
  );
  const meanColorDelta = Number((deltaSum / pixelCount).toFixed(1));
  const brightnessDeltaPct = Number(
    (((lumSumB - lumSumA) / Math.max(1, pixelCount * 255)) * 100).toFixed(1)
  );
  const saturationDeltaPct = Number(
    (((satSumB - satSumA) / Math.max(1, pixelCount)) * 100).toFixed(1)
  );
  const regionDeltas = computeRegionDeltas(deltaMap, sampleW, sampleH);
  const boxComparisonDeltas = computeBoxComparisonDeltas(
    structuredSpec,
    deltaMap,
    lumA,
    lumB,
    sampleW,
    sampleH
  );
  const lumBFlippedX = flipLuminanceHorizontal(lumB, sampleW, sampleH);
  const lumBFlippedY = flipLuminanceVertical(lumB, sampleW, sampleH);
  const mirroredSsim = Number(computeSsim(lumA, lumBFlippedX, sampleW, sampleH).toFixed(3));
  const verticalMirroredSsim = Number(computeSsim(lumA, lumBFlippedY, sampleW, sampleH).toFixed(3));
  const {
    spatialAlignmentPct: mirroredSpatialAlignmentPct,
    edgeSimilarityPct: mirroredEdgeSimilarityPct,
  } = computeSpatialAndEdgeMetrics(lumA, lumBFlippedX, sampleW, sampleH);

  const leftRightBalanceOriginalPct = computeLeftSideEdgeBalancePct(lumA, sampleW, sampleH);
  const leftRightBalanceGeneratedPct = computeLeftSideEdgeBalancePct(lumB, sampleW, sampleH);

  // Check primary subject/character boxes specifically for local horizontal flipping (even if background did not flip)
  let subjectBoxFlipDetected = false;
  const subjectBoxes: Array<{ x: number; y: number; width: number; height: number }> = [
    ...(structuredSpec?.characterIdentities || []).map((c) => c.position),
    ...(structuredSpec?.objects || [])
      .filter((o) => (o.importance === 'critical' || o.importance === 'high') && o.position.width >= 18)
      .slice(0, 2)
      .map((o) => o.position),
  ];

  for (const pos of subjectBoxes) {
    const leftPct = Math.max(0, pos.x - pos.width / 2);
    const topPct = Math.max(0, pos.y - pos.height / 2);
    const x0 = Math.max(0, Math.floor((leftPct / 100) * sampleW));
    const y0 = Math.max(0, Math.floor((topPct / 100) * sampleH));
    const x1 = Math.min(sampleW, Math.max(x0 + 12, Math.ceil(((leftPct + pos.width) / 100) * sampleW)));
    const y1 = Math.min(sampleH, Math.max(y0 + 12, Math.ceil(((topPct + pos.height) / 100) * sampleH)));
    const boxNormalSsim = computeSsim(lumA, lumB, sampleW, sampleH, x0, y0, x1, y1);
    const boxNormalEdge = computeBoxEdgeIoU(lumA, lumB, sampleW, sampleH, x0, y0, x1, y1);
    const localFlipped = flipBoxHorizontal(lumB, sampleW, x0, y0, x1, y1);
    const boxFlippedSsim = computeSsim(lumA, localFlipped, sampleW, sampleH, x0, y0, x1, y1);
    const boxFlippedEdge = computeBoxEdgeIoU(lumA, localFlipped, sampleW, sampleH, x0, y0, x1, y1);

    if (
      boxNormalSsim < 0.86 &&
      (boxFlippedSsim > boxNormalSsim + 0.04 ||
        (boxFlippedEdge > boxNormalEdge + 5 && boxFlippedSsim >= boxNormalSsim - 0.01))
    ) {
      subjectBoxFlipDetected = true;
      break;
    }
  }

  const globalFlipDetected =
    ssim < 0.91 &&
    (mirroredSsim > ssim + 0.035 ||
      (mirroredSpatialAlignmentPct > spatialAlignmentPct + 5.5 && mirroredSsim >= ssim - 0.015) ||
      (mirroredEdgeSimilarityPct > edgeSimilarityPct + 5.5 && mirroredSsim >= ssim - 0.01));

  const horizontalFlipDetected = globalFlipDetected || subjectBoxFlipDetected;
  const verticalFlipDetected = verticalMirroredSsim > ssim + 0.06 && ssim < 0.9;
  const orientationMatch = !horizontalFlipDetected && !verticalFlipDetected;
  const normalVsMirroredDelta = Number((ssim - mirroredSsim).toFixed(3));

  const orientationCheckSummary = horizontalFlipDetected
    ? `Horizontal flip/mirror detected (Normal SSIM ${ssim.toFixed(3)} vs Mirrored SSIM ${mirroredSsim.toFixed(3)}; Normal Spatial ${spatialAlignmentPct}% vs Mirrored ${mirroredSpatialAlignmentPct}%). Subject direction is reversed.`
    : verticalFlipDetected
    ? `Vertical inversion detected (Normal SSIM ${ssim.toFixed(3)} vs Vertically Mirrored SSIM ${verticalMirroredSsim.toFixed(3)}).`
    : `Orientation aligned with original reference (Normal SSIM ${ssim.toFixed(3)} vs Mirrored SSIM ${mirroredSsim.toFixed(3)}).`;

  const { diffHeatmapDataUrl, correctionMaskDataUrl } = buildHeatmapAndMaskDataUrls(
    deltaMap,
    sampleW,
    sampleH,
    horizontalFlipDetected || verticalFlipDetected ? subjectBoxes : undefined
  );

  const arA = imgA.naturalWidth / Math.max(1, imgA.naturalHeight);
  const arB = imgB.naturalWidth / Math.max(1, imgB.naturalHeight);
  const aspectMatch = Math.abs(arA - arB) < 0.03;

  // Sub-scores computed mathematically without fake inflation
  const deltaEAccuracyPct = Math.max(0, Math.min(100, 100 - meanDeltaE2000 * 2.2));
  const colorSimilarityPct = Number(
    (colorDistributionPct * 0.6 + deltaEAccuracyPct * 0.4).toFixed(1)
  );

  const rawCompositionPct =
    ssim * 100 * 0.45 + spatialAlignmentPct * 0.35 + edgeSimilarityPct * 0.2;
  const compositionSimilarityPct = Number(
    (orientationMatch ? rawCompositionPct : Math.min(44, rawCompositionPct * 0.55)).toFixed(1)
  );

  const objBoxes = boxComparisonDeltas.filter((b) => b.kind === 'object');
  const charBoxes = boxComparisonDeltas.filter((b) => b.kind === 'character');
  const textBoxes = boxComparisonDeltas.filter((b) => b.kind === 'text');

  const boxScore = (b: BoxComparisonDelta) =>
    b.regionSsim * 100 * 0.5 + b.regionEdgeIoU * 0.3 + Math.max(0, 100 - b.regionPixelDiffPct) * 0.2;

  const objectPositionSimilarityPct =
    objBoxes.length > 0
      ? Number((objBoxes.reduce((acc, b) => acc + boxScore(b), 0) / objBoxes.length).toFixed(1))
      : Number((spatialAlignmentPct * 0.65 + edgeSimilarityPct * 0.35).toFixed(1));

  const rawCharacterPct =
    charBoxes.length > 0
      ? charBoxes.reduce((acc, b) => acc + boxScore(b), 0) / charBoxes.length
      : compositionSimilarityPct;
  const characterSimilarityPct = Number(
    (orientationMatch ? rawCharacterPct : Math.min(30, rawCharacterPct * 0.45)).toFixed(1)
  );

  const poseScorePct = Number(
    (orientationMatch
      ? charBoxes.length > 0
        ? rawCharacterPct * 0.65 + edgeSimilarityPct * 0.35
        : ssim * 100 * 0.5 + edgeSimilarityPct * 0.5
      : Math.min(22, ssim * 30)
    ).toFixed(1)
  );

  let textSimilarityPct =
    textBoxes.length > 0
      ? Number((textBoxes.reduce((acc, b) => acc + boxScore(b), 0) / textBoxes.length).toFixed(1))
      : Number(edgeSimilarityPct.toFixed(1));
  if (ocrDiffSummary) {
    const totalOcr =
      ocrDiffSummary.matchedCount +
      ocrDiffSummary.missingTexts.length +
      ocrDiffSummary.alteredTexts.length +
      ocrDiffSummary.shiftedTexts.length;
    if (totalOcr > 0) {
      const ocrRate = (ocrDiffSummary.matchedCount / totalOcr) * 100;
      textSimilarityPct = Number((ocrRate * 0.65 + textSimilarityPct * 0.35).toFixed(1));
    }
  }

  const rawComposite =
    ssim * 100 * 0.4 +
    edgeSimilarityPct * 0.2 +
    spatialAlignmentPct * 0.2 +
    colorSimilarityPct * 0.2;
  // Rule: A high overall similarity score must NEVER hide an incorrect subject orientation or flip
  const compositeSimilarityPct = !orientationMatch
    ? Number(Math.min(46.0, rawComposite * 0.6).toFixed(1))
    : pixelDiffPct <= 0.1 && ssim >= 0.995
    ? 100
    : Number(Math.min(99.4, Math.max(0, rawComposite)).toFixed(1));

  return {
    ssim,
    psnrDb,
    meanDeltaE2000,
    p95DeltaE2000,
    pixelDiffPct,
    edgeSimilarityPct,
    colorDistributionPct,
    spatialAlignmentPct,
    compositeSimilarityPct,
    colorSimilarityPct,
    textSimilarityPct,
    compositionSimilarityPct,
    characterSimilarityPct,
    objectPositionSimilarityPct,
    poseScorePct,
    horizontalFlipDetected,
    verticalFlipDetected,
    orientationMatch,
    mirroredSsim,
    verticalMirroredSsim,
    mirroredSpatialAlignmentPct,
    normalVsMirroredDelta,
    orientationCheckSummary,
    leftRightBalanceOriginalPct,
    leftRightBalanceGeneratedPct,
    meanColorDelta,
    brightnessDeltaPct,
    saturationDeltaPct,
    regionDeltas,
    boxComparisonDeltas,
    widthMatch: imgA.naturalWidth === imgB.naturalWidth,
    heightMatch: imgA.naturalHeight === imgB.naturalHeight,
    aspectMatch,
    originalDims: `${imgA.naturalWidth} × ${imgA.naturalHeight} px`,
    generatedDims: `${imgB.naturalWidth} × ${imgB.naturalHeight} px`,
    diffHeatmapDataUrl,
    correctionMaskDataUrl,
    metricsDisclaimer:
      'Metrics are mathematical CV approximations (SSIM, mirrored-SSIM flip detection, CIEDE2000, Sobel edge IoU, OCR). Any detected horizontal/vertical mirroring automatically caps the composite score and blocks Verified status.',
  };
}

export async function alignAndPreserveOriginalTextPixels(params: {
  originalSrc: string;
  generatedSrc: string;
  targetWidth: number;
  targetHeight: number;
  textElements: StructuredVisualSpec['textElements'];
  preserveTextPixels: boolean;
}): Promise<{ dataUrl: string; width: number; height: number; resizedToOriginal: boolean; preservedBoxesCount: number }> {
  const { originalSrc, generatedSrc, targetWidth, targetHeight, textElements, preserveTextPixels } = params;
  const [origImg, genImg] = await Promise.all([loadImage(originalSrc), loadImage(generatedSrc)]);

  const w = Math.max(64, targetWidth || origImg.naturalWidth || genImg.naturalWidth);
  const h = Math.max(64, targetHeight || origImg.naturalHeight || genImg.naturalHeight);
  const resizedToOriginal = genImg.naturalWidth !== w || genImg.naturalHeight !== h;

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Canvas 2D context is unavailable for text pixel retention.');
  }

  // Draw generated artwork aligned to original canvas dimensions
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(genImg, 0, 0, w, h);

  let preservedBoxesCount = 0;
  if (preserveTextPixels && textElements.length > 0) {
    for (const txt of textElements) {
      if (txt.preserveOriginalPixels === false) continue;
      const leftPct = Math.max(0, txt.position.x - txt.position.width / 2);
      const topPct = Math.max(0, txt.position.y - txt.position.height / 2);
      const bx = Math.floor((leftPct / 100) * w);
      const by = Math.floor((topPct / 100) * h);
      const bw = Math.max(8, Math.min(w - bx, Math.ceil((txt.position.width / 100) * w)));
      const bh = Math.max(8, Math.min(h - by, Math.ceil((txt.position.height / 100) * h)));

      const sx = Math.floor((leftPct / 100) * origImg.naturalWidth);
      const sy = Math.floor((topPct / 100) * origImg.naturalHeight);
      const sw = Math.max(8, Math.min(origImg.naturalWidth - sx, Math.ceil((txt.position.width / 100) * origImg.naturalWidth)));
      const sh = Math.max(8, Math.min(origImg.naturalHeight - sy, Math.ceil((txt.position.height / 100) * origImg.naturalHeight)));

      ctx.save();
      ctx.beginPath();
      ctx.roundRect(bx, by, bw, bh, 4);
      ctx.clip();
      ctx.drawImage(origImg, sx, sy, sw, sh, bx, by, bw, bh);
      ctx.restore();
      preservedBoxesCount += 1;
    }
  }

  return {
    dataUrl: canvas.toDataURL('image/png'),
    width: w,
    height: h,
    resizedToOriginal,
    preservedBoxesCount,
  };
}
