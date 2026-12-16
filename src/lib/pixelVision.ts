import type {
  CharacterIdentitySpec,
  ColorMapBuckets,
  CroppedReferenceRegion,
  HsvColorValue,
  LogicalImageRegion,
  SampledPixelInfo,
  SpatialColorMap,
  SpatialRegionColor,
  StructuredObjectSpec,
  StructuredTypographySpec,
  StructuredVisualSpec,
} from '../types/promptvision';

export function rgbToHex(r: number, g: number, b: number): string {
  const clamp = (n: number) => Math.max(0, Math.min(255, Math.round(n)));
  return (
    '#' +
    [clamp(r), clamp(g), clamp(b)]
      .map((c) => c.toString(16).padStart(2, '0').toUpperCase())
      .join('')
  );
}

export function rgbToHsv(r: number, g: number, b: number): HsvColorValue {
  const rn = Math.max(0, Math.min(255, r)) / 255;
  const gn = Math.max(0, Math.min(255, g)) / 255;
  const bn = Math.max(0, Math.min(255, b)) / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const d = max - min;

  let h = 0;
  if (d !== 0) {
    if (max === rn) {
      h = ((gn - bn) / d) % 6;
    } else if (max === gn) {
      h = (bn - rn) / d + 2;
    } else {
      h = (rn - gn) / d + 4;
    }
    h = Math.round(h * 60);
    if (h < 0) h += 360;
  }

  const s = max === 0 ? 0 : Math.round((d / max) * 100);
  const v = Math.round(max * 100);
  return {
    h,
    s,
    v,
    formatted: `hsv(${h}°, ${s}%, ${v}%)`,
  };
}

export function rgbToLab(r: number, g: number, b: number): { l: number; a: number; b: number } {
  let sr = r / 255;
  let sg = g / 255;
  let sb = b / 255;

  sr = sr > 0.04045 ? Math.pow((sr + 0.055) / 1.055, 2.4) : sr / 12.92;
  sg = sg > 0.04045 ? Math.pow((sg + 0.055) / 1.055, 2.4) : sg / 12.92;
  sb = sb > 0.04045 ? Math.pow((sb + 0.055) / 1.055, 2.4) : sb / 12.92;

  const x = (sr * 0.4124564 + sg * 0.3575761 + sb * 0.1804375) / 0.95047;
  const y = (sr * 0.2126729 + sg * 0.7151522 + sb * 0.072175) / 1.0;
  const z = (sr * 0.0193339 + sg * 0.119192 + sb * 0.9503041) / 1.08883;

  const f = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x);
  const fy = f(y);
  const fz = f(z);

  return {
    l: 116 * fy - 16,
    a: 500 * (fx - fy),
    b: 200 * (fy - fz),
  };
}

// Perceptual CIEDE2000 (Delta E 2000)
export function deltaE2000(
  lab1: { l: number; a: number; b: number },
  lab2: { l: number; a: number; b: number }
): number {
  const rad = Math.PI / 180;
  const deg = 180 / Math.PI;

  const C1 = Math.hypot(lab1.a, lab1.b);
  const C2 = Math.hypot(lab2.a, lab2.b);
  const Cbar = (C1 + C2) / 2;
  const Cbar7 = Math.pow(Cbar, 7);
  const G = 0.5 * (1 - Math.sqrt(Cbar7 / (Cbar7 + Math.pow(25, 7))));

  const a1p = (1 + G) * lab1.a;
  const a2p = (1 + G) * lab2.a;
  const C1p = Math.hypot(a1p, lab1.b);
  const C2p = Math.hypot(a2p, lab2.b);

  const h1p = C1p === 0 ? 0 : (Math.atan2(lab1.b, a1p) * deg + 360) % 360;
  const h2p = C2p === 0 ? 0 : (Math.atan2(lab2.b, a2p) * deg + 360) % 360;

  const dLp = lab2.l - lab1.l;
  const dCp = C2p - C1p;

  let dhp = 0;
  if (C1p * C2p !== 0) {
    if (Math.abs(h2p - h1p) <= 180) {
      dhp = h2p - h1p;
    } else if (h2p - h1p > 180) {
      dhp = h2p - h1p - 360;
    } else {
      dhp = h2p - h1p + 360;
    }
  }
  const dHp = 2 * Math.sqrt(C1p * C2p) * Math.sin((dhp / 2) * rad);

  const Lbarp = (lab1.l + lab2.l) / 2;
  const Cbarp = (C1p + C2p) / 2;

  let hbarp = h1p + h2p;
  if (C1p * C2p !== 0) {
    if (Math.abs(h1p - h2p) <= 180) {
      hbarp = (h1p + h2p) / 2;
    } else if (h1p + h2p < 360) {
      hbarp = (h1p + h2p + 360) / 2;
    } else {
      hbarp = (h1p + h2p - 360) / 2;
    }
  }

  const T =
    1 -
    0.17 * Math.cos((hbarp - 30) * rad) +
    0.24 * Math.cos(2 * hbarp * rad) +
    0.32 * Math.cos((3 * hbarp + 6) * rad) -
    0.2 * Math.cos((4 * hbarp - 63) * rad);

  const dTheta = 30 * Math.exp(-Math.pow((hbarp - 275) / 25, 2));
  const Cbarp7 = Math.pow(Cbarp, 7);
  const Rc = 2 * Math.sqrt(Cbarp7 / (Cbarp7 + Math.pow(25, 7)));

  const L50 = Math.pow(Lbarp - 50, 2);
  const Sl = 1 + (0.015 * L50) / Math.sqrt(20 + L50);
  const Sc = 1 + 0.045 * Cbarp;
  const Sh = 1 + 0.015 * Cbarp * T;
  const Rt = -Math.sin(2 * dTheta * rad) * Rc;

  return Math.sqrt(
    Math.pow(dLp / Sl, 2) +
      Math.pow(dCp / Sc, 2) +
      Math.pow(dHp / Sh, 2) +
      Rt * (dCp / Sc) * (dHp / Sh)
  );
}

interface QuantizedBin {
  rSum: number;
  gSum: number;
  bSum: number;
  count: number;
}

function getDominantColorInBounds(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  bounds: { x: number; y: number; width: number; height: number }
): { hex: string; rgb: string; hsv: string; r: number; g: number; b: number } {
  const x0 = Math.max(0, Math.floor((bounds.x / 100) * width));
  const y0 = Math.max(0, Math.floor((bounds.y / 100) * height));
  const x1 = Math.min(width, Math.ceil(((bounds.x + bounds.width) / 100) * width));
  const y1 = Math.min(height, Math.ceil(((bounds.y + bounds.height) / 100) * height));

  const bins = new Map<number, QuantizedBin>();
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const idx = (y * width + x) * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];
      const key = ((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4);
      const entry = bins.get(key);
      if (entry) {
        entry.rSum += r;
        entry.gSum += g;
        entry.bSum += b;
        entry.count += 1;
      } else {
        bins.set(key, { rSum: r, gSum: g, bSum: b, count: 1 });
      }
    }
  }

  let best: QuantizedBin | null = null;
  for (const b of bins.values()) {
    if (!best || b.count > best.count) best = b;
  }

  if (!best || best.count === 0) {
    return {
      hex: '#14141E',
      rgb: 'rgb(20, 20, 30)',
      hsv: rgbToHsv(20, 20, 30).formatted,
      r: 20,
      g: 20,
      b: 30,
    };
  }
  const r = Math.round(best.rSum / best.count);
  const g = Math.round(best.gSum / best.count);
  const b = Math.round(best.bSum / best.count);
  return {
    hex: rgbToHex(r, g, b),
    rgb: `rgb(${r}, ${g}, ${b})`,
    hsv: rgbToHsv(r, g, b).formatted,
    r,
    g,
    b,
  };
}

function uniqueHexList(items: string[], max = 6): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of items) {
    const clean = item.trim();
    if (!clean) continue;
    const key = clean.toUpperCase();
    if (!seen.has(key)) {
      seen.add(key);
      out.push(clean);
    }
    if (out.length >= max) break;
  }
  return out;
}

export function extractSpatialColorMapFromImage(img: HTMLImageElement): SpatialColorMap {
  const sampleW = 192;
  const sampleH = 128;
  const canvas = document.createElement('canvas');
  canvas.width = sampleW;
  canvas.height = sampleH;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return {
      regions: [],
      gradient: { direction: 'top-to-bottom', stops: [] },
      sampledAt: new Date().toISOString(),
    };
  }

  ctx.drawImage(img, 0, 0, sampleW, sampleH);
  const data = ctx.getImageData(0, 0, sampleW, sampleH).data;

  const regionDefs: Array<{
    region: string;
    role: SpatialRegionColor['role'];
    bounds: { x: number; y: number; width: number; height: number };
  }> = [
    { region: 'Main Background (Top Header)', role: 'background', bounds: { x: 5, y: 0, width: 90, height: 18 } },
    { region: 'Left Backdrop / Feature Zone', role: 'secondary_background', bounds: { x: 0, y: 20, width: 28, height: 60 } },
    { region: 'Center Layout Zone', role: 'primary', bounds: { x: 30, y: 22, width: 40, height: 55 } },
    { region: 'Right Panel / Display Zone', role: 'primary', bounds: { x: 70, y: 20, width: 30, height: 60 } },
    { region: 'Bottom Foreground / Floor', role: 'secondary_background', bounds: { x: 5, y: 80, width: 90, height: 20 } },
  ];

  const regions: SpatialRegionColor[] = regionDefs.map((def) => {
    const c = getDominantColorInBounds(data, sampleW, sampleH, def.bounds);
    return {
      region: def.region,
      hex: c.hex,
      rgb: c.rgb,
      hsv: c.hsv,
      role: def.role,
      bounds: def.bounds,
    };
  });

  // Compute global statistics + brightest glow, highlight, shadow, and neon border accents
  let glowR = 0;
  let glowG = 0;
  let glowB = 0;
  let glowCount = 0;

  let hiR = 0;
  let hiG = 0;
  let hiB = 0;
  let hiCount = 0;

  let shadR = 0;
  let shadG = 0;
  let shadB = 0;
  let shadCount = 0;

  let totalLum = 0;
  let totalSat = 0;
  let totalWarmDelta = 0;
  let lumSqSum = 0;
  const totalPixels = sampleW * sampleH;

  const borderBins = new Map<number, QuantizedBin>();

  for (let y = 0; y < sampleH; y++) {
    for (let x = 0; x < sampleW; x++) {
      const idx = (y * sampleW + x) * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      const sat = maxC > 0 ? (maxC - minC) / maxC : 0;

      totalLum += lum;
      lumSqSum += lum * lum;
      totalSat += sat;
      totalWarmDelta += r - b;

      if (lum > 185 && sat > 0.28) {
        glowR += r;
        glowG += g;
        glowB += b;
        glowCount++;
      } else if (lum > 220) {
        hiR += r;
        hiG += g;
        hiB += b;
        hiCount++;
      } else if (lum < 34) {
        shadR += r;
        shadG += g;
        shadB += b;
        shadCount++;
      }

      if (y < sampleH - 1 && x < sampleW - 1) {
        const rightIdx = (y * sampleW + (x + 1)) * 4;
        const downIdx = ((y + 1) * sampleW + x) * 4;
        const edgeMag =
          Math.abs(r - data[rightIdx]) +
          Math.abs(g - data[rightIdx + 1]) +
          Math.abs(b - data[rightIdx + 2]) +
          Math.abs(r - data[downIdx]) +
          Math.abs(g - data[downIdx + 1]) +
          Math.abs(b - data[downIdx + 2]);

        if (edgeMag > 160 && sat > 0.35 && lum > 70) {
          const key = ((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4);
          const existing = borderBins.get(key);
          if (existing) {
            existing.rSum += r;
            existing.gSum += g;
            existing.bSum += b;
            existing.count += 1;
          } else {
            borderBins.set(key, { rSum: r, gSum: g, bSum: b, count: 1 });
          }
        }
      }
    }
  }

  const meanLum = totalLum / totalPixels;
  const varianceLum = Math.max(0, lumSqSum / totalPixels - meanLum * meanLum);
  const stdLum = Math.sqrt(varianceLum);
  const brightnessPct = Math.round((meanLum / 255) * 100);
  const saturationPct = Math.round((totalSat / totalPixels) * 100);
  const contrastPct = Math.min(100, Math.round((stdLum / 80) * 100));
  const avgWarmDelta = totalWarmDelta / totalPixels;
  const colorTemperature: 'cool' | 'neutral' | 'warm' =
    avgWarmDelta < -10 ? 'cool' : avgWarmDelta > 10 ? 'warm' : 'neutral';
  const glowIntensityPct = Number(
    Math.min(100, (glowCount / Math.max(1, totalPixels)) * 400).toFixed(1)
  );
  const shadowOpacityPct = Number(
    Math.min(100, (shadCount / Math.max(1, totalPixels)) * 220).toFixed(1)
  );

  const glowColors: string[] = [];
  if (glowCount > 0) {
    const gr = Math.round(glowR / glowCount);
    const gg = Math.round(glowG / glowCount);
    const gb = Math.round(glowB / glowCount);
    const gHex = rgbToHex(gr, gg, gb);
    glowColors.push(gHex);
    regions.push({
      region: 'Neon Glow Pixels',
      hex: gHex,
      rgb: `rgb(${gr}, ${gg}, ${gb})`,
      hsv: rgbToHsv(gr, gg, gb).formatted,
      role: 'glow',
      bounds: { x: 0, y: 0, width: 100, height: 100 },
      coveragePct: Number(((glowCount / totalPixels) * 100).toFixed(1)),
      opacityPct: glowIntensityPct,
    });
  }

  const highlightColors: string[] = [];
  if (hiCount > 0) {
    const hr = Math.round(hiR / hiCount);
    const hg = Math.round(hiG / hiCount);
    const hb = Math.round(hiB / hiCount);
    const hHex = rgbToHex(hr, hg, hb);
    highlightColors.push(hHex);
    regions.push({
      region: 'Specular Highlight Pixels',
      hex: hHex,
      rgb: `rgb(${hr}, ${hg}, ${hb})`,
      hsv: rgbToHsv(hr, hg, hb).formatted,
      role: 'highlight',
      bounds: { x: 0, y: 0, width: 100, height: 100 },
      coveragePct: Number(((hiCount / totalPixels) * 100).toFixed(1)),
    });
  }

  let shadowColor: ColorMapBuckets['shadowColor'];
  if (shadCount > 0) {
    const sr = Math.round(shadR / shadCount);
    const sg = Math.round(shadG / shadCount);
    const sb = Math.round(shadB / shadCount);
    const sHex = rgbToHex(sr, sg, sb);
    const sRgb = `rgb(${sr}, ${sg}, ${sb})`;
    const sHsv = rgbToHsv(sr, sg, sb).formatted;
    shadowColor = {
      hex: sHex,
      rgb: sRgb,
      hsv: sHsv,
      opacityPct: shadowOpacityPct,
    };
    regions.push({
      region: 'Shadow / Dark Anchor',
      hex: sHex,
      rgb: sRgb,
      hsv: sHsv,
      role: 'shadow',
      bounds: { x: 0, y: 0, width: 100, height: 100 },
      coveragePct: Number(((shadCount / totalPixels) * 100).toFixed(1)),
      opacityPct: shadowOpacityPct,
    });
  }

  const borderColors: string[] = [];
  let bestBorder: QuantizedBin | null = null;
  for (const bin of borderBins.values()) {
    if (!bestBorder || bin.count > bestBorder.count) bestBorder = bin;
  }
  if (bestBorder && bestBorder.count > 4) {
    const br = Math.round(bestBorder.rSum / bestBorder.count);
    const bg = Math.round(bestBorder.gSum / bestBorder.count);
    const bb = Math.round(bestBorder.bSum / bestBorder.count);
    const bHex = rgbToHex(br, bg, bb);
    borderColors.push(bHex);
    regions.push({
      region: 'Border / Neon Edge Accent',
      hex: bHex,
      rgb: `rgb(${br}, ${bg}, ${bb})`,
      hsv: rgbToHsv(br, bg, bb).formatted,
      role: 'border',
      bounds: { x: 0, y: 0, width: 100, height: 100 },
    });
  }

  // Vertical & horizontal gradient stops
  const topStop = getDominantColorInBounds(data, sampleW, sampleH, { x: 0, y: 0, width: 100, height: 12 });
  const midStop = getDominantColorInBounds(data, sampleW, sampleH, { x: 0, y: 42, width: 100, height: 16 });
  const botStop = getDominantColorInBounds(data, sampleW, sampleH, { x: 0, y: 88, width: 100, height: 12 });
  const leftStop = getDominantColorInBounds(data, sampleW, sampleH, { x: 0, y: 20, width: 14, height: 60 });
  const rightStop = getDominantColorInBounds(data, sampleW, sampleH, { x: 86, y: 20, width: 14, height: 60 });

  const vertSpread =
    Math.abs(topStop.r - botStop.r) + Math.abs(topStop.g - botStop.g) + Math.abs(topStop.b - botStop.b);
  const horizSpread =
    Math.abs(leftStop.r - rightStop.r) +
    Math.abs(leftStop.g - rightStop.g) +
    Math.abs(leftStop.b - rightStop.b);

  const direction = horizSpread > vertSpread * 1.15 ? 'left-to-right' : 'top-to-bottom';
  const stops =
    direction === 'left-to-right'
      ? [
          { positionPct: 0, hex: leftStop.hex, rgb: leftStop.rgb, hsv: leftStop.hsv },
          { positionPct: 50, hex: midStop.hex, rgb: midStop.rgb, hsv: midStop.hsv },
          { positionPct: 100, hex: rightStop.hex, rgb: rightStop.rgb, hsv: rightStop.hsv },
        ]
      : [
          { positionPct: 0, hex: topStop.hex, rgb: topStop.rgb, hsv: topStop.hsv },
          { positionPct: 50, hex: midStop.hex, rgb: midStop.rgb, hsv: midStop.hsv },
          { positionPct: 100, hex: botStop.hex, rgb: botStop.rgb, hsv: botStop.hsv },
        ];

  const mainBackground = uniqueHexList(
    regions.filter((r) => r.role === 'background').map((r) => r.hex).concat([stops[0]?.hex || ''])
  );
  const secondaryBackground = uniqueHexList(
    regions.filter((r) => r.role === 'secondary_background').map((r) => r.hex)
  );

  return {
    regions,
    gradient: { direction, stops },
    statistics: {
      brightnessPct,
      saturationPct,
      contrastPct,
      colorTemperature,
      glowIntensityPct,
      shadowOpacityPct,
    },
    buckets: {
      mainBackground,
      secondaryBackground,
      characterColors: [],
      clothingColors: [],
      robotColors: [],
      uiColors: [],
      textColors: [],
      borderColors,
      neonGlowColors: glowColors,
      highlightColors,
      shadowColor,
    },
    sampledAt: new Date().toISOString(),
  };
}

export async function enrichSpecWithMeasuredPixels(
  imageSrc: string,
  objects: StructuredObjectSpec[],
  textElements: StructuredTypographySpec[],
  characterIdentities: CharacterIdentitySpec[] = [],
  logicalRegions: LogicalImageRegion[] = [],
  existingSpatialMap?: SpatialColorMap
): Promise<{
  objects: StructuredObjectSpec[];
  textElements: StructuredTypographySpec[];
  colorMapBuckets: ColorMapBuckets;
}> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Image decode failed for pixel enrichment.'));
    el.src = imageSrc;
  });

  const w = Math.min(360, img.naturalWidth || 360);
  const h = Math.max(1, Math.round((w / Math.max(1, img.naturalWidth)) * (img.naturalHeight || 200)));
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return {
      objects,
      textElements,
      colorMapBuckets: existingSpatialMap?.buckets || {
        mainBackground: [],
        secondaryBackground: [],
        characterColors: [],
        clothingColors: [],
        robotColors: [],
        uiColors: [],
        textColors: [],
        borderColors: [],
        neonGlowColors: [],
        highlightColors: [],
      },
    };
  }
  ctx.drawImage(img, 0, 0, w, h);
  const data = ctx.getImageData(0, 0, w, h).data;

  const enrichedObjects = objects.map((obj) => {
    const boxLeft = Math.max(0, obj.position.x - obj.position.width / 2);
    const boxTop = Math.max(0, obj.position.y - obj.position.height / 2);
    const main = getDominantColorInBounds(data, w, h, {
      x: boxLeft,
      y: boxTop,
      width: Math.max(4, obj.position.width),
      height: Math.max(4, obj.position.height),
    });
    const border = getDominantColorInBounds(data, w, h, {
      x: boxLeft,
      y: boxTop,
      width: Math.max(4, obj.position.width),
      height: Math.max(2, Math.min(6, obj.position.height * 0.18)),
    });
    return {
      ...obj,
      sampledColorHex: main.hex,
      sampledColorRgb: main.rgb,
      sampledColorHsv: main.hsv,
      sampledBorderHex: border.hex !== main.hex ? border.hex : undefined,
    };
  });

  const enrichedTexts = textElements.map((txt) => {
    const boxLeft = Math.max(0, txt.position.x - txt.position.width / 2);
    const boxTop = Math.max(0, txt.position.y - txt.position.height / 2);
    const x0 = Math.max(0, Math.floor((boxLeft / 100) * w));
    const y0 = Math.max(0, Math.floor((boxTop / 100) * h));
    const x1 = Math.min(w, Math.ceil(((boxLeft + Math.max(4, txt.position.width)) / 100) * w));
    const y1 = Math.min(h, Math.ceil(((boxTop + Math.max(4, txt.position.height)) / 100) * h));
    let bestR = 255;
    let bestG = 255;
    let bestB = 255;
    let maxLum = -1;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const idx = (y * w + x) * 4;
        const r = data[idx];
        const g = data[idx + 1];
        const b = data[idx + 2];
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        if (lum > maxLum) {
          maxLum = lum;
          bestR = r;
          bestG = g;
          bestB = b;
        }
      }
    }
    const bgSample = getDominantColorInBounds(data, w, h, {
      x: Math.max(0, boxLeft - 2),
      y: Math.max(0, boxTop - 2),
      width: Math.min(100 - Math.max(0, boxLeft - 2), Math.max(4, txt.position.width) + 4),
      height: Math.min(100 - Math.max(0, boxTop - 2), Math.max(4, txt.position.height) + 4),
    });
    const strokeHex = maxLum >= 0 ? rgbToHex(bestR, bestG, bestB) : txt.color;
    return {
      ...txt,
      sampledColorHex: strokeHex,
      sampledColorRgb: maxLum >= 0 ? `rgb(${bestR}, ${bestG}, ${bestB})` : undefined,
      sampledColorHsv: maxLum >= 0 ? rgbToHsv(bestR, bestG, bestB).formatted : undefined,
      sampledBackgroundHex: bgSample.hex,
    };
  });

  // Build categorized 10-bucket ColorMapBuckets
  const charHexes: string[] = [];
  const clothingHexes: string[] = [];
  const robotHexes: string[] = [];
  const uiHexes: string[] = [];
  const borderHexes: string[] = [...(existingSpatialMap?.buckets?.borderColors || [])];

  for (const ch of characterIdentities) {
    const left = Math.max(0, ch.position.x - ch.position.width / 2);
    const top = Math.max(0, ch.position.y - ch.position.height / 2);
    const dom = getDominantColorInBounds(data, w, h, {
      x: left,
      y: top,
      width: Math.max(6, ch.position.width),
      height: Math.max(6, ch.position.height),
    });
    if (ch.kind === 'robot') {
      robotHexes.push(dom.hex, ...(ch.primaryColors || []));
    } else {
      charHexes.push(dom.hex, ...(ch.primaryColors || []));
      if (ch.humanTraits?.clothingColorAndDesign) {
        const lowerTorso = getDominantColorInBounds(data, w, h, {
          x: left + ch.position.width * 0.15,
          y: top + ch.position.height * 0.45,
          width: Math.max(4, ch.position.width * 0.7),
          height: Math.max(4, ch.position.height * 0.45),
        });
        clothingHexes.push(lowerTorso.hex);
      }
    }
  }

  for (const obj of enrichedObjects) {
    const blob = `${obj.objectType || ''} ${obj.name} ${obj.description}`.toLowerCase();
    if (/robot|android|bot|drone/.test(blob) && obj.sampledColorHex) {
      robotHexes.push(obj.sampledColorHex);
    } else if (/human|boy|girl|person|character|hoodie|shirt/.test(blob) && obj.sampledColorHex) {
      charHexes.push(obj.sampledColorHex);
    } else if (/button|pill|card|tablet|screen|interface|badge|ui|panel/.test(blob)) {
      if (obj.sampledColorHex) uiHexes.push(obj.sampledColorHex);
      if (obj.sampledBorderHex) borderHexes.push(obj.sampledBorderHex);
    } else if (obj.sampledBorderHex) {
      borderHexes.push(obj.sampledBorderHex);
    }
  }

  for (const reg of logicalRegions) {
    if (reg.regionType === 'left_features' || reg.regionType === 'right_interface' || reg.regionType === 'bottom_branding') {
      const dom = getDominantColorInBounds(data, w, h, reg.bounds);
      uiHexes.push(dom.hex, ...(reg.dominantColors || []));
    }
  }

  const colorMapBuckets: ColorMapBuckets = {
    mainBackground: uniqueHexList(existingSpatialMap?.buckets?.mainBackground || []),
    secondaryBackground: uniqueHexList(existingSpatialMap?.buckets?.secondaryBackground || []),
    characterColors: uniqueHexList(charHexes),
    clothingColors: uniqueHexList(clothingHexes.length > 0 ? clothingHexes : charHexes),
    robotColors: uniqueHexList(robotHexes),
    uiColors: uniqueHexList(uiHexes),
    textColors: uniqueHexList(enrichedTexts.map((t) => t.sampledColorHex || t.color)),
    borderColors: uniqueHexList(borderHexes),
    neonGlowColors: uniqueHexList(existingSpatialMap?.buckets?.neonGlowColors || []),
    highlightColors: uniqueHexList(existingSpatialMap?.buckets?.highlightColors || []),
    shadowColor: existingSpatialMap?.buckets?.shadowColor,
  };

  return {
    objects: enrichedObjects,
    textElements: enrichedTexts,
    colorMapBuckets,
  };
}

export async function extractCroppedReferenceRegions(
  imageSrc: string,
  spec: StructuredVisualSpec
): Promise<CroppedReferenceRegion[]> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Image decode failed for region cropping.'));
    el.src = imageSrc;
  });

  const natW = img.naturalWidth || 1;
  const natH = img.naturalHeight || 1;

  const cropTasks: Array<{
    id: string;
    label: string;
    category: CroppedReferenceRegion['category'];
    bounds: { x: number; y: number; width: number; height: number };
    isCentered: boolean;
  }> = [];

  for (const ch of spec.characterIdentities || []) {
    const category: CroppedReferenceRegion['category'] =
      ch.kind === 'robot'
        ? 'robot'
        : ch.kind === 'creature'
        ? 'creature'
        : ch.kind === 'object'
        ? 'subject_object'
        : 'character';
    const roleLabel =
      ch.kind === 'robot'
        ? 'Robot Crop'
        : ch.kind === 'creature'
        ? 'Subject/Animal Crop'
        : ch.kind === 'object'
        ? 'Subject Object Crop'
        : 'Character Crop';
    cropTasks.push({
      id: `crop-char-${ch.id}`,
      label: `${ch.name} (${roleLabel})`,
      category,
      bounds: ch.position,
      isCentered: true,
    });
  }

  // Fallback / supplemental crop for critical foreground objects (e.g. animals, products, landmarks) not already cropped
  const existingBoxes = cropTasks.map((t) => t.bounds);
  for (const obj of (spec.objects || []).filter(
    (o) => (o.importance === 'critical' || o.importance === 'high') && o.position.width >= 14 && o.position.height >= 14
  )) {
    const alreadyCovered = existingBoxes.some(
      (b) => Math.abs(b.x - obj.position.x) < 12 && Math.abs(b.y - obj.position.y) < 12
    );
    if (alreadyCovered) continue;
    cropTasks.push({
      id: `crop-obj-${obj.id}`,
      label: `${obj.name} (Primary Subject Crop)`,
      category: 'subject_object',
      bounds: obj.position,
      isCentered: true,
    });
    existingBoxes.push(obj.position);
    if (cropTasks.length >= 4) break;
  }

  const regionOrder: LogicalImageRegion['regionType'][] = [
    'header_title',
    'left_features',
    'right_interface',
    'bottom_branding',
  ];
  for (const reg of spec.logicalRegions || []) {
    if (!regionOrder.includes(reg.regionType)) continue;
    cropTasks.push({
      id: `crop-reg-${reg.id}`,
      label: `${reg.label} (${reg.regionType})`,
      category:
        reg.regionType === 'header_title'
          ? 'header_title'
          : reg.regionType === 'left_features'
          ? 'left_features'
          : reg.regionType === 'right_interface'
          ? 'right_interface'
          : 'bottom_branding',
      bounds: reg.bounds,
      isCentered: false,
    });
  }

  const crops: CroppedReferenceRegion[] = [];
  for (const task of cropTasks.slice(0, 8)) {
    const padPct = 2.5;
    const rawLeft = task.isCentered
      ? task.bounds.x - task.bounds.width / 2
      : task.bounds.x;
    const rawTop = task.isCentered
      ? task.bounds.y - task.bounds.height / 2
      : task.bounds.y;

    const leftPct = Math.max(0, rawLeft - padPct);
    const topPct = Math.max(0, rawTop - padPct);
    const rightPct = Math.min(100, rawLeft + task.bounds.width + padPct);
    const bottomPct = Math.min(100, rawTop + task.bounds.height + padPct);

    const sx = Math.max(0, Math.floor((leftPct / 100) * natW));
    const sy = Math.max(0, Math.floor((topPct / 100) * natH));
    const sw = Math.max(16, Math.min(natW - sx, Math.ceil(((rightPct - leftPct) / 100) * natW)));
    const sh = Math.max(16, Math.min(natH - sy, Math.ceil(((bottomPct - topPct) / 100) * natH)));

    // Keep crop at full native resolution capped reasonably at 1024px max side
    const scale = Math.min(1, 1024 / Math.max(sw, sh));
    const outW = Math.max(16, Math.round(sw * scale));
    const outH = Math.max(16, Math.round(sh * scale));

    const canvas = document.createElement('canvas');
    canvas.width = outW;
    canvas.height = outH;
    const ctx = canvas.getContext('2d');
    if (!ctx) continue;
    ctx.drawImage(img, sx, sy, sw, sh, 0, 0, outW, outH);

    const data = ctx.getImageData(0, 0, outW, outH).data;
    const dom = getDominantColorInBounds(data, outW, outH, { x: 0, y: 0, width: 100, height: 100 });
    const dataUrl = canvas.toDataURL('image/png');
    const base64 = dataUrl.includes(',') ? dataUrl.split(',')[1] : dataUrl;

    crops.push({
      id: task.id,
      label: task.label,
      category: task.category,
      bounds: {
        x: Number(leftPct.toFixed(1)),
        y: Number(topPct.toFixed(1)),
        width: Number((rightPct - leftPct).toFixed(1)),
        height: Number((bottomPct - topPct).toFixed(1)),
      },
      dataUrl,
      base64,
      mimeType: 'image/png',
      width: outW,
      height: outH,
      dominantHex: dom.hex,
      dominantHsv: dom.hsv,
    });
  }

  return crops;
}

export async function samplePixelAtCoordinates(
  imageSrc: string,
  xPct: number,
  yPct: number
): Promise<SampledPixelInfo> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Could not decode image for color sampling.'));
    el.src = imageSrc;
  });

  const w = img.naturalWidth || 1;
  const h = img.naturalHeight || 1;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Canvas 2D context is unavailable.');
  }
  ctx.drawImage(img, 0, 0, w, h);

  const pxX = Math.max(0, Math.min(w - 1, Math.round((xPct / 100) * (w - 1))));
  const pxY = Math.max(0, Math.min(h - 1, Math.round((yPct / 100) * (h - 1))));

  const p = ctx.getImageData(pxX, pxY, 1, 1).data;
  const r = p[0];
  const g = p[1];
  const b = p[2];

  const rx0 = Math.max(0, pxX - 4);
  const ry0 = Math.max(0, pxY - 4);
  const rw = Math.min(w - rx0, 9);
  const rh = Math.min(h - ry0, 9);
  const patch = ctx.getImageData(rx0, ry0, rw, rh).data;
  let sr = 0;
  let sg = 0;
  let sb = 0;
  const count = rw * rh;
  for (let i = 0; i < patch.length; i += 4) {
    sr += patch[i];
    sg += patch[i + 1];
    sb += patch[i + 2];
  }
  const ar = Math.round(sr / count);
  const ag = Math.round(sg / count);
  const ab = Math.round(sb / count);

  return {
    xPct: Number(xPct.toFixed(1)),
    yPct: Number(yPct.toFixed(1)),
    pxX,
    pxY,
    pointHex: rgbToHex(r, g, b),
    pointRgb: `rgb(${r}, ${g}, ${b})`,
    pointHsv: rgbToHsv(r, g, b).formatted,
    regionAvgHex: rgbToHex(ar, ag, ab),
    regionAvgRgb: `rgb(${ar}, ${ag}, ${ab})`,
    regionAvgHsv: rgbToHsv(ar, ag, ab).formatted,
    lab: rgbToLab(r, g, b),
  };
}
