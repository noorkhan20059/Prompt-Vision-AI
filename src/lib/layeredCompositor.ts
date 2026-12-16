import type { StructuredObjectSpec, StructuredTypographySpec } from '../types/promptvision';

function escapeXml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

export function resolveFontFamilyCss(
  style?: string,
  fontFamily?: string,
  fontCategory?: string
): string {
  const hint = `${fontCategory || ''} ${fontFamily || ''} ${style || ''}`.toLowerCase();
  if (/serif|cinzel|playfair|georgia|times/.test(hint) && !/sans-serif/.test(hint)) {
    return `'Cinzel', 'Playfair Display', Georgia, serif`;
  }
  if (/mono|code|tabular/.test(hint)) {
    return `'JetBrains Mono', monospace`;
  }
  if (/condensed|oswald|bebas|impact|display/.test(hint)) {
    return `'Oswald', 'Plus Jakarta Sans', sans-serif`;
  }
  if (/script|handwritten|brush|cursive/.test(hint)) {
    return `'Georgia', cursive, serif`;
  }
  return `'Plus Jakarta Sans', 'Outfit', system-ui, sans-serif`;
}

export function computeTextNodeLayout(
  t: StructuredTypographySpec,
  width: number,
  height: number
) {
  const lines = (t.content || '').split(/\r?\n/).filter((l) => l.length > 0);
  const safeLines = lines.length > 0 ? lines : [''];
  const cx = (t.position.x / 100) * width;
  const cy = (t.position.y / 100) * height;
  const boxW = Math.max(24, (t.position.width / 100) * width);
  const boxH = Math.max(16, (t.position.height / 100) * height);

  const baseFontSize = t.fontSizePct
    ? Math.max(10, (t.fontSizePct / 100) * height)
    : Math.max(11, Math.min(height * 0.12, (boxH / Math.max(1, safeLines.length)) * 0.72));
  const fontSize =
    safeLines.length > 1 ? Math.min(baseFontSize, (boxH / safeLines.length) * 0.85) : baseFontSize;

  const lineSpacingFactor =
    t.lineSpacing && /tight/i.test(t.lineSpacing)
      ? 1.05
      : t.lineSpacing && /loose|relaxed/i.test(t.lineSpacing)
      ? 1.35
      : 1.18;
  const lineHeight = fontSize * lineSpacingFactor;

  const letterSpacingPx =
    t.letterSpacing && /wide|loose|tracked/i.test(t.letterSpacing)
      ? Math.max(0.8, fontSize * 0.06)
      : t.letterSpacing && /tight/i.test(t.letterSpacing)
      ? -0.5
      : 0;

  const anchor =
    t.alignment === 'center' ? 'middle' : t.alignment === 'right' ? 'end' : 'start';
  const xPos =
    anchor === 'middle'
      ? cx
      : anchor === 'end'
        ? ((t.position.x + t.position.width / 2) / 100) * width
        : Math.max(4, ((t.position.x - t.position.width / 2) / 100) * width);

  const firstLineY = cy - ((safeLines.length - 1) * lineHeight) / 2;

  return {
    lines: safeLines,
    cx,
    cy,
    boxX: Math.max(0, cx - boxW / 2),
    boxY: Math.max(0, cy - boxH / 2),
    boxW,
    boxH,
    fontSize,
    lineHeight,
    letterSpacingPx,
    anchor,
    xPos,
    firstLineY,
    fontWeight: /bold|800|700/i.test(t.fontWeight)
      ? '700'
      : /semi|600|500/i.test(t.fontWeight)
        ? '600'
        : '400',
    fontFamily: resolveFontFamilyCss(t.style, t.fontFamily, t.fontCategory),
    fill: t.sampledColorHex || t.color || '#FFFFFF',
    bgFill: t.sampledBackgroundHex || '#121324',
  };
}

export function buildLayeredSvgDocument(params: {
  width: number;
  height: number;
  baseImageDataUrl: string;
  originalImageDataUrl?: string;
  objects: StructuredObjectSpec[];
  textElements: StructuredTypographySpec[];
  includeArtwork?: boolean;
  includeUiContainers?: boolean;
  includeTypography?: boolean;
  patchTextBackdrops?: boolean;
  preserveOriginalTextPixels?: boolean;
}): string {
  const {
    width,
    height,
    baseImageDataUrl,
    originalImageDataUrl,
    objects,
    textElements,
    includeArtwork = true,
    includeUiContainers = false,
    includeTypography = true,
    patchTextBackdrops = false,
    preserveOriginalTextPixels = false,
  } = params;

  const w = Math.max(100, width);
  const h = Math.max(100, height);

  const uiContainers = objects
    .filter((o) =>
      /button|panel|pill|card|tablet|badge|list|header|screen|ui/i.test(
        `${o.objectType || ''} ${o.name} ${o.description}`
      )
    )
    .map((o, idx) => {
      const bx = ((o.position.x - o.position.width / 2) / 100) * w;
      const by = ((o.position.y - o.position.height / 2) / 100) * h;
      const bw = Math.max(20, (o.position.width / 100) * w);
      const bh = Math.max(14, (o.position.height / 100) * h);
      const fill = o.sampledColorHex || '#161626';
      const stroke = o.sampledBorderHex || '#6D5DF6';
      const transform = o.rotation
        ? ` transform="rotate(${o.rotation} ${(bx + bw / 2).toFixed(1)} ${(by + bh / 2).toFixed(1)})"`
        : '';
      return `    <rect id="ui_${escapeXml(o.id)}_${idx}" x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="10" fill="${escapeXml(fill)}" fill-opacity="0.82" stroke="${escapeXml(stroke)}" stroke-width="2"${transform} />`;
    })
    .join('\n');

  const canClipOriginalText = Boolean(preserveOriginalTextPixels && originalImageDataUrl);

  const clipDefs = canClipOriginalText
    ? textElements
        .map((t, idx) => {
          const lay = computeTextNodeLayout(t, w, h);
          return `    <clipPath id="orig_text_clip_${idx}"><rect x="${lay.boxX.toFixed(1)}" y="${lay.boxY.toFixed(1)}" width="${lay.boxW.toFixed(1)}" height="${lay.boxH.toFixed(1)}" rx="4" /></clipPath>`;
        })
        .join('\n')
    : '';

  const preservedTextPixelNodes = canClipOriginalText && originalImageDataUrl
    ? textElements
        .map((_, idx) => {
          return `    <image id="orig_text_pixels_${idx}" href="${escapeXml(originalImageDataUrl)}" x="0" y="0" width="${w}" height="${h}" preserveAspectRatio="none" clip-path="url(#orig_text_clip_${idx})" />`;
        })
        .join('\n')
    : '';

  const textBackdropNodes = patchTextBackdrops && !canClipOriginalText
    ? textElements
        .map((t, idx) => {
          const lay = computeTextNodeLayout(t, w, h);
          const transform = t.rotation
            ? ` transform="rotate(${t.rotation} ${lay.cx.toFixed(1)} ${lay.cy.toFixed(1)})"`
            : '';
          return `    <rect id="text_patch_${idx}" x="${lay.boxX.toFixed(1)}" y="${lay.boxY.toFixed(1)}" width="${lay.boxW.toFixed(1)}" height="${lay.boxH.toFixed(1)}" rx="6" fill="${escapeXml(lay.bgFill)}" fill-opacity="0.95"${transform} />`;
        })
        .join('\n')
    : '';

  const textNodes = !canClipOriginalText
    ? textElements
        .map((t, idx) => {
          const lay = computeTextNodeLayout(t, w, h);
          const transform = t.rotation
            ? ` transform="rotate(${t.rotation} ${lay.cx.toFixed(1)} ${lay.cy.toFixed(1)})"`
            : '';
          const filterAttr =
            t.glow || t.shadow || /glow|shadow/i.test(t.effects || '')
              ? ` filter="url(#textShadow)"`
              : '';
          const letterAttr =
            lay.letterSpacingPx !== 0
              ? ` letter-spacing="${lay.letterSpacingPx.toFixed(2)}"`
              : '';

          if (lay.lines.length <= 1) {
            return `    <text id="ocr_text_${idx}" x="${lay.xPos.toFixed(1)}" y="${lay.cy.toFixed(1)}" text-anchor="${lay.anchor}" dominant-baseline="central" font-family="${escapeXml(lay.fontFamily)}" font-size="${lay.fontSize.toFixed(1)}" font-weight="${lay.fontWeight}" fill="${escapeXml(lay.fill)}"${letterAttr}${filterAttr}${transform}>${escapeXml(lay.lines[0])}</text>`;
          }

          const tspans = lay.lines
            .map(
              (line, lineIdx) =>
                `<tspan x="${lay.xPos.toFixed(1)}" y="${(lay.firstLineY + lineIdx * lay.lineHeight).toFixed(1)}">${escapeXml(line)}</tspan>`
            )
            .join('');
          return `    <text id="ocr_text_${idx}" text-anchor="${lay.anchor}" dominant-baseline="central" font-family="${escapeXml(lay.fontFamily)}" font-size="${lay.fontSize.toFixed(1)}" font-weight="${lay.fontWeight}" fill="${escapeXml(lay.fill)}"${letterAttr}${filterAttr}${transform}>${tspans}</text>`;
        })
        .join('\n')
    : '';

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">
  <defs>
    <filter id="textShadow" x="-15%" y="-15%" width="130%" height="130%">
      <feDropShadow dx="0" dy="2" stdDeviation="2.5" flood-color="#000000" flood-opacity="0.75" />
    </filter>
${clipDefs}
  </defs>
  <g id="layer_base_artwork">
${includeArtwork ? `    <image href="${escapeXml(baseImageDataUrl)}" x="0" y="0" width="${w}" height="${h}" preserveAspectRatio="xMidYMid meet" />` : `    <rect x="0" y="0" width="${w}" height="${h}" fill="#0B0B14" />`}
  </g>
  <g id="layer_vector_ui_containers">
${includeUiContainers ? uiContainers : ''}
  </g>
  <g id="layer_text_backdrop_patches">
${patchTextBackdrops && !canClipOriginalText ? textBackdropNodes : ''}
  </g>
  <g id="layer_preserved_original_text">
${includeTypography && canClipOriginalText ? preservedTextPixelNodes : ''}
  </g>
  <g id="layer_editable_typography">
${includeTypography && !canClipOriginalText ? textNodes : ''}
  </g>
</svg>`;
}

export async function renderLayeredCompositePng(params: {
  width: number;
  height: number;
  baseImageDataUrl: string;
  originalImageDataUrl?: string;
  objects: StructuredObjectSpec[];
  textElements: StructuredTypographySpec[];
  includeArtwork?: boolean;
  includeUiContainers?: boolean;
  includeTypography?: boolean;
  patchTextBackdrops?: boolean;
  preserveOriginalTextPixels?: boolean;
}): Promise<string> {
  const svgMarkup = buildLayeredSvgDocument(params);
  const svgBlob = new Blob([svgMarkup], { type: 'image/svg+xml;charset=utf-8' });
  const svgUrl = URL.createObjectURL(svgBlob);

  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('Failed to rasterize layered SVG composite.'));
      el.src = svgUrl;
    });
    const canvas = document.createElement('canvas');
    canvas.width = params.width;
    canvas.height = params.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D context is unavailable.');
    ctx.drawImage(img, 0, 0, params.width, params.height);
    return canvas.toDataURL('image/png');
  } finally {
    URL.revokeObjectURL(svgUrl);
  }
}
