import { useEffect, useMemo, useRef, useState } from 'react';

interface PixelCache {
  width: number;
  height: number;
  gray: Uint8Array;
  hist: Uint32Array;
  maxHist: number;
  otsuT: number;
}

function computeOtsu(hist: Uint32Array, total: number): number {
  let sumAll = 0;
  for (let i = 0; i < 256; i++) sumAll += i * hist[i];
  let sumB = 0;
  let wB = 0;
  let maxVar = -1;
  let bestT = 127;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sumAll - sumB) / wF;
    const between = wB * wF * (mB - mF) * (mB - mF);
    if (between > maxVar) {
      maxVar = between;
      bestT = t;
    }
  }
  return bestT;
}

interface SignalScopeProps {
  imageSrc: string;
  imageShape: [number, number];
  scanRow: number;
  onScanRowChange: (row: number) => void;
  boxes: [number, number, number, number][];
  showHistogram?: boolean;
  compact?: boolean;
}

export function SignalScope({
  imageSrc,
  imageShape,
  scanRow,
  onScanRowChange,
  boxes,
  showHistogram = true,
  compact = false,
}: SignalScopeProps) {
  const [pixels, setPixels] = useState<PixelCache | null>(null);
  const profileRef = useRef<HTMLCanvasElement | null>(null);
  const histRef = useRef<HTMLCanvasElement | null>(null);

  const [imgH, imgW] = imageShape;
  const clampedRow = Math.max(0, Math.min(imgH - 1, Math.round(scanRow)));

  useEffect(() => {
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (cancelled) return;
      const w = img.naturalWidth || imgW;
      const h = img.naturalHeight || imgH;
      const off = document.createElement('canvas');
      off.width = w;
      off.height = h;
      const ctx = off.getContext('2d', { willReadFrequently: true });
      if (!ctx) return;
      ctx.drawImage(img, 0, 0, w, h);
      const rgba = ctx.getImageData(0, 0, w, h).data;
      const gray = new Uint8Array(w * h);
      const hist = new Uint32Array(256);
      for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
        const lum = Math.round(0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2]);
        gray[i] = lum;
        hist[lum]++;
      }
      let maxHist = 1;
      for (let i = 1; i < 255; i++) {
        if (hist[i] > maxHist) maxHist = hist[i];
      }
      const otsuT = computeOtsu(hist, gray.length);
      setPixels({ width: w, height: h, gray, hist, maxHist, otsuT });
    };
    img.src = imageSrc;
    return () => {
      cancelled = true;
    };
  }, [imageSrc, imgW, imgH]);

  const rowStats = useMemo(() => {
    if (!pixels) return null;
    const mappedY = Math.min(
      pixels.height - 1,
      Math.max(0, Math.round((clampedRow / Math.max(1, imgH - 1)) * (pixels.height - 1))),
    );
    const offset = mappedY * pixels.width;
    let min = 255;
    let max = 0;
    let sum = 0;
    for (let x = 0; x < pixels.width; x++) {
      const v = pixels.gray[offset + x];
      if (v < min) min = v;
      if (v > max) max = v;
      sum += v;
    }
    const crossing = boxes.filter(([x0, y0, x1, y1]) => {
      const isFull = x1 - x0 > imgW * 0.9 && y1 - y0 > imgH * 0.9;
      return !isFull && clampedRow >= y0 && clampedRow <= y1;
    });
    return {
      mappedY,
      min,
      max,
      mean: Math.round(sum / pixels.width),
      crossing,
    };
  }, [pixels, clampedRow, imgH, imgW, boxes]);

  // Draw 1-D Row Intensity Oscilloscope
  useEffect(() => {
    const canvas = profileRef.current;
    if (!canvas || !pixels || !rowStats) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = canvas.clientWidth || 480;
    const cssH = compact ? 104 : 146;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    const padL = 28;
    const padR = 10;
    const padT = 12;
    const padB = 18;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;

    ctx.fillStyle = '#06080B';
    ctx.fillRect(0, 0, cssW, cssH);

    // Subtle intensity grid (0, 64, 128, 192, 255)
    ctx.strokeStyle = 'rgba(238, 242, 247, 0.08)';
    ctx.lineWidth = 1;
    ctx.fillStyle = '#7A889B';
    ctx.font = '9.5px "B612 Mono", monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const val of [0, 64, 128, 192, 255]) {
      const y = padT + plotH * (1 - val / 255);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      if (val === 0 || val === 128 || val === 255) {
        ctx.fillText(String(val), padL - 5, y);
      }
    }

    // Highlight real bounding box spans intersecting this row
    for (const [x0, , x1] of rowStats.crossing) {
      const rx0 = padL + (x0 / Math.max(1, imgW - 1)) * plotW;
      const rx1 = padL + (x1 / Math.max(1, imgW - 1)) * plotW;
      ctx.fillStyle = 'rgba(255, 159, 10, 0.22)';
      ctx.fillRect(rx0, padT, Math.max(2, rx1 - rx0), plotH);
      ctx.fillStyle = '#FF9F0A';
      ctx.fillRect(rx0, padT, Math.max(2, rx1 - rx0), 2.5);
    }

    // Otsu threshold reference line
    const otsuY = padT + plotH * (1 - pixels.otsuT / 255);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(255, 159, 10, 0.65)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, otsuY);
    ctx.lineTo(padL + plotW, otsuY);
    ctx.stroke();
    ctx.restore();

    // Real 1-D pixel intensity curve I(x, y)
    const offset = rowStats.mappedY * pixels.width;
    const step = Math.max(1, Math.floor(pixels.width / plotW));

    ctx.beginPath();
    for (let x = 0; x < pixels.width; x += step) {
      const px = padL + (x / Math.max(1, pixels.width - 1)) * plotW;
      const py = padT + plotH * (1 - pixels.gray[offset + x] / 255);
      if (x === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = '#4D88FF';
    ctx.lineWidth = 1.65;
    ctx.stroke();

    // Luminous area under trace
    ctx.lineTo(padL + plotW, padT + plotH);
    ctx.lineTo(padL, padT + plotH);
    ctx.closePath();
    const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
    grad.addColorStop(0, 'rgba(77, 136, 255, 0.24)');
    grad.addColorStop(1, 'rgba(77, 136, 255, 0.01)');
    ctx.fillStyle = grad;
    ctx.fill();

    // Bottom axis label
    ctx.fillStyle = '#7A889B';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText('x = 0', padL, cssH - 2);
    ctx.textAlign = 'right';
    ctx.fillText(`x = ${imgW - 1} px`, padL + plotW, cssH - 2);
  }, [pixels, rowStats, imgW, compact]);

  // Draw 256-Bin Grayscale Intensity Histogram
  useEffect(() => {
    const canvas = histRef.current;
    if (!showHistogram || !canvas || !pixels) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = canvas.clientWidth || 480;
    const cssH = 92;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    const padL = 10;
    const padR = 10;
    const padT = 10;
    const padB = 18;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;

    ctx.fillStyle = '#06080B';
    ctx.fillRect(0, 0, cssW, cssH);

    const barW = plotW / 256;
    for (let i = 0; i < 256; i++) {
      const h = (pixels.hist[i] / pixels.maxHist) * plotH;
      ctx.fillStyle = i <= pixels.otsuT ? '#FF9F0A' : 'rgba(180, 198, 220, 0.55)';
      ctx.fillRect(padL + i * barW, padT + plotH - h, Math.max(1, barW), h);
    }

    // Otsu cut marker
    const tx = padL + (pixels.otsuT / 255) * plotW;
    ctx.strokeStyle = '#FFD480';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(tx, padT - 2);
    ctx.lineTo(tx, padT + plotH);
    ctx.stroke();

    ctx.fillStyle = '#7A889B';
    ctx.font = '9.5px "B612 Mono", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText('0 (dark defect)', padL, cssH - 2);
    ctx.textAlign = 'center';
    ctx.fillStyle = '#FFD480';
    ctx.fillText(`Otsu T* = ${pixels.otsuT}`, Math.min(cssW - 56, Math.max(56, tx)), cssH - 2);
    ctx.textAlign = 'right';
    ctx.fillStyle = '#7A889B';
    ctx.fillText('255 (active Si)', padL + plotW, cssH - 2);
  }, [pixels, showHistogram]);

  return (
    <>
      <div className="scope-module">
        <div className="scope-head">
          <span className="scope-title">
            <span className="led-dot cobalt" aria-hidden="true" />
            1-D row intensity profile I(x, y)
          </span>
          <span className="mono" style={{ fontSize: 11, color: 'var(--chamber-muted)' }}>
            {rowStats
              ? `y=${clampedRow} | min ${rowStats.min} / mean ${rowStats.mean} / max ${rowStats.max} | ${rowStats.crossing.length} box hits`
              : 'Sampling pixels…'}
          </span>
        </div>

        <div className="scope-canvas-box" style={{ height: compact ? 104 : 146 }}>
          <canvas
            ref={profileRef}
            className="scope-canvas"
            role="img"
            aria-label={`Horizontal grayscale pixel intensity profile across row ${clampedRow} of ${imgH}`}
          />
        </div>

        <div className="scope-slider-row">
          <label
            htmlFor={compact ? 'demo-row-scrubber' : 'hero-row-scrubber'}
            className="mono"
            style={{ fontSize: 11, color: 'var(--chamber-muted)', whiteSpace: 'nowrap' }}
          >
            Scanline y = {clampedRow}
          </label>
          <input
            id={compact ? 'demo-row-scrubber' : 'hero-row-scrubber'}
            type="range"
            min={0}
            max={Math.max(1, imgH - 1)}
            value={clampedRow}
            onChange={(e) => onScanRowChange(Number(e.target.value))}
            className="scope-range"
          />
          <span className="mono" style={{ fontSize: 10.5, color: 'var(--laser-hot)', whiteSpace: 'nowrap' }}>
            Amber = box hit
          </span>
        </div>
      </div>

      {showHistogram && (
        <div className="scope-module">
          <div className="scope-head">
            <span className="scope-title">
              <span className="led-dot" aria-hidden="true" />
              256-bin uint8 intensity histogram
            </span>
            <span className="mono" style={{ fontSize: 11, color: 'var(--chamber-muted)' }}>
              {pixels ? `${pixels.width}×${pixels.height} px · Otsu T* = ${pixels.otsuT}` : 'Computing…'}
            </span>
          </div>

          <div className="scope-canvas-box" style={{ height: 92 }}>
            <canvas
              ref={histRef}
              className="scope-canvas"
              role="img"
              aria-label="256-bin grayscale intensity histogram of the solar cell with Otsu threshold line"
            />
          </div>
        </div>
      )}
    </>
  );
}
