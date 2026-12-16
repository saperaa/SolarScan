import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useReducedMotion } from 'framer-motion';
import { RotateCcw } from 'lucide-react';
import { analyzeCell, type AnalyzeResponse, type PipelineKey } from '../lib/api';
import { HERO_CELL, resolveSample } from '../lib/samples';
import { SignalScope } from './SignalScope';

interface HeroScanProps {
  preferredPipeline: PipelineKey;
  onPipelineChange?: (pipeline: PipelineKey) => void;
}

const SCAN_DURATION_MS = 1750;

export function HeroScan({ preferredPipeline, onPipelineChange }: HeroScanProps) {
  const prefersReduced = useReducedMotion();
  const [imageUrl, setImageUrl] = useState<string>('/samples/img000006.jpg');
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [scanProgress, setScanProgress] = useState<number>(prefersReduced ? 1 : 0);
  const [scanning, setScanning] = useState<boolean>(false);
  const [scanRow, setScanRow] = useState<number>(420);
  const [cursorCoords, setCursorCoords] = useState<{ x: number; y: number } | null>(null);
  const rafRef = useRef<number>(0);

  const startSweep = useCallback(() => {
    cancelAnimationFrame(rafRef.current);
    if (prefersReduced) {
      setScanProgress(1);
      setScanning(false);
      return;
    }
    setScanProgress(0);
    setScanning(true);
    const t0 = performance.now();
    const tick = (now: number) => {
      const linear = Math.min(1, (now - t0) / SCAN_DURATION_MS);
      const eased = 1 - Math.pow(1 - linear, 2.3);
      setScanProgress(eased);
      if (linear < 1) {
        rafRef.current = requestAnimationFrame(tick);
      } else {
        setScanning(false);
      }
    };
    rafRef.current = requestAnimationFrame(tick);
  }, [prefersReduced]);

  useEffect(() => () => cancelAnimationFrame(rafRef.current), []);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    setLoading(true);
    setError(null);

    (async () => {
      try {
        const resolved = await resolveSample(HERO_CELL);
        const url = resolved.url || '/samples/img000006.jpg';
        if (active) setImageUrl(url);
        const imgRes = await fetch(url, { signal: controller.signal });
        if (!imgRes.ok) throw new Error('Could not load hero specimen.');
        const blob = await imgRes.blob();
        const analysis = await analyzeCell({
          image: blob,
          filename: url.split('/').pop() || 'img000006.jpg',
          pipeline: preferredPipeline,
          signal: controller.signal,
        });
        if (!active) return;
        setResult(analysis);
        setLoading(false);
        startSweep();
      } catch (err) {
        if (!active || (err instanceof DOMException && err.name === 'AbortError')) return;
        setError(err instanceof Error ? err.message : 'API unreachable.');
        setLoading(false);
        setScanProgress(1);
      }
    })();

    return () => {
      active = false;
      controller.abort();
    };
  }, [preferredPipeline, startSweep]);

  const [imgH, imgW] = result?.image_shape ?? [775, 776];
  const scanY = scanProgress * imgH;
  const clampedRow = Math.max(0, Math.min(imgH - 1, scanRow));

  const { visibleBoxes, featuredSet, liveAreaPct } = useMemo(() => {
    if (!result) {
      return { visibleBoxes: [], featuredSet: new Set<number>(), liveAreaPct: 0 };
    }
    const interiorRanked = result.boxes
      .map((box, index) => {
        const bw = box[2] - box[0] + 1;
        const bh = box[3] - box[1] + 1;
        const isFullFrameBorder = bw > imgW * 0.9 && bh > imgH * 0.9;
        return { index, area: bw * bh, isFullFrameBorder };
      })
      .filter((r) => !r.isFullFrameBorder)
      .sort((a, b) => b.area - a.area)
      .slice(0, 6);
    const featured = new Set(interiorRanked.map((r) => r.index));

    const visible = result.boxes
      .map((box, index) => ({ box, index }))
      .filter(({ box }) => {
        const midY = (box[1] + box[3]) / 2;
        return scanProgress >= 0.99 || midY <= scanY;
      });

    const pct =
      scanProgress >= 0.99
        ? result.area_pct
        : result.area_pct * Math.min(1, visible.length / Math.max(1, result.count));

    return { visibleBoxes: visible, featuredSet: featured, liveAreaPct: pct };
  }, [result, scanProgress, scanY, imgW, imgH]);

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.round(((e.clientX - rect.left) / rect.width) * (imgW - 1));
    const y = Math.round(((e.clientY - rect.top) / rect.height) * (imgH - 1));
    if (x >= 0 && x < imgW && y >= 0 && y < imgH) {
      setCursorCoords({ x, y });
      setScanRow(y);
    }
  };

  return (
    <div className="bench-chassis" aria-label="Interactive SolarScan optical bench">
      {/* Top Instrument Deck Bar */}
      <div className="bench-bar">
        <div className="bench-bar-group">
          <span className="led-dot" aria-hidden="true" />
          <span className="mono" style={{ fontSize: 12, fontWeight: 700, color: '#ffffff' }}>
            OPTICAL BENCH
          </span>
          <span className="mono" style={{ fontSize: 11.5, color: 'var(--chamber-muted)' }}>
            {HERO_CELL.id} (PVEL-AD dev) · move pointer vertically to probe I(x, y)
          </span>
        </div>

        <div className="bench-bar-group">
          {onPipelineChange && (
            <div style={{ display: 'inline-flex', gap: 4 }} role="group" aria-label="Preview pipeline channel">
              {(['a', 'b', 'c'] as PipelineKey[]).map((key) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => onPipelineChange(key)}
                  className={`btn-chamber mono${preferredPipeline === key ? ' active' : ''}`}
                  aria-pressed={preferredPipeline === key}
                >
                  CH {key.toUpperCase()}
                </button>
              ))}
            </div>
          )}

          <button
            type="button"
            className="btn-chamber"
            onClick={startSweep}
            disabled={!result}
          >
            <RotateCcw size={12} aria-hidden="true" />
            Replay sweep
          </button>
        </div>
      </div>

      {/* Dual-Deck Chamber: Glowing Silicon Wafer Left + Live 1-D Signal Oscilloscope Right */}
      <div className="bench-deck">
        <div className="bench-eyepiece">
          <div
            className="specimen-frame"
            onPointerMove={handlePointerMove}
            onPointerLeave={() => setCursorCoords(null)}
          >
            <img
              src={imageUrl}
              alt="Near-infrared electroluminescence image of polycrystalline solar cell img000006"
              width={776}
              height={775}
              fetchPriority="high"
              className="specimen-img"
            />
            <div className="specimen-vignette" aria-hidden="true" />
            <span className="reticle-corner tl" aria-hidden="true" />
            <span className="reticle-corner tr" aria-hidden="true" />
            <span className="reticle-corner bl" aria-hidden="true" />
            <span className="reticle-corner br" aria-hidden="true" />

            {/* Interactive horizontal row intensity probe line */}
            <div
              className="profile-slice-line"
              style={{ top: `${(clampedRow / Math.max(1, imgH - 1)) * 100}%` }}
              aria-hidden="true"
            >
              <span className="profile-slice-tag mono">y={clampedRow}</span>
            </div>

            {scanning && (
              <div
                className="scan-unscanned"
                style={{ transform: `scaleY(${Math.max(0, 1 - scanProgress)})` }}
                aria-hidden="true"
              />
            )}

            {scanning && (
              <div
                className="scan-rig"
                style={{ transform: `translateY(${scanProgress * 100}%)` }}
                aria-hidden="true"
              >
                <div className="scan-afterglow" />
                <div className="scan-laser" />
                <span className="scan-y-tag mono">
                  y = {Math.round(scanY)} / {imgH}
                </span>
              </div>
            )}

            {result && (
              <svg
                className="specimen-svg"
                viewBox={`0 0 ${imgW} ${imgH}`}
                preserveAspectRatio="none"
                aria-hidden="true"
              >
                {visibleBoxes.map(({ box, index }) => {
                  const [x0, y0, x1, y1] = box;
                  const bw = Math.max(1, x1 - x0 + 1);
                  const bh = Math.max(1, y1 - y0 + 1);
                  const isFullFrameBorder = bw > imgW * 0.9 && bh > imgH * 0.9;
                  const isFeatured = featuredSet.has(index);
                  const perimeter = 2 * (bw + bh);
                  const tick = Math.min(18, Math.max(6, Math.min(bw, bh) * 0.24));
                  return (
                    <g key={index}>
                      <rect
                        x={x0}
                        y={y0}
                        width={bw}
                        height={bh}
                        fill={isFeatured ? 'rgba(255, 159, 10, 0.08)' : 'none'}
                        stroke="#FF9F0A"
                        strokeOpacity={isFullFrameBorder ? 0.22 : isFeatured ? 0.95 : 0.48}
                        strokeWidth={isFullFrameBorder ? 1.2 : isFeatured ? 2.2 : 1.2}
                        strokeDasharray={perimeter}
                        style={{
                          animation: prefersReduced
                            ? 'none'
                            : 'drawRect 380ms cubic-bezier(0.16,1,0.3,1) forwards',
                        }}
                      />
                      {isFeatured && (
                        <g
                          style={{
                            transformOrigin: `${x0 + bw / 2}px ${y0 + bh / 2}px`,
                            animation: prefersReduced
                              ? 'none'
                              : 'reticleLock 320ms cubic-bezier(0.16,1,0.3,1) forwards',
                          }}
                        >
                          <path
                            d={`M ${x0} ${y0 + tick} L ${x0} ${y0} L ${x0 + tick} ${y0}`}
                            fill="none"
                            stroke="#FFD480"
                            strokeWidth="3"
                          />
                          <path
                            d={`M ${x1 - tick} ${y0} L ${x1} ${y0} L ${x1} ${y0 + tick}`}
                            fill="none"
                            stroke="#FFD480"
                            strokeWidth="3"
                          />
                          <path
                            d={`M ${x0} ${y1 - tick} L ${x0} ${y1} L ${x0 + tick} ${y1}`}
                            fill="none"
                            stroke="#FFD480"
                            strokeWidth="3"
                          />
                          <path
                            d={`M ${x1 - tick} ${y1} L ${x1} ${y1} L ${x1} ${y1 - tick}`}
                            fill="none"
                            stroke="#FFD480"
                            strokeWidth="3"
                          />
                        </g>
                      )}
                    </g>
                  );
                })}
              </svg>
            )}

            {cursorCoords && (
              <span className="cursor-readout mono" aria-hidden="true">
                x={cursorCoords.x}, y={cursorCoords.y}
              </span>
            )}
          </div>
        </div>

        {/* Live 1-D Row Intensity Oscilloscope + 256-Bin Histogram + Telemetry */}
        <div className="bench-scope-col">
          <SignalScope
            imageSrc={imageUrl}
            imageShape={[imgH, imgW]}
            scanRow={clampedRow}
            onScanRowChange={setScanRow}
            boxes={result?.boxes ?? []}
            showHistogram
          />

          <div className="bench-readout-strip" role="status" aria-live="polite">
            <div className="bench-readout-cell">
              <span className="mono" style={{ fontSize: 10.5, color: 'var(--chamber-muted)' }}>
                DETECTED REGIONS
              </span>
              <span className="tabular" style={{ fontSize: 25, fontWeight: 800, color: 'var(--laser-hot)' }}>
                {loading ? '…' : error ? 'ERR' : visibleBoxes.length}
              </span>
              <span className="mono" style={{ fontSize: 10.5, color: 'var(--chamber-muted)' }}>
                {result ? `Pipeline ${result.pipeline.toUpperCase()} · ${result.decision}` : 'POST /api/analyze'}
              </span>
            </div>

            <div className="bench-readout-cell">
              <span className="mono" style={{ fontSize: 10.5, color: 'var(--chamber-muted)' }}>
                DEFECT AREA
              </span>
              <span className="tabular" style={{ fontSize: 25, fontWeight: 800, color: '#ffffff' }}>
                {loading ? '…' : result ? `${liveAreaPct.toFixed(1)}%` : '—'}
              </span>
              <span className="mono" style={{ fontSize: 10.5, color: 'var(--chamber-muted)' }}>
                {imgW}×{imgH} uint8
              </span>
            </div>

            <div className="bench-readout-cell">
              <span className="mono" style={{ fontSize: 10.5, color: 'var(--chamber-muted)' }}>
                CPU RUNTIME
              </span>
              <span className="tabular" style={{ fontSize: 25, fontWeight: 800, color: '#ffffff' }}>
                {loading ? '…' : result ? `${Math.round(result.total_time_s * 1000)} ms` : '—'}
              </span>
              <span className="mono" style={{ fontSize: 10.5, color: 'var(--chamber-muted)' }}>
                {error ? error : 'zero GPU / zero weights'}
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
