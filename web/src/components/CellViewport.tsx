import { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react';
import { useReducedMotion } from 'framer-motion';
import { ZoomIn, ZoomOut, RotateCcw, Download, SlidersHorizontal, Activity, Box } from 'lucide-react';
import { SignalScope } from './SignalScope';

const Wafer3D = lazy(() =>
  import('./Wafer3D').then((m) => ({ default: m.Wafer3D })),
);

export type ViewMode = 'original' | 'split' | 'boxes' | '3d';

interface CellViewportProps {
  originalSrc: string;
  activeStageSrc?: string | null;
  activeStageLabel?: string;
  imageShape: [number, number];
  boxes: [number, number, number, number][];
  groundTruthBoxes?: [number, number, number, number][] | null;
  selectedBoxIndex?: number | null;
  onSelectBox?: (index: number | null) => void;
  showBoxesOnActiveStage?: boolean;
  pipelineLabel?: string;
}

export function CellViewport({
  originalSrc,
  activeStageSrc,
  activeStageLabel,
  imageShape,
  boxes,
  groundTruthBoxes,
  selectedBoxIndex = null,
  onSelectBox,
  showBoxesOnActiveStage = true,
  pipelineLabel = 'Overlay',
}: CellViewportProps) {
  const prefersReduced = useReducedMotion();
  const [mode, setMode] = useState<ViewMode>('split');
  const [splitPct, setSplitPct] = useState<number>(48);
  const [loupeEnabled, setLoupeEnabled] = useState<boolean>(false);
  const [scopeOpen, setScopeOpen] = useState<boolean>(false);
  const [scanRow, setScanRow] = useState<number>(Math.round(imageShape[0] * 0.52));
  const [zoomScale, setZoomScale] = useState<number>(1);
  const [showGt, setShowGt] = useState<boolean>(true);
  const [draggingSplit, setDraggingSplit] = useState<boolean>(false);
  const [pointerPos, setPointerPos] = useState<{
    pctX: number;
    pctY: number;
    px: number;
    py: number;
  } | null>(null);
  const frameRef = useRef<HTMLDivElement | null>(null);

  const [imgH, imgW] = imageShape;
  const displaySrc = activeStageSrc || originalSrc;
  const isViewingIntermediate = Boolean(activeStageSrc && !showBoxesOnActiveStage);

  const updateSplitFromClientX = useCallback((clientX: number) => {
    const rect = frameRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const pct = Math.max(4, Math.min(96, ((clientX - rect.left) / rect.width) * 100));
    setSplitPct(Math.round(pct));
  }, []);

  useEffect(() => {
    if (!draggingSplit) return;
    const onMove = (e: PointerEvent) => updateSplitFromClientX(e.clientX);
    const onUp = () => setDraggingSplit(false);
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
  }, [draggingSplit, updateSplitFromClientX]);

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const pctX = Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100));
    const pctY = Math.max(0, Math.min(100, ((e.clientY - rect.top) / rect.height) * 100));
    const px = Math.round((pctX / 100) * (imgW - 1));
    const py = Math.round((pctY / 100) * (imgH - 1));
    setPointerPos({ pctX, pctY, px, py });
    if (scopeOpen) setScanRow(py);
  };

  const handleExportPng = () => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = imgW;
      canvas.height = imgH;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(img, 0, 0, imgW, imgH);

      if (showBoxesOnActiveStage && mode !== 'original') {
        if (showGt && groundTruthBoxes?.length) {
          ctx.save();
          ctx.strokeStyle = '#38BDF8';
          ctx.lineWidth = Math.max(2, imgW / 400);
          ctx.setLineDash([8, 6]);
          for (const [x0, y0, x1, y1] of groundTruthBoxes) {
            ctx.strokeRect(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
          }
          ctx.restore();
        }
        ctx.save();
        ctx.strokeStyle = '#F5A623';
        ctx.lineWidth = Math.max(2, imgW / 420);
        for (const [x0, y0, x1, y1] of boxes) {
          ctx.strokeRect(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
        }
        ctx.restore();
      }
      const link = document.createElement('a');
      link.download = `solarscan-${pipelineLabel.toLowerCase().replace(/\s+/g, '-')}.png`;
      link.href = canvas.toDataURL('image/png');
      link.click();
    };
    img.src = displaySrc;
  };

  const overlayClip =
    mode === 'split' && !isViewingIntermediate
      ? `inset(0 0 0 ${splitPct}%)`
      : mode === 'original' && !isViewingIntermediate
        ? 'inset(0 0 0 100%)'
        : 'none';

  const clampedRow = Math.max(0, Math.min(imgH - 1, scanRow));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', flex: 1, minWidth: 0 }}>
      <div className="viewport-bar">
        {!isViewingIntermediate ? (
          <div className="seg-group" role="group" aria-label="View mode">
            {(['split', 'boxes', '3d', 'original'] as ViewMode[]).map((m) => (
              <button
                key={m}
                type="button"
                className={`seg-item${mode === m ? ' active' : ''}`}
                aria-pressed={mode === m}
                onClick={() => setMode(m)}
              >
                {m === '3d' && <Box size={13} aria-hidden="true" />}
                {m === 'original' ? 'Original' : m === 'split' ? 'Split' : m === 'boxes' ? 'Boxes' : '3D Relief'}
              </button>
            ))}
          </div>
        ) : (
          <span className="meta-chip meta-chip-amber">Stage: {activeStageLabel}</span>
        )}

        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 6 }}>
          <button
            type="button"
            className={`pill-btn pill-glass pill-sm${scopeOpen ? ' active-cyan' : ''}`}
            aria-pressed={scopeOpen}
            onClick={() => setScopeOpen((v) => !v)}
          >
            <Activity size={13} aria-hidden="true" />
            Row scope
          </button>

          {mode !== '3d' && (
            <>
              <button
                type="button"
                className={`pill-btn pill-glass pill-sm${loupeEnabled ? ' active-amber' : ''}`}
                aria-pressed={loupeEnabled}
                onClick={() => setLoupeEnabled((v) => !v)}
              >
                <ZoomIn size={13} aria-hidden="true" />
                Loupe 2.5×
              </button>

              <button
                type="button"
                className="pill-btn pill-glass pill-sm"
                aria-label="Zoom out"
                disabled={zoomScale <= 1}
                onClick={() => setZoomScale((z) => Math.max(1, Number((z - 0.5).toFixed(1))))}
              >
                <ZoomOut size={13} aria-hidden="true" />
              </button>
              <span className="mono" style={{ fontSize: 11.5, color: 'var(--ink-muted)', minWidth: 32, textAlign: 'center' }}>
                {zoomScale.toFixed(1)}×
              </span>
              <button
                type="button"
                className="pill-btn pill-glass pill-sm"
                aria-label="Zoom in"
                disabled={zoomScale >= 3}
                onClick={() => setZoomScale((z) => Math.min(3, Number((z + 0.5).toFixed(1))))}
              >
                <ZoomIn size={13} aria-hidden="true" />
              </button>
              {zoomScale > 1 && (
                <button
                  type="button"
                  className="pill-btn pill-glass pill-sm"
                  aria-label="Reset zoom"
                  onClick={() => setZoomScale(1)}
                >
                  <RotateCcw size={12} aria-hidden="true" />
                </button>
              )}
            </>
          )}

          {groundTruthBoxes && groundTruthBoxes.length > 0 && !isViewingIntermediate && (
            <button
              type="button"
              className={`pill-btn pill-glass pill-sm${showGt ? ' active-cyan' : ''}`}
              aria-pressed={showGt}
              onClick={() => setShowGt((v) => !v)}
            >
              GT overlay
            </button>
          )}

          <button type="button" className="pill-btn pill-glass pill-sm" onClick={handleExportPng}>
            <Download size={13} aria-hidden="true" />
            PNG
          </button>
        </div>
      </div>

      {mode === 'split' && !isViewingIntermediate && (
        <div className="split-range-strip">
          <label
            htmlFor="demo-split-range"
            className="mono"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              fontSize: 11,
              color: 'var(--ink-muted)',
              whiteSpace: 'nowrap',
            }}
          >
            <SlidersHorizontal size={12} aria-hidden="true" />
            Split {splitPct}%
          </label>
          <input
            id="demo-split-range"
            type="range"
            min={4}
            max={96}
            value={splitPct}
            onChange={(e) => setSplitPct(Number(e.target.value))}
            className="optical-range"
          />
        </div>
      )}

      <div className="viewport-stage">
        {mode === '3d' && !isViewingIntermediate ? (
          <div className="demo-3d-wrap">
            <Suspense
              fallback={
                <div className="wafer3d-fallback">
                  <img src={originalSrc} alt="Solar cell 3D relief loading" className="wafer3d-fallback-img" />
                </div>
              }
            >
              <Wafer3D
                imageSrc={originalSrc}
                imageShape={imageShape}
                boxes={boxes}
                groundTruthBoxes={showGt ? groundTruthBoxes : null}
                selectedBoxIndex={selectedBoxIndex}
                mode="relief"
                reliefDepth={0.28}
                probeRowNorm={scopeOpen ? clampedRow / Math.max(1, imgH - 1) : null}
                reducedMotion={Boolean(prefersReduced)}
              />
            </Suspense>
            <span className="corner-label left mono">Drag to orbit 3D silicon relief</span>
            <span className="corner-label right mono">{pipelineLabel}</span>
          </div>
        ) : (
          <div
            ref={frameRef}
            className="optical-frame"
            style={{ aspectRatio: `${imgW} / ${imgH}` }}
            onPointerMove={handlePointerMove}
            onPointerLeave={() => setPointerPos(null)}
          >
            <div
              className="optical-zoom-plane"
              style={{
                transform: `scale(${zoomScale})`,
                transformOrigin: pointerPos
                  ? `${pointerPos.pctX}% ${pointerPos.pctY}%`
                  : '50% 50%',
              }}
            >
              <img
                src={isViewingIntermediate ? displaySrc : originalSrc}
                alt={
                  isViewingIntermediate
                    ? `Pipeline stage ${activeStageLabel}`
                    : 'Electroluminescence solar cell'
                }
                className="optical-img"
              />

              {!isViewingIntermediate && (
                <svg
                  className="optical-svg"
                  style={{ clipPath: overlayClip }}
                  viewBox={`0 0 ${imgW} ${imgH}`}
                  preserveAspectRatio="none"
                >
                  {showGt &&
                    groundTruthBoxes?.map((box, idx) => {
                      const [x0, y0, x1, y1] = box;
                      const bw = Math.max(1, x1 - x0 + 1);
                      const bh = Math.max(1, y1 - y0 + 1);
                      return (
                        <g key={`gt-${idx}`}>
                          <rect
                            x={x0}
                            y={y0}
                            width={bw}
                            height={bh}
                            fill="rgba(56, 189, 248, 0.08)"
                            stroke="#38BDF8"
                            strokeWidth={Math.max(2, imgW / 280)}
                            strokeDasharray={`${Math.max(8, imgW / 80)} ${Math.max(5, imgW / 120)}`}
                          />
                          <rect
                            x={x0}
                            y={Math.max(0, y0 - Math.max(18, imgH / 42))}
                            width={Math.max(34, imgW / 24)}
                            height={Math.max(18, imgH / 42)}
                            fill="#38BDF8"
                          />
                          <text
                            x={x0 + 5}
                            y={Math.max(13, y0 - 4)}
                            fill="#04060A"
                            fontFamily="monospace"
                            fontSize={Math.max(12, imgH / 56)}
                            fontWeight="700"
                          >
                            GT
                          </text>
                        </g>
                      );
                    })}

                  {boxes.map((box, idx) => {
                    const [x0, y0, x1, y1] = box;
                    const bw = Math.max(1, x1 - x0 + 1);
                    const bh = Math.max(1, y1 - y0 + 1);
                    const isSelected = selectedBoxIndex === idx;
                    const isFullBorder = bw > imgW * 0.9 && bh > imgH * 0.9;
                    const perimeter = 2 * (bw + bh);
                    return (
                      <g
                        key={`pred-${idx}`}
                        style={{ cursor: onSelectBox ? 'pointer' : 'default' }}
                        onClick={() => onSelectBox?.(isSelected ? null : idx)}
                      >
                        <rect
                          x={x0}
                          y={y0}
                          width={bw}
                          height={bh}
                          fill={isSelected ? 'rgba(245, 166, 35, 0.24)' : 'none'}
                          stroke={isSelected ? '#FFD480' : '#F5A623'}
                          strokeOpacity={isFullBorder && !isSelected ? 0.28 : 0.92}
                          strokeWidth={
                            isSelected
                              ? Math.max(3, imgW / 200)
                              : Math.max(1.5, imgW / 400)
                          }
                          strokeDasharray={perimeter}
                          style={{
                            animation: prefersReduced
                              ? 'none'
                              : `drawRect 320ms cubic-bezier(0.16,1,0.3,1) ${Math.min(idx * 14, 240)}ms backwards`,
                          }}
                        />
                        {isSelected && (
                          <>
                            <rect
                              x={x0}
                              y={Math.max(0, y0 - Math.max(20, imgH / 38))}
                              width={Math.max(44, imgW / 18)}
                              height={Math.max(20, imgH / 38)}
                              fill="#F5A623"
                            />
                            <text
                              x={x0 + 5}
                              y={Math.max(14, y0 - 4)}
                              fill="#04060A"
                              fontFamily="monospace"
                              fontSize={Math.max(12, imgH / 54)}
                              fontWeight="700"
                            >
                              #{idx + 1}
                            </text>
                          </>
                        )}
                      </g>
                    );
                  })}
                </svg>
              )}
            </div>

            {scopeOpen && (
              <div
                className="profile-slice-line"
                style={{ top: `${(clampedRow / Math.max(1, imgH - 1)) * 100}%` }}
                aria-hidden="true"
              >
                <span className="profile-slice-tag mono">y={clampedRow}</span>
              </div>
            )}

            {mode === 'split' && !isViewingIntermediate && (
              <>
                <div className="split-blade" style={{ left: `${splitPct}%` }} aria-hidden="true" />
                <button
                  type="button"
                  className="split-grip"
                  style={{ left: `${splitPct}%` }}
                  aria-label="Drag to adjust before and after split"
                  onPointerDown={(e) => {
                    e.preventDefault();
                    setDraggingSplit(true);
                  }}
                >
                  <span aria-hidden="true">↔</span>
                </button>
                <span className="corner-label left mono">Original</span>
                <span className="corner-label right mono">{pipelineLabel}</span>
              </>
            )}

            {loupeEnabled && pointerPos && (
              <div
                className="optical-loupe"
                style={{
                  left: `${Math.min(82, Math.max(18, pointerPos.pctX))}%`,
                  top: `${Math.min(82, Math.max(18, pointerPos.pctY))}%`,
                }}
                aria-hidden="true"
              >
                <div
                  className="optical-loupe-img"
                  style={{
                    backgroundImage: `url(${displaySrc})`,
                    backgroundPosition: `${pointerPos.pctX}% ${pointerPos.pctY}%`,
                  }}
                />
                <span className="loupe-cross-h" />
                <span className="loupe-cross-v" />
                <span className="loupe-readout mono">
                  2.5× ({pointerPos.px}, {pointerPos.py})
                </span>
              </div>
            )}

            {pointerPos && (
              <span className="cursor-readout mono" aria-hidden="true">
                {pointerPos.px}, {pointerPos.py} px
              </span>
            )}
          </div>
        )}
      </div>

      {scopeOpen && (
        <div style={{ borderTop: '1px solid var(--hair)', paddingInline: 24 }}>
          <SignalScope
            imageSrc={displaySrc}
            imageShape={imageShape}
            scanRow={clampedRow}
            onScanRowChange={setScanRow}
            boxes={isViewingIntermediate ? [] : boxes}
            showHistogram={false}
            compact
          />
        </div>
      )}
    </div>
  );
}
