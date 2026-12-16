import { Suspense, lazy, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { useReducedMotion } from 'framer-motion';
import { ArrowUpRight, RotateCcw, Box, Square, Grid3x3, Activity } from 'lucide-react';
import { CountUp } from '../components/CountUp';
import { SignalScope } from '../components/SignalScope';
import type { WaferRenderMode } from '../components/Wafer3D';
import {
  analyzeCell,
  fetchPipelines,
  fetchResults,
  type AnalyzeResponse,
  type PipelineInfo,
  type PipelineKey,
  type ResultsResponse,
} from '../lib/api';
import { HERO_CELL, resolveSample } from '../lib/samples';

const Wafer3D = lazy(() =>
  import('../components/Wafer3D').then((m) => ({ default: m.Wafer3D })),
);

const STAGE_LABELS: Record<string, string> = {
  input: 'Input',
  enhancement: 'Enhancement',
  restoration: 'Restoration',
  frequency: 'Busbar notch',
  segmentation: 'Segmentation',
  morphology: 'Morphology',
  final_mask: 'Final mask',
};

function formatDelta(delta: number | null | undefined): string {
  if (delta == null) return '';
  if (Math.abs(delta) < 0.05) return 'no change';
  return `${delta > 0 ? '+' : ''}${delta.toFixed(0)}%`;
}

export function HomePage() {
  const prefersReduced = useReducedMotion();
  const [results, setResults] = useState<ResultsResponse | null>(null);
  const [pipelines, setPipelines] = useState<PipelineInfo[]>([]);
  const [apiError, setApiError] = useState<string | null>(null);

  const [pipeline, setPipeline] = useState<PipelineKey>('a');
  const [renderMode, setRenderMode] = useState<WaferRenderMode>('relief');
  const [scanTrigger, setScanTrigger] = useState<number>(1);
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [analyzing, setAnalyzing] = useState<boolean>(true);
  const [imageUrl, setImageUrl] = useState<string>('/samples/img000006.jpg');

  const [scopeOpen, setScopeOpen] = useState<boolean>(false);
  const [scanRow, setScanRow] = useState<number>(420);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([fetchResults(controller.signal), fetchPipelines(controller.signal)])
      .then(([resData, pipeData]) => {
        setResults(resData);
        setPipelines(pipeData);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setApiError(err instanceof Error ? err.message : 'Unable to reach API.');
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    setAnalyzing(true);

    (async () => {
      try {
        const resolved = await resolveSample(HERO_CELL);
        const url = resolved.url || '/samples/img000006.jpg';
        if (active) setImageUrl(url);
        const imgRes = await fetch(url, { signal: controller.signal });
        if (!imgRes.ok) return;
        const blob = await imgRes.blob();
        const data = await analyzeCell({
          image: blob,
          filename: url.split('/').pop() || 'img000006.jpg',
          pipeline,
          signal: controller.signal,
        });
        if (!active) return;
        setAnalysis(data);
        setAnalyzing(false);
        setScanTrigger((n) => n + 1);
      } catch (err) {
        if (!active || (err instanceof DOMException && err.name === 'AbortError')) return;
        setAnalyzing(false);
      }
    })();

    return () => {
      active = false;
      controller.abort();
    };
  }, [pipeline]);

  const [imgH, imgW] = analysis?.image_shape ?? [775, 776];
  const headline = results?.headline;
  const f1 = headline?.metrics['f1_iou0.3'];
  const countErr = headline?.metrics.count_error_mean;
  const iou = headline?.metrics.box_union_iou;
  const activePipeInfo = pipelines.find((p) => p.id === pipeline);

  return (
    <>
      {/* Full-Viewport 100dvh Interactive 3D Height-Mapped Silicon Wafer Stage */}
      <section className="stage-hero" aria-label="Interactive 3D solar wafer showcase">
        <div className="stage-canvas-layer">
          <Suspense
            fallback={
              <div className="wafer3d-fallback">
                <img
                  src={imageUrl}
                  alt="Near-infrared electroluminescence image of polycrystalline solar cell img000006"
                  width={776}
                  height={775}
                  fetchPriority="high"
                  className="wafer3d-fallback-img"
                />
              </div>
            }
          >
            <Wafer3D
              imageSrc={imageUrl}
              imageShape={[imgH, imgW]}
              boxes={analysis?.boxes ?? []}
              mode={renderMode}
              reliefDepth={0.28}
              scanTrigger={scanTrigger}
              probeRowNorm={scopeOpen ? scanRow / Math.max(1, imgH - 1) : null}
              reducedMotion={Boolean(prefersReduced)}
              heroLayout
            />
          </Suspense>
        </div>

        <div className="stage-vignette" aria-hidden="true" />

        <div className="stage-drag-hint mono" aria-hidden="true">
          Drag wafer to rotate in 3D
        </div>

        <div className="stage-hud-bottom">
          <div className="wrap stage-hud-grid">
            <div>
              <h1 className="hero-display">Solar silicon, decoded.</h1>
              <p className="hero-sub">
                Training-free defect localization in near-infrared electroluminescence cells using
                classical image processing only.
              </p>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10 }}>
                <Link to="/demo" className="pill-btn pill-lumen">
                  Open inspection studio
                  <ArrowUpRight size={16} aria-hidden="true" />
                </Link>
                <Link to="/how-it-works" className="pill-btn pill-glass">
                  Explore signal stages
                </Link>
              </div>
            </div>

            {/* Translucent Floating Optical Control Dock */}
            <div className="stage-controls-dock">
              <div className="stage-controls-row">
                <div className="seg-group" role="group" aria-label="3D wafer view mode">
                  <button
                    type="button"
                    className={`seg-item${renderMode === 'relief' ? ' active' : ''}`}
                    aria-pressed={renderMode === 'relief'}
                    onClick={() => setRenderMode('relief')}
                  >
                    <Box size={13} aria-hidden="true" />
                    3D Relief
                  </button>
                  <button
                    type="button"
                    className={`seg-item${renderMode === 'flat' ? ' active' : ''}`}
                    aria-pressed={renderMode === 'flat'}
                    onClick={() => setRenderMode('flat')}
                  >
                    <Square size={12} aria-hidden="true" />
                    2D Optical
                  </button>
                  <button
                    type="button"
                    className={`seg-item${renderMode === 'wireframe' ? ' active' : ''}`}
                    aria-pressed={renderMode === 'wireframe'}
                    onClick={() => setRenderMode('wireframe')}
                  >
                    <Grid3x3 size={13} aria-hidden="true" />
                    Terrain
                  </button>
                </div>

                <div className="seg-group" role="radiogroup" aria-label="Active pipeline">
                  {(['a', 'b', 'c'] as PipelineKey[]).map((key) => (
                    <button
                      key={key}
                      type="button"
                      role="radio"
                      aria-checked={pipeline === key}
                      className={`seg-item mono${pipeline === key ? ' active-amber' : ''}`}
                      onClick={() => setPipeline(key)}
                    >
                      {key.toUpperCase()}
                    </button>
                  ))}
                </div>

                <button
                  type="button"
                  className="pill-btn pill-glass pill-sm"
                  onClick={() => setScanTrigger((n) => n + 1)}
                  disabled={!analysis}
                  aria-label="Replay laser scan"
                >
                  <RotateCcw size={13} aria-hidden="true" />
                  Scan
                </button>
              </div>

              <div className="stage-live-metrics mono" role="status" aria-live="polite">
                {analyzing ? (
                  <span>Running Pipeline {pipeline.toUpperCase()} on {HERO_CELL.id}…</span>
                ) : analysis ? (
                  <>
                    <span>
                      <strong style={{ color: 'var(--amber-hot)' }}>{analysis.count}</strong> regions
                    </span>
                    <span>
                      <strong>{analysis.area_pct.toFixed(1)}%</strong> area
                    </span>
                    <span>
                      <strong>{Math.round(analysis.total_time_s * 1000)} ms</strong> CPU
                    </span>
                    <span>{HERO_CELL.id} (dev)</span>
                  </>
                ) : (
                  <span>{HERO_CELL.id} (dev, PVEL-AD)</span>
                )}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Band 2 — Live Stage Cinema (Real intermediate frames from POST /api/analyze, zero generic 3-card grid) */}
      <section className="horizon-section">
        <div className="wrap">
          <div className="horizon-head">
            <div>
              <h2 className="section-display">
                Live pipeline telemetry
              </h2>
              <p style={{ margin: '10px 0 0', fontSize: 15, color: 'var(--ink-soft)', maxWidth: '58ch' }}>
                {activePipeInfo
                  ? `${activePipeInfo.label} (${activePipeInfo.config_path}): ${activePipeInfo.description}`
                  : 'Inspect every intermediate uint8 image and binary mask produced live by Python.'}
              </p>
            </div>

            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10 }}>
              <div className="seg-group" role="radiogroup" aria-label="Cinema pipeline">
                {(['a', 'b', 'c'] as PipelineKey[]).map((key) => (
                  <button
                    key={key}
                    type="button"
                    role="radio"
                    aria-checked={pipeline === key}
                    className={`seg-item${pipeline === key ? ' active' : ''}`}
                    onClick={() => setPipeline(key)}
                  >
                    Pipeline {key.toUpperCase()}
                    {key === 'c' ? ' · Notch' : ''}
                  </button>
                ))}
              </div>

              <button
                type="button"
                className={`pill-btn pill-glass pill-sm${scopeOpen ? ' active-cyan' : ''}`}
                aria-pressed={scopeOpen}
                onClick={() => setScopeOpen((v) => !v)}
              >
                <Activity size={14} aria-hidden="true" />
                {scopeOpen ? 'Hide signal scope' : '1-D row scope'}
              </button>
            </div>
          </div>

          {analysis && (
            <div className="cinema-strip">
              {analysis.stages.map((stage, idx) => (
                <Link
                  key={`${analysis.pipeline}-${stage.name}`}
                  to={`/demo?pipeline=${analysis.pipeline}`}
                  className="cinema-frame"
                  style={{ textDecoration: 'none' }}
                >
                  <div className="cinema-thumb">
                    <img
                      src={`data:image/png;base64,${stage.png_base64}`}
                      alt={`${STAGE_LABELS[stage.name] || stage.name} output of Pipeline ${analysis.pipeline.toUpperCase()}`}
                      loading="lazy"
                    />
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', fontSize: 13 }}>
                    <span style={{ fontWeight: 600, color: 'var(--ink)' }}>
                      {idx + 1}. {STAGE_LABELS[stage.name] || stage.name}
                    </span>
                    <span className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
                      {stage.time_s != null ? `${Math.round(stage.time_s * 1000)} ms` : 'uint8'}
                    </span>
                  </div>
                </Link>
              ))}
            </div>
          )}

          {scopeOpen && (
            <div style={{ marginTop: 28, borderTop: '1px solid var(--hair)', paddingTop: 12 }}>
              <SignalScope
                imageSrc={imageUrl}
                imageShape={[imgH, imgW]}
                scanRow={scanRow}
                onScanRowChange={setScanRow}
                boxes={analysis?.boxes ?? []}
                showHistogram
              />
            </div>
          )}
        </div>
      </section>

      {/* Band 3 — Open Borderless Live Benchmark Horizon (100% live from GET /api/results) */}
      <section className="horizon-section" style={{ paddingBottom: 'clamp(64px, 8vw, 112px)' }}>
        <div className="wrap">
          <div className="horizon-head">
            <div>
              <h2 className="section-display">
                {headline
                  ? `${headline.subject_label} vs ${headline.baseline_label}`
                  : 'Measured on PVEL-AD'}
              </h2>
              <p style={{ margin: '10px 0 0', fontSize: 14.5, color: 'var(--ink-muted)' }}>
                Streamed live from <code className="mono">experiments/experiment_log.csv</code> via{' '}
                <code className="mono">GET /api/results</code> — never hard-coded.
              </p>
            </div>

            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10 }}>
              {headline && (
                <span className="meta-chip meta-chip-cyan">
                  {headline.split} split · n = {headline.image_count?.toLocaleString()}
                </span>
              )}
              <Link to="/results" className="pill-btn pill-glass pill-sm">
                Explore all studies
                <ArrowUpRight size={14} aria-hidden="true" />
              </Link>
            </div>
          </div>

          {apiError ? (
            <div className="callout callout-error" role="alert">
              Unable to reach <code className="mono">GET /api/results</code> ({apiError}).
            </div>
          ) : (
            <div className="horizon-numbers">
              <div className="horizon-stat">
                <span style={{ fontSize: 13.5, color: 'var(--ink-muted)' }}>F1 at IoU 0.3</span>
                <div className="horizon-num glow tabular">
                  <CountUp value={f1?.value} decimals={3} />
                </div>
                <span className="mono" style={{ fontSize: 12.5, color: 'var(--ink-soft)' }}>
                  {f1?.baseline_formatted
                    ? `${formatDelta(f1.delta_pct)} vs ${f1.baseline_formatted} baseline`
                    : 'Loading…'}
                </span>
              </div>

              <div className="horizon-stat">
                <span style={{ fontSize: 13.5, color: 'var(--ink-muted)' }}>Mean count error</span>
                <div className="horizon-num tabular">
                  <CountUp value={countErr?.value} decimals={1} />
                </div>
                <span className="mono" style={{ fontSize: 12.5, color: 'var(--ink-soft)' }}>
                  {countErr?.baseline_formatted
                    ? `${formatDelta(countErr.delta_pct)} vs ${countErr.baseline_formatted} boxes/cell`
                    : 'Loading…'}
                </span>
              </div>

              <div className="horizon-stat">
                <span style={{ fontSize: 13.5, color: 'var(--ink-muted)' }}>Box-union IoU (primary)</span>
                <div className="horizon-num tabular">
                  <CountUp value={iou?.mean} decimals={3} />
                </div>
                <span className="mono" style={{ fontSize: 12.5, color: 'var(--ink-soft)' }}>
                  {iou?.std_formatted
                    ? `± ${iou.std_formatted} (baseline ${iou.baseline_formatted})`
                    : 'Loading…'}
                </span>
              </div>
            </div>
          )}
        </div>
      </section>
    </>
  );
}
