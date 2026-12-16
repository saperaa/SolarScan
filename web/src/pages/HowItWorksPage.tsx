import { useEffect, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { AnimatePresence, motion } from 'framer-motion';
import { ArrowUpRight } from 'lucide-react';
import {
  analyzeCell,
  fetchPipelines,
  type AnalyzeResponse,
  type PipelineInfo,
  type PipelineKey,
  type PipelineStageBlock,
} from '../lib/api';
import { HERO_CELL, resolveSample } from '../lib/samples';
import { PipelineDiagram } from '../components/PipelineDiagram';
import { FrequencyExplorer } from '../components/FrequencyExplorer';

function explainStage(stage: PipelineStageBlock, pipeId: PipelineKey): string {
  const ops = stage.operations.join(' ');
  switch (stage.id) {
    case 'input':
      return 'Loads one raw near-infrared EL cell through src.data.load_image as a single-channel uint8 (H, W) array in [0, 255]. Pixel parameters scale automatically with image width relative to reference_width: 1024 so 512x512 and 1024x1024 cells receive identical physical kernel sizes.';
    case 'enhancement':
      if (ops.includes('flatten_background')) {
        return 'Subtracts a wide box-blur illumination estimate and restores mean intensity, flattening uneven silicon brightness so local dark cracks stand out evenly across the wafer.';
      }
      if (ops.includes('gamma')) {
        return 'Redistributes dark mid-tones via power-law gamma correction so low-contrast defects separate more cleanly from active polycrystalline silicon before denoising.';
      }
      return 'Stretches dynamic range between the 1st and 99th percentiles and applies Gaussian smoothing (float64 internal, rounded to uint8) to suppress sensor grain before Otsu thresholding.';
    case 'restoration':
      return 'Applies a spatial order-statistic median filter to strip impulsive pixel noise while preserving sharp crack boundaries.';
    case 'frequency':
      return 'Computes the centred 2-D DFT, locates the strongest periodic busbar peaks outside the DC disc, rejects symmetric discs of radius d0 around each peak pair, and inverts back to uint8.';
    case 'segmentation':
      if (ops.includes('adaptive')) {
        return 'Thresholds each pixel against its local neighbourhood mean minus offset C (via integral image), outputting a bool (H, W) mask resilient to residual shading.';
      }
      return 'Picks Otsu’s global histogram threshold maximising between-class variance, marking pixels <= T as dark defect candidates in a bool (H, W) mask.';
    case 'morphology':
      if (ops.includes('fill_holes')) {
        return 'Disk closing bridges thin breaks along cracks, 4-connected hole filling closes interior gaps, and disk opening prunes isolated grain-noise specks.';
      }
      if (ops.includes('closing')) {
        return 'Small disk opening removes isolated pixel noise, followed by wider disk closing to reconnect fragmented cracks and interrupted grid fingers.';
      }
      return 'Single 3x3 square opening (erosion followed by dilation with reflect borders) prunes tiny dark specks while keeping larger defect bodies.';
    case 'measurement':
      return pipeId === 'c'
        ? 'Pure-NumPy 8-connected components labelling discards regions below min_area or exceeding max_aspect (long thin grid lines), returning inclusive (x_min, y_min, x_max, y_max) boxes, count, and area %.'
        : 'Pure-NumPy 8-connected components labelling removes regions smaller than width-scaled min_area and extracts inclusive (x_min, y_min, x_max, y_max) boxes, defect count, and area %.';
    case 'decision':
      return 'Applies the explicit decision rule (count > 0 -> "defective", else "ok"), matching PipelineResult.decision across every pipeline.';
    default:
      return stage.operations.join(' + ');
  }
}

export function HowItWorksPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialPipe = ['a', 'b', 'c'].includes(searchParams.get('pipeline') || '')
    ? (searchParams.get('pipeline') as PipelineKey)
    : 'c';

  const [pipelines, setPipelines] = useState<PipelineInfo[]>([]);
  const [pipelinesError, setPipelinesError] = useState<string | null>(null);
  const [selectedPipeline, setSelectedPipeline] = useState<PipelineKey>(initialPipe);
  const [activeStageId, setActiveStageId] = useState<string>('input');
  const [showSvg, setShowSvg] = useState<boolean>(false);

  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [heroUrl, setHeroUrl] = useState<string>('/samples/img000006.jpg');
  const [loadingStageData, setLoadingStageData] = useState<boolean>(false);

  const cardRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  useEffect(() => {
    const controller = new AbortController();
    fetchPipelines(controller.signal)
      .then((list) => {
        setPipelines(list);
        setPipelinesError(null);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setPipelinesError(err instanceof Error ? err.message : 'Unable to reach /api/pipelines.');
      });
    return () => controller.abort();
  }, []);

  const currentPipeline = pipelines.find((p) => p.id === selectedPipeline) || null;

  useEffect(() => {
    const controller = new AbortController();
    let mounted = true;
    setLoadingStageData(true);
    setActiveStageId('input');

    (async () => {
      try {
        const resolved = await resolveSample(HERO_CELL);
        const url = resolved.url || '/samples/img000006.jpg';
        if (mounted) setHeroUrl(url);
        const res = await fetch(url, { signal: controller.signal });
        if (!res.ok) return;
        const blob = await res.blob();
        const data = await analyzeCell({
          image: blob,
          filename: url.split('/').pop() || 'img000006.jpg',
          pipeline: selectedPipeline,
          signal: controller.signal,
        });
        if (mounted) setAnalysis(data);
      } catch {
        // Diagrams and static figures remain usable
      } finally {
        if (mounted) setLoadingStageData(false);
      }
    })();

    return () => {
      mounted = false;
      controller.abort();
    };
  }, [selectedPipeline]);

  useEffect(() => {
    if (!currentPipeline) return;
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio);
        if (visible[0]) {
          const id = visible[0].target.getAttribute('data-stage-id');
          if (id) setActiveStageId(id);
        }
      },
      { rootMargin: '-28% 0px -46% 0px', threshold: [0.2, 0.55, 0.85] },
    );

    for (const stage of currentPipeline.stages) {
      const el = cardRefs.current[stage.id];
      if (el) observer.observe(el);
    }
    return () => observer.disconnect();
  }, [currentPipeline]);

  const handlePipelineSwitch = (key: PipelineKey) => {
    setSelectedPipeline(key);
    setSearchParams({ pipeline: key }, { replace: true });
  };

  const resolveStageImage = (
    stageId: string,
  ): { src: string; showBoxes: boolean; timeS: number | null; dtype: string } => {
    if (!analysis) return { src: heroUrl, showBoxes: false, timeS: null, dtype: 'uint8 (H, W)' };
    if (stageId === 'measurement' || stageId === 'decision') {
      return {
        src: heroUrl,
        showBoxes: true,
        timeS: analysis.timings_s.measurement ?? null,
        dtype: 'boxes, count, area %',
      };
    }
    const found = analysis.stages.find((s) => s.name === stageId);
    if (found) {
      return {
        src: `data:image/png;base64,${found.png_base64}`,
        showBoxes: false,
        timeS: found.time_s,
        dtype: `${found.dtype} (H, W)`,
      };
    }
    return { src: heroUrl, showBoxes: false, timeS: null, dtype: 'uint8 (H, W)' };
  };

  const visual = resolveStageImage(activeStageId);
  const [imgH, imgW] = analysis?.image_shape ?? [775, 776];

  return (
    <div>
      <header className="page-header">
        <div className="wrap">
          <h1 className="page-title">Stage by stage through the silicon wafer.</h1>
          <p className="page-lead">
            Every pipeline executes in a fixed typed sequence:{' '}
            <code className="mono">
              enhancement → restoration → frequency → segmentation → morphology → measurement
            </code>
            . The frequency-domain busbar notch belongs to Pipeline C; switch channels below to walk
            the exact stages and YAML parameters of A, B, or C on dev cell{' '}
            <code className="mono">img000006</code>.
          </p>
        </div>
      </header>

      <div className="wrap">
        <div className="story-toolbar">
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 14 }}>
            <div className="channel-switch" role="radiogroup" aria-label="Select pipeline">
              {(['a', 'b', 'c'] as PipelineKey[]).map((key) => {
                const info = pipelines.find((p) => p.id === key);
                const isSelected = selectedPipeline === key;
                return (
                  <button
                    key={key}
                    type="button"
                    role="radio"
                    aria-checked={isSelected}
                    className={`channel-btn${isSelected ? ' active' : ''}`}
                    onClick={() => handlePipelineSwitch(key)}
                  >
                    Pipeline {key.toUpperCase()}
                    {info?.has_frequency_notch ? ' (Busbar Notch)' : ''}
                  </button>
                );
              })}
            </div>

            {currentPipeline && (
              <span className="stamp">
                {currentPipeline.config_path}
                {currentPipeline.is_tuned ? ' · tuned' : ''}
              </span>
            )}
          </div>

          <button
            type="button"
            className={`btn btn-plate btn-sm${showSvg ? ' active' : ''}`}
            onClick={() => setShowSvg((v) => !v)}
          >
            {showSvg ? 'Interactive flow' : 'View report SVG'}
          </button>
        </div>

        {/* Scroll-driven Pipeline Story */}
        {pipelinesError ? (
          <div className="callout callout-error" role="alert" style={{ margin: '28px 0' }}>
            Could not load pipeline stage definitions from <code className="mono">GET /api/pipelines</code>{' '}
            ({pipelinesError}).
          </div>
        ) : !currentPipeline ? (
          <div style={{ minHeight: '92vh', padding: '44px 0', color: 'var(--ink-muted)' }} className="mono">
            Loading Pipeline {selectedPipeline.toUpperCase()} stages…
          </div>
        ) : (
          <div className="story-columns">
            <div className="story-sticky-col">
              <div className="story-chamber">
                <div className="optical-frame" style={{ aspectRatio: '1 / 1', maxWidth: '100%', cursor: 'default' }}>
                  <AnimatePresence mode="wait">
                    <motion.img
                      key={`${selectedPipeline}-${activeStageId}-${visual.showBoxes}`}
                      src={visual.src}
                      alt={`${currentPipeline.label} ${activeStageId} stage on dev cell img000006`}
                      className="optical-img"
                      initial={{ opacity: 0.25 }}
                      animate={{ opacity: 1 }}
                      exit={{ opacity: 0.25 }}
                      transition={{ duration: 0.22 }}
                    />
                  </AnimatePresence>

                  {visual.showBoxes && analysis && (
                    <svg
                      className="optical-svg"
                      viewBox={`0 0 ${imgW} ${imgH}`}
                      preserveAspectRatio="none"
                      aria-hidden="true"
                    >
                      {analysis.boxes.map((box, idx) => (
                        <rect
                          key={idx}
                          x={box[0]}
                          y={box[1]}
                          width={Math.max(1, box[2] - box[0] + 1)}
                          height={Math.max(1, box[3] - box[1] + 1)}
                          fill="none"
                          stroke="#FF9F0A"
                          strokeOpacity={
                            box[2] - box[0] > imgW * 0.9 && box[3] - box[1] > imgH * 0.9
                              ? 0.25
                              : 0.92
                          }
                          strokeWidth="1.6"
                        />
                      ))}
                    </svg>
                  )}

                  <span className="corner-label left mono">
                    {currentPipeline.label} · {activeStageId}
                  </span>
                  <span className="corner-label right mono" style={{ minWidth: 108, textAlign: 'right' }}>
                    {loadingStageData
                      ? 'computing…'
                      : visual.timeS != null
                        ? `${Math.round(visual.timeS * 1000)} ms`
                        : visual.dtype}
                  </span>
                </div>
              </div>

              {showSvg ? (
                <div className="plate" style={{ background: '#ffffff', padding: 16 }}>
                  <img
                    src={`/figures/pipeline_${selectedPipeline}.svg`}
                    alt={`Report typed block diagram for ${currentPipeline.label}`}
                    style={{ maxHeight: 540, width: 'auto', margin: '0 auto' }}
                  />
                </div>
              ) : (
                <PipelineDiagram
                  pipeline={currentPipeline}
                  activeStageId={activeStageId}
                  onSelectStage={(stageId) => {
                    setActiveStageId(stageId);
                    cardRefs.current[stageId]?.scrollIntoView({
                      behavior: 'smooth',
                      block: 'center',
                    });
                  }}
                />
              )}
            </div>

            <div>
              {currentPipeline.stages.map((stage, idx) => {
                const isActive = activeStageId === stage.id;
                const stageTiming = analysis?.timings_s[stage.id];
                return (
                  <button
                    key={stage.id}
                    ref={(el) => {
                      cardRefs.current[stage.id] = el;
                    }}
                    data-stage-id={stage.id}
                    type="button"
                    className={`story-chapter${isActive ? ' active' : ''}`}
                    onClick={() => setActiveStageId(stage.id)}
                  >
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'baseline',
                        gap: 12,
                        width: '100%',
                      }}
                    >
                      <span style={{ fontSize: 20, fontWeight: 800, letterSpacing: '-0.025em', color: 'var(--ink)' }}>
                        <span className="mono" style={{ color: 'var(--cobalt)', marginRight: 10, fontSize: 13 }}>
                          {String(idx + 1).padStart(2, '0')}
                        </span>
                        {stage.title}
                      </span>
                      <span className="mono" style={{ fontSize: 11.5, color: 'var(--ink-muted)' }}>
                        → {stage.output_type}
                      </span>
                    </div>

                    <div className="mono" style={{ fontSize: 12, fontWeight: 700, color: 'var(--cobalt)' }}>
                      {stage.operations.join('  +  ')}
                      {stageTiming != null && (
                        <span style={{ color: 'var(--ink-muted)', fontWeight: 400, marginLeft: 10 }}>
                          ({Math.round(stageTiming * 1000)} ms)
                        </span>
                      )}
                    </div>

                    <p style={{ margin: 0, fontSize: 14.5, lineHeight: 1.6, color: 'var(--ink-secondary)' }}>
                      {explainStage(stage, selectedPipeline)}
                    </p>
                  </button>
                );
              })}

              <div className="callout callout-cobalt" style={{ marginTop: 18 }}>
                <strong style={{ color: 'var(--ink)' }}>Scale invariance (reference_width: 1024):</strong>{' '}
                Dev cells arrive at 1024×1024 (2,794 cells) or 512×512 (356 cells). Before running,{' '}
                <code className="mono">scale_config</code> scales odd window widths linearly (snapped
                odd ≥ 3), <code className="mono">d0</code>/<code className="mono">sigma</code>{' '}
                linearly, and <code className="mono">min_area</code> quadratically (<code className="mono">f²</code>).
              </div>
            </div>
          </div>
        )}

        {/* Frequency-Domain Busbar Notch Lab */}
        <section className="section-band" style={{ borderTop: '1.5px solid var(--ink)' }}>
          <div className="band-head">
            <div>
              <h2 className="band-title">Frequency-domain busbar notch</h2>
              <p style={{ margin: '8px 0 0', fontSize: 15, color: 'var(--ink-secondary)', maxWidth: '64ch' }}>
                Periodic horizontal busbars collapse into tight off-axis spikes in the 2-D Fourier
                spectrum. Pipeline C rejects symmetric discs around those peaks while preserving
                non-periodic crack energy.
              </p>
            </div>
            <Link to="/demo?pipeline=c" className="btn btn-primary btn-sm">
              Run Pipeline C live
              <ArrowUpRight size={14} aria-hidden="true" />
            </Link>
          </div>

          <FrequencyExplorer />

          <figure className="report-figure-plate">
            <img
              src="/figures/busbar_notch.webp"
              alt="Six-panel busbar notch analysis on dev cell img000006: original, notched, difference, log spectrum with peaks, notched spectrum, transfer function H"
              loading="lazy"
              style={{ width: '100%', height: 'auto', border: '1px solid var(--rule-soft)' }}
            />
            <figcaption style={{ marginTop: 12, fontSize: 13, color: 'var(--ink-muted)' }}>
              Report figure (<code className="mono">experiments/figures/busbar_notch.png</code>,
              Omar Hany Elazab): 4 detected peaks, <code className="mono">d0 = 3</code>,{' '}
              <code className="mono">exclude = 10</code> on dev cell{' '}
              <code className="mono">img000006</code>.
            </figcaption>
          </figure>
        </section>

        {/* Why Classical DIP */}
        <section className="section-band" style={{ borderBottom: 'none' }}>
          <h2 className="band-title" style={{ marginBottom: 20 }}>
            Why classical image processing only
          </h2>
          <div className="cartridge-grid" style={{ marginTop: 0 }}>
            {[
              {
                id: '01',
                title: 'Zero training data',
                body: 'No weights, no training split memorization, and parameters tied directly to physical scales (crack width, busbar period, shading gradient).',
              },
              {
                id: '02',
                title: 'Stage-by-stage auditability',
                body: 'Every intermediate uint8 image and bool mask is inspectable directly, making failure modes on grain boundaries transparent.',
              },
              {
                id: '03',
                title: 'Deterministic CPU runtime',
                body: 'Identical outputs across every run in ~0.1–0.45 s on standard CPU hardware with no GPU infrastructure.',
              },
            ].map((item) => (
              <div key={item.id} className="cartridge">
                <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                  <span className="cartridge-id">{item.id}</span>
                  <strong style={{ fontSize: 17 }}>{item.title}</strong>
                </div>
                <p style={{ margin: 0, fontSize: 14.5, color: 'var(--ink-secondary)', lineHeight: 1.58 }}>
                  {item.body}
                </p>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
