import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowUpRight } from 'lucide-react';
import { HeroScan } from '../components/HeroScan';
import { CountUp } from '../components/CountUp';
import {
  fetchPipelines,
  fetchResults,
  type PipelineInfo,
  type PipelineKey,
  type ResultsResponse,
} from '../lib/api';

function formatDelta(delta: number | null | undefined): string {
  if (delta == null) return '';
  if (Math.abs(delta) < 0.05) return 'no change';
  return `${delta > 0 ? '+' : ''}${delta.toFixed(0)}%`;
}

export function HomePage() {
  const [results, setResults] = useState<ResultsResponse | null>(null);
  const [pipelines, setPipelines] = useState<PipelineInfo[]>([]);
  const [apiError, setApiError] = useState<string | null>(null);
  const [heroPipeline, setHeroPipeline] = useState<PipelineKey>('a');
  const [userOverrode, setUserOverrode] = useState<boolean>(false);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([fetchResults(controller.signal), fetchPipelines(controller.signal)])
      .then(([resData, pipeData]) => {
        setResults(resData);
        setPipelines(pipeData);
        const key = resData.headline?.subject_key;
        if (
          !userOverrode &&
          (key === 'pipeline_a' || key === 'pipeline_b' || key === 'pipeline_c')
        ) {
          setHeroPipeline(key.replace('pipeline_', '') as PipelineKey);
        }
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setApiError(err instanceof Error ? err.message : 'Unable to reach /api/results.');
      });
    return () => controller.abort();
  }, [userOverrode]);

  const headline = results?.headline;
  const f1 = headline?.metrics['f1_iou0.3'];
  const countErr = headline?.metrics.count_error_mean;
  const iou = headline?.metrics.box_union_iou;

  return (
    <>
      {/* Full-Width Architectural Poster + Recessed Optical Bench */}
      <section className="home-poster">
        <div className="wrap">
          <div className="home-poster-top">
            <h1 className="poster-title">
              Classical vision for solar silicon.
            </h1>

            <div className="poster-spec">
              <p className="poster-deck">
                Training-free defect localization in near-infrared electroluminescence cells.
                Inspect real pixel waveforms, Fourier busbar notching, and deterministic bounding
                boxes directly from Python.
              </p>
              <div className="poster-actions">
                <Link to="/demo" className="btn btn-primary">
                  Open live workbench
                  <ArrowUpRight size={16} aria-hidden="true" />
                </Link>
                <Link to="/how-it-works" className="btn btn-plate">
                  Signal atlas
                </Link>
              </div>
            </div>
          </div>

          <HeroScan
            preferredPipeline={heroPipeline}
            onPipelineChange={(key) => {
              setUserOverrode(true);
              setHeroPipeline(key);
            }}
          />
        </div>
      </section>

      {/* Asymmetric Precision Benchmark Bento — 100% live from GET /api/results */}
      <section className="bento-section">
        <div className="wrap">
          <div className="section-bar">
            <div>
              <h2 className="section-heading">
                {headline
                  ? `${headline.subject_label} vs ${headline.baseline_label}`
                  : 'Measured benchmark'}
              </h2>
              <p style={{ margin: '6px 0 0', fontSize: 14, color: 'var(--ink-muted)' }}>
                Parsed live from <code className="mono">experiments/experiment_log.csv</code> via{' '}
                <code className="mono">GET /api/results</code>.
              </p>
            </div>
            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10 }}>
              {headline && (
                <span className="stamp">
                  PVEL-AD {headline.split} split, n={headline.image_count?.toLocaleString()}
                </span>
              )}
              <Link to="/results" className="btn btn-plate btn-sm">
                Full lab results
                <ArrowUpRight size={14} aria-hidden="true" />
              </Link>
            </div>
          </div>

          {apiError ? (
            <div className="callout callout-error" role="alert">
              Could not load live benchmarks from <code className="mono">GET /api/results</code> ({apiError}).
            </div>
          ) : (
            <div className="bento-metrics">
              {/* Dominant Cobalt Hero Metric Plate */}
              <div className="metric-hero-plate">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
                  <span style={{ fontSize: 15, fontWeight: 700 }}>F1 at IoU 0.3</span>
                  <span
                    className="mono"
                    style={{
                      fontSize: 11.5,
                      padding: '3px 8px',
                      background: 'rgba(255,255,255,0.16)',
                      borderRadius: 3,
                    }}
                  >
                    greedy 1-to-1
                  </span>
                </div>

                <div className="metric-giant tabular">
                  <CountUp value={f1?.value} decimals={3} />
                </div>

                <div className="mono" style={{ fontSize: 13, opacity: 0.94 }}>
                  {f1?.baseline_formatted
                    ? `${formatDelta(f1.delta_pct)} vs ${f1.baseline_formatted} Baseline 2`
                    : 'Reading experiment log…'}
                </div>
              </div>

              {/* Right Precision Specification Plates */}
              <div className="bento-right-stack">
                <div className="metric-sub-plate">
                  <span style={{ fontSize: 13.5, fontWeight: 700, color: 'var(--ink-muted)' }}>
                    Mean count error
                  </span>
                  <div className="metric-med tabular">
                    <CountUp value={countErr?.value} decimals={1} />
                  </div>
                  <div className="mono" style={{ fontSize: 12, color: 'var(--ink-secondary)' }}>
                    {countErr?.baseline_formatted ? (
                      <>
                        <strong style={{ color: 'var(--cobalt)' }}>
                          {formatDelta(countErr.delta_pct)}
                        </strong>{' '}
                        vs {countErr.baseline_formatted} boxes/cell
                      </>
                    ) : (
                      'Loading…'
                    )}
                  </div>
                </div>

                <div className="metric-sub-plate">
                  <span style={{ fontSize: 13.5, fontWeight: 700, color: 'var(--ink-muted)' }}>
                    Box-union IoU (primary)
                  </span>
                  <div className="metric-med tabular">
                    <CountUp value={iou?.mean} decimals={3} />
                  </div>
                  <div className="mono" style={{ fontSize: 12, color: 'var(--ink-secondary)' }}>
                    {iou?.std_formatted
                      ? `± ${iou.std_formatted} (baseline ${iou.baseline_formatted})`
                      : 'Loading…'}
                  </div>
                </div>

                <div className="metric-full-note">
                  <span style={{ fontSize: 13.5, color: 'var(--ink-secondary)', maxWidth: '58ch' }}>
                    <strong style={{ color: 'var(--ink)' }}>Zero hard-coded results:</strong> as
                    tuned <code className="mono">configs/tuned/</code> runs and held-out test rows
                    land in <code className="mono">experiment_log.csv</code>, every headline and
                    table updates automatically.
                  </span>
                  <Link to="/results" className="btn btn-primary btn-sm">
                    Inspect studies
                  </Link>
                </div>
              </div>
            </div>
          )}

          {/* Three Hardware Pipeline Cartridges */}
          <div className="section-bar" style={{ marginTop: 48 }}>
            <div>
              <h2 className="section-heading">Three deterministic pipelines</h2>
              <p style={{ margin: '6px 0 0', fontSize: 14, color: 'var(--ink-muted)' }}>
                YAML-configured classical vision chains with automatic width scaling (
                <code className="mono">reference_width: 1024</code>).
              </p>
            </div>
            <Link to="/how-it-works" className="btn btn-plate btn-sm">
              Walk stage by stage
              <ArrowUpRight size={14} aria-hidden="true" />
            </Link>
          </div>

          <div className="cartridge-grid">
            {pipelines.map((pipe) => {
              const isC = pipe.id === 'c';
              const ops = pipe.stages.filter((s) => s.id !== 'input' && s.id !== 'decision');
              return (
                <article
                  key={pipe.id}
                  className={`cartridge${isC ? ' cartridge-featured' : ''}`}
                >
                  <div className="cartridge-head">
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                      <span className="cartridge-id">{pipe.id.toUpperCase()}</span>
                      <h3 style={{ margin: 0, fontSize: 19, fontWeight: 800, letterSpacing: '-0.025em' }}>
                        {pipe.label}
                      </h3>
                    </div>
                    {pipe.has_frequency_notch && (
                      <span className="stamp stamp-cobalt">FFT Notch</span>
                    )}
                  </div>

                  <p style={{ margin: 0, fontSize: 14, lineHeight: 1.52, color: 'var(--ink-secondary)' }}>
                    {pipe.description}
                  </p>

                  <div className="stage-chips" aria-label={`${pipe.label} stages`}>
                    {ops.map((st) => (
                      <span key={st.id} className="stage-chip">
                        {st.title}
                      </span>
                    ))}
                  </div>

                  <div
                    style={{
                      marginTop: 'auto',
                      paddingTop: 12,
                      borderTop: '1px solid var(--rule-soft)',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      gap: 10,
                    }}
                  >
                    <span className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
                      {pipe.config_path}
                    </span>
                    <div style={{ display: 'flex', gap: 8 }}>
                      <Link to={`/demo?pipeline=${pipe.id}`} className="btn btn-primary btn-sm">
                        Run live
                      </Link>
                      <Link to={`/how-it-works?pipeline=${pipe.id}`} className="btn btn-plate btn-sm">
                        Stages
                      </Link>
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        </div>
      </section>
    </>
  );
}
