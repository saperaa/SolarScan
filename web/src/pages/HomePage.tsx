import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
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
      {/* Full-viewport darkroom opening */}
      <section className="home-stage">
        <div className="wrap home-stage-grid">
          <div>
            <h1 className="home-title">
              Classical vision for solar silicon.
            </h1>

            <p className="home-deck">
              Training-free defect localization in near-infrared electroluminescence cells. Upload
              one grayscale wafer to inspect every stage from background flattening and Fourier
              busbar notching to final bounding boxes.
            </p>

            <div className="home-actions">
              <Link to="/demo" className="action action-primary">
                Inspect a cell live
              </Link>
              <Link to="/how-it-works" className="action action-outline">
                How it works
              </Link>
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

      {/* Monumental live benchmark ledger — strictly from GET /api/results */}
      <section className="ledger-section">
        <div className="wrap">
          <div className="ledger-head">
            <div>
              <h2 style={{ margin: '0 0 6px', fontSize: 'clamp(1.4rem, 2.2vw, 1.9rem)', letterSpacing: '-0.03em' }}>
                {headline
                  ? `${headline.subject_label} against ${headline.baseline_label}`
                  : 'Measured against Baseline 2'}
              </h2>
              <p style={{ margin: 0, fontSize: 14, color: 'var(--text-muted)' }}>
                Read live from <code className="mono">experiments/experiment_log.csv</code> via{' '}
                <code className="mono">GET /api/results</code>.
              </p>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
              {headline && (
                <span className="tag">
                  PVEL-AD {headline.split} split, {headline.image_count?.toLocaleString()} cells
                </span>
              )}
              <Link to="/results" className="text-link">
                All results
              </Link>
            </div>
          </div>

          {apiError ? (
            <div className="callout callout-error" role="alert">
              Could not load live benchmarks ({apiError}).
            </div>
          ) : (
            <div className="ledger-grid">
              <div className="ledger-cell">
                <span className="ledger-label">F1 at IoU 0.3</span>
                <span className="ledger-number accent mono">
                  <CountUp value={f1?.value} decimals={3} />
                </span>
                <span className="ledger-sub mono">
                  {f1?.baseline_formatted ? (
                    <>
                      <strong>{formatDelta(f1.delta_pct)}</strong> vs {f1.baseline_formatted} baseline
                    </>
                  ) : (
                    'Loading…'
                  )}
                </span>
              </div>

              <div className="ledger-cell">
                <span className="ledger-label">Mean count error</span>
                <span className="ledger-number mono">
                  <CountUp value={countErr?.value} decimals={1} />
                </span>
                <span className="ledger-sub mono">
                  {countErr?.baseline_formatted ? (
                    <>
                      <strong>{formatDelta(countErr.delta_pct)}</strong> vs{' '}
                      {countErr.baseline_formatted} boxes/cell
                    </>
                  ) : (
                    'Loading…'
                  )}
                </span>
              </div>

              <div className="ledger-cell">
                <span className="ledger-label">Box-union IoU (primary)</span>
                <span className="ledger-number mono">
                  <CountUp value={iou?.mean} decimals={3} />
                </span>
                <span className="ledger-sub mono">
                  {iou?.std_formatted
                    ? `± ${iou.std_formatted} (baseline ${iou.baseline_formatted})`
                    : 'Loading…'}
                </span>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Editorial Pipeline Index — Open horizontal hairline rows */}
      <section className="ledger-section" style={{ borderBottom: 'none' }}>
        <div className="wrap">
          <div className="ledger-head">
            <div>
              <h2 style={{ margin: '0 0 6px', fontSize: 'clamp(1.4rem, 2.2vw, 1.9rem)', letterSpacing: '-0.03em' }}>
                Three deterministic pipelines
              </h2>
              <p style={{ margin: 0, fontSize: 14, color: 'var(--text-muted)' }}>
                Loaded directly from YAML configs with automatic width scaling (
                <code className="mono">reference_width: 1024</code>).
              </p>
            </div>
            <Link to="/how-it-works" className="text-link">
              Pipeline walkthrough
            </Link>
          </div>

          <div className="index-list">
            {pipelines.map((pipe) => (
              <div key={pipe.id} className="index-row">
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                  <strong style={{ fontSize: 18, letterSpacing: '-0.02em' }}>{pipe.label}</strong>
                  <span className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                    {pipe.config_path}
                    {pipe.is_tuned ? ' · tuned' : ''}
                  </span>
                </div>

                <div style={{ fontSize: 15, color: 'var(--text-secondary)', lineHeight: 1.55 }}>
                  {pipe.description}
                </div>

                <div className="index-row-actions">
                  <Link to={`/demo?pipeline=${pipe.id}`} className="text-link">
                    Run live
                  </Link>
                  <Link to={`/how-it-works?pipeline=${pipe.id}`} className="text-link">
                    Stages
                  </Link>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>
    </>
  );
}
