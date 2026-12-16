import { useEffect, useMemo, useState } from 'react';
import { fetchResults, type LoggedRun, type ResultsResponse } from '../lib/api';
import { MetricBars } from '../components/MetricBars';

type ComparisonMetric = 'f1_iou0.3' | 'count_error_mean' | 'box_union_iou_mean';

const METRIC_META: Record<
  ComparisonMetric,
  { label: string; unit: string; note: string }
> = {
  'f1_iou0.3': {
    label: 'F1 at IoU 0.3',
    unit: '',
    note: 'Greedy 1-to-1 box matching (micro average across evaluated images; higher is better).',
  },
  count_error_mean: {
    label: 'Mean count error',
    unit: 'boxes',
    note: 'Mean |n_pred − n_gt| per image (lower is better).',
  },
  box_union_iou_mean: {
    label: 'Box-union IoU',
    unit: '',
    note: 'Primary metric: IoU of rasterized predicted box union vs ground-truth box union.',
  },
};

function formatRunLabel(run: LoggedRun): string {
  const p = run.pipeline;
  if (p.includes('threshold-global')) return 'Global, T = 127';
  if (p.includes('threshold-otsu_no_busbars')) return 'Otsu, busbars removed (Hough)';
  if (p.includes('threshold-otsu')) return 'Otsu';
  if (p.includes('threshold-adaptive')) return 'Adaptive mean (51, C = 5)';
  if (p.includes('detector-sobel')) return 'Sobel';
  if (p.includes('detector-prewitt')) return 'Prewitt';
  if (p.includes('detector-roberts')) return 'Roberts';
  if (p.includes('detector-lines')) return 'Line detector (4 directions)';
  if (p.includes('detector-log')) return 'LoG, σ = 2';
  return p;
}

function formatNoiseLabel(noise: string, level: number): string {
  if (noise === 'gaussian') return `Gaussian σ=${level}`;
  if (noise === 'salt_pepper') return `Salt & pepper ${Math.round(level * 100)}%`;
  if (noise === 'speckle') return `Speckle ${level}`;
  if (noise === 'poisson') return `Poisson λ=${level}`;
  return `${noise} (${level})`;
}

export function ResultsPage() {
  const [data, setData] = useState<ResultsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [chartMetric, setChartMetric] = useState<ComparisonMetric>('f1_iou0.3');
  const [selectedNoiseIdx, setSelectedNoiseIdx] = useState<number>(0);

  useEffect(() => {
    const controller = new AbortController();
    fetchResults(controller.signal)
      .then((res) => {
        setData(res);
        const spIdx = res.psnr_study.conditions.findIndex(
          (c) => c.noise === 'salt_pepper' && c.level === 0.05,
        );
        if (spIdx >= 0) setSelectedNoiseIdx(spIdx);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setError(err instanceof Error ? err.message : 'Unable to reach /api/results.');
      })
      .finally(() => setLoading(false));
    return () => controller.abort();
  }, []);

  const comparisonItems = useMemo(() => {
    if (!data) return [];
    return data.comparisons.map((row) => ({
      id: row.run_id,
      label: row.label,
      value: row.metrics[chartMetric] ?? 0,
      displayValue:
        (chartMetric === 'box_union_iou_mean'
          ? row.formatted.box_union_iou_mean
          : row.formatted[chartMetric]) || '—',
      highlight: row.key.startsWith('pipeline_'),
      note: `${row.split} split, n=${row.image_count?.toLocaleString() ?? '?'}`,
    }));
  }, [data, chartMetric]);

  const activePsnrCondition = data?.psnr_study.conditions[selectedNoiseIdx] || null;
  const psnrItems = useMemo(() => {
    if (!activePsnrCondition) return [];
    return [...activePsnrCondition.filters]
      .sort((a, b) => b.psnr_mean - a.psnr_mean)
      .map((f) => ({
        id: f.method,
        label: f.method,
        value: f.psnr_mean,
        displayValue: f.formatted || f.psnr_mean.toFixed(2),
        highlight: f.method === activePsnrCondition.best_method,
        danger: f.method === 'none',
      }));
  }, [activePsnrCondition]);

  if (loading) {
    return (
      <div className="wrap" style={{ minHeight: '92vh', paddingTop: 'calc(var(--nav-h) + 64px)' }}>
        <span className="mono" style={{ color: 'var(--ink-muted)' }}>
          Reading experiments/experiment_log.csv…
        </span>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="wrap" style={{ paddingTop: 'calc(var(--nav-h) + 64px)' }}>
        <div className="callout callout-error" role="alert">
          Unable to load live results from <code className="mono">GET /api/results</code> ({error}).
        </div>
      </div>
    );
  }

  const metricInfo = METRIC_META[chartMetric];
  const baseline2 = data.comparisons.find((c) => c.key === 'baseline_simple');
  const headlineSubject = data.comparisons.find((c) => c.key === data.headline?.subject_key);

  return (
    <div>
      <header className="page-header">
        <div className="wrap">
          <h1 className="page-title">Measured results &amp; honest limits.</h1>
          <p className="page-lead">
            Every figure below is parsed live from <code className="mono">{data.source}</code> (
            {data.total_runs} logged runs) with the exact rounding of{' '}
            <code className="mono">src/results_table.py</code>. All tuning runs use{' '}
            <code className="mono">dev.txt</code> only until the single final test evaluation.
          </p>
        </div>
      </header>

      <div className="wrap">
        {/* 1. Baselines vs Pipelines A / B / C */}
        <section className="section-band">
          <div className="band-head">
            <div>
              <h2 className="band-title">Baselines vs Pipelines A / B / C</h2>
              <p style={{ margin: '6px 0 0', fontSize: 14, color: 'var(--ink-muted)' }}>
                {metricInfo.note}
              </p>
            </div>
            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10 }}>
              <span className="meta-chip meta-chip-cyan">
                dev split, n = {data.comparisons[0]?.image_count?.toLocaleString() ?? '3,150'}
              </span>
              <div className="seg-group" role="group" aria-label="Chart metric">
                {(Object.keys(METRIC_META) as ComparisonMetric[]).map((m) => (
                  <button
                    key={m}
                    type="button"
                    className={`seg-item${chartMetric === m ? ' active' : ''}`}
                    aria-pressed={chartMetric === m}
                    onClick={() => setChartMetric(m)}
                  >
                    {METRIC_META[m].label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <MetricBars
            items={comparisonItems}
            unit={metricInfo.unit}
            ariaLabel={`Comparison of ${metricInfo.label} across baselines and pipelines on dev split`}
          />

          <div className="booktabs-wrap" style={{ marginTop: 26 }}>
            <table className="booktabs">
              <thead>
                <tr>
                  <th>Pipeline</th>
                  <th>Split</th>
                  <th className="num">Box-union IoU (mean ± std)</th>
                  <th className="num">F1 @ 0.3</th>
                  <th className="num">Precision @ 0.3</th>
                  <th className="num">Recall @ 0.3</th>
                  <th className="num">F1 @ 0.5</th>
                  <th className="num">Count error</th>
                  <th className="num">Time / img (s)</th>
                  <th className="num">Images</th>
                </tr>
              </thead>
              <tbody>
                {data.comparisons.map((row) => {
                  const isBest = row.key === data.headline?.subject_key;
                  return (
                    <tr key={row.run_id} className={isBest ? 'row-best' : undefined}>
                      <td style={{ fontWeight: isBest ? 700 : 500 }}>{row.label}</td>
                      <td>
                        <span className="meta-chip">{row.split}</span>
                      </td>
                      <td className="num">{row.formatted.box_union_iou ?? '—'}</td>
                      <td
                        className="num"
                        style={isBest ? { color: 'var(--cyan)', fontWeight: 600 } : undefined}
                      >
                        {row.formatted['f1_iou0.3'] ?? '—'}
                      </td>
                      <td className="num">{row.formatted['precision_iou0.3'] ?? '—'}</td>
                      <td className="num">{row.formatted['recall_iou0.3'] ?? '—'}</td>
                      <td className="num">{row.formatted['f1_iou0.5'] ?? '—'}</td>
                      <td className="num">{row.formatted.count_error_mean ?? '—'}</td>
                      <td className="num">{row.formatted.time_per_image_s ?? '—'}</td>
                      <td className="num">{row.image_count?.toLocaleString() ?? '?'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {!data.comparisons.some((c) => c.key === 'pipeline_b' || c.key === 'pipeline_c') && (
            <p style={{ margin: '14px 0 0', fontSize: 13.5, color: 'var(--ink-muted)' }}>
              Tuned full-dev rows for Pipelines B and C populate here automatically as soon as they
              are logged to <code className="mono">experiments/experiment_log.csv</code>.
            </p>
          )}
        </section>

        {/* 2. Segmentation Threshold & Detector Studies */}
        <section className="section-band">
          <div className="band-head">
            <div>
              <h2 className="band-title">Segmentation threshold &amp; detector studies</h2>
              <p style={{ margin: '6px 0 0', fontSize: 14, color: 'var(--ink-muted)' }}>
                Reference: Pipeline A preprocessing and morphology; only segmentation varies.
              </p>
            </div>
            <span className="meta-chip">dev split, n = 3,150</span>
          </div>

          <div className="booktabs-wrap">
            <table className="booktabs">
              <thead>
                <tr>
                  <th>Study</th>
                  <th>Method</th>
                  <th className="num">Box-union IoU (mean ± std)</th>
                  <th className="num">F1 @ 0.3</th>
                  <th className="num">Precision</th>
                  <th className="num">Recall</th>
                  <th className="num">Count error</th>
                  <th className="num">Time / img (s)</th>
                </tr>
              </thead>
              <tbody>
                {[
                  ...data.segmentation_study.threshold.map((r) => ({ group: 'Threshold', run: r })),
                  ...data.segmentation_study.detector.map((r) => ({ group: 'Detector', run: r })),
                ].map(({ group, run }) => {
                  const isOtsu = run.pipeline.endsWith('threshold-otsu');
                  return (
                    <tr key={run.run_id} className={isOtsu ? 'row-best' : undefined}>
                      <td className="mono" style={{ fontSize: 11.5, color: 'var(--ink-muted)' }}>
                        {group}
                      </td>
                      <td style={{ fontWeight: isOtsu ? 700 : 400 }}>{formatRunLabel(run)}</td>
                      <td className="num">{run.formatted.box_union_iou ?? '—'}</td>
                      <td className="num">{run.formatted['f1_iou0.3'] ?? '—'}</td>
                      <td className="num">{run.formatted['precision_iou0.3'] ?? '—'}</td>
                      <td className="num">{run.formatted['recall_iou0.3'] ?? '—'}</td>
                      <td className="num">{run.formatted.count_error_mean ?? '—'}</td>
                      <td className="num">{run.formatted.time_per_image_s ?? '—'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        {/* 3. Restoration PSNR Study */}
        {data.psnr_study.conditions.length > 0 && (
          <section className="section-band">
            <div className="band-head">
              <div>
                <h2 className="band-title">Restoration PSNR study (11 filters × 4 noise models)</h2>
                <p style={{ margin: '6px 0 0', fontSize: 14, color: 'var(--ink-muted)' }}>
                  Controlled degradation on real dev images (mean PSNR in dB, capped at 100 dB per
                  image, seed 0). Cyan marks the best filter; red marks the unfiltered noisy input.
                </p>
              </div>
              <span className="meta-chip">
                {data.psnr_study.split} sample, n = {data.psnr_study.image_count ?? 100}
              </span>
            </div>

            <div
              style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 18 }}
              role="group"
              aria-label="Noise condition"
            >
              {data.psnr_study.conditions.map((cond, idx) => (
                <button
                  key={`${cond.noise}-${cond.level}`}
                  type="button"
                  aria-pressed={selectedNoiseIdx === idx}
                  className={`pill-btn pill-glass pill-sm mono${selectedNoiseIdx === idx ? ' active' : ''}`}
                  onClick={() => setSelectedNoiseIdx(idx)}
                >
                  {formatNoiseLabel(cond.noise, cond.level)}
                </button>
              ))}
            </div>

            {activePsnrCondition && (
              <MetricBars
                items={psnrItems}
                unit="dB"
                ariaLabel={`Mean PSNR across 11 filters for ${formatNoiseLabel(activePsnrCondition.noise, activePsnrCondition.level)}`}
              />
            )}
          </section>
        )}

        {/* 4. Morphology Study & 4 Ablations */}
        <section className="section-band">
          <div className="band-head">
            <div>
              <h2 className="band-title">Morphology study &amp; four ablations</h2>
              <p style={{ margin: '6px 0 0', fontSize: 14, color: 'var(--ink-muted)' }}>
                Structuring-element shape × size and planned one-factor ablations. Small-sample
                smoke tests are explicitly marked separately from full-dev runs.
              </p>
            </div>
            <span className={`meta-chip${data.morphology_study.element_is_smoke_test ? ' meta-chip-amber' : ''}`}>
              {data.morphology_study.element_is_smoke_test
                ? `smoke test, dev sample n = ${data.morphology_study.element[0]?.image_count ?? 20}`
                : 'dev split, full'}
            </span>
          </div>

          {data.morphology_study.element.length > 0 && (
            <div className="booktabs-wrap" style={{ marginBottom: 28 }}>
              <table className="booktabs">
                <thead>
                  <tr>
                    <th>Morphology run</th>
                    <th>Split &amp; n</th>
                    <th className="num">Box-union IoU</th>
                    <th className="num">F1 @ 0.3</th>
                    <th className="num">Precision</th>
                    <th className="num">Recall</th>
                    <th className="num">Count error</th>
                  </tr>
                </thead>
                <tbody>
                  {data.morphology_study.element.map((run) => (
                    <tr key={run.run_id}>
                      <td className="mono" style={{ fontSize: 11.5 }}>{run.run_id}</td>
                      <td>
                        <span className={`meta-chip${run.is_smoke_test ? ' meta-chip-amber' : ''}`}>
                          {run.is_smoke_test
                            ? `smoke, n=${run.image_count}`
                            : `${run.split}, n=${run.image_count}`}
                        </span>
                      </td>
                      <td className="num">{run.formatted.box_union_iou ?? '—'}</td>
                      <td className="num">{run.formatted['f1_iou0.3'] ?? '—'}</td>
                      <td className="num">{run.formatted['precision_iou0.3'] ?? '—'}</td>
                      <td className="num">{run.formatted['recall_iou0.3'] ?? '—'}</td>
                      <td className="num">{run.formatted.count_error_mean ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <div className="ablation-list">
            {[
              {
                num: 'Ablation 01',
                title: 'With vs without contrast enhancement / background flattening',
                match: (r: LoggedRun) =>
                  r.run_id.toLowerCase().includes('flatten') ||
                  r.run_id.toLowerCase().includes('ablation1'),
              },
              {
                num: 'Ablation 02',
                title: 'Spatial vs frequency smoothing & busbar removal (Hough vs FFT notch)',
                match: (r: LoggedRun) =>
                  r.run_id.toLowerCase().includes('no_busbars') ||
                  r.run_id.toLowerCase().includes('notch'),
              },
              {
                num: 'Ablation 03',
                title: 'Mean vs median restoration under salt-and-pepper noise',
                match: () => false,
                psnrNote: true,
              },
              {
                num: 'Ablation 04',
                title: 'Opening-then-closing vs closing-then-opening',
                match: (r: LoggedRun) =>
                  r.run_id.toLowerCase().includes('order-open_close') ||
                  r.run_id.toLowerCase().includes('order-close_open'),
              },
            ].map((ab) => {
              const matched = data.runs.filter(ab.match);
              const sp5 = data.psnr_study.conditions.find(
                (c) => c.noise === 'salt_pepper' && c.level === 0.05,
              );
              const spMean = sp5?.filters.find((f) => f.method === 'arithmetic_mean');
              const spMed = sp5?.filters.find((f) => f.method === 'median');
              const hasLog = matched.length > 0 || Boolean(ab.psnrNote && spMean && spMed);
              return (
                <div key={ab.num} className="ablation-row">
                  <span className="mono" style={{ fontSize: 12, color: 'var(--cyan)' }}>
                    {ab.num}
                  </span>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
                    <strong style={{ fontSize: 15.5 }}>{ab.title}</strong>
                    {ab.psnrNote && spMean && spMed ? (
                      <span className="mono" style={{ fontSize: 12, color: 'var(--ink-muted)' }}>
                        5% salt &amp; pepper (dev sample, n={sp5?.image_count}): median{' '}
                        <strong style={{ color: 'var(--cyan)' }}>{spMed.formatted} dB</strong> vs
                        arithmetic mean <strong style={{ color: 'var(--ink)' }}>{spMean.formatted} dB</strong>
                      </span>
                    ) : matched.length > 0 ? (
                      matched.map((r) => (
                        <span key={r.run_id} className="mono" style={{ fontSize: 12, color: 'var(--ink-muted)' }}>
                          {formatRunLabel(r)}: IoU {r.formatted.box_union_iou}, F1@0.3{' '}
                          {r.formatted['f1_iou0.3']}, count err {r.formatted.count_error_mean} (
                          {r.split}, n={r.image_count})
                        </span>
                      ))
                    ) : (
                      <span style={{ fontSize: 13.5, color: 'var(--ink-muted)' }}>
                        Pending full-dev log entry in <code className="mono">experiment_log.csv</code>.
                      </span>
                    )}
                  </div>
                  <span className={`meta-chip${hasLog ? ' meta-chip-ok' : ''}`}>
                    {hasLog ? 'logged' : 'pending'}
                  </span>
                </div>
              );
            })}
          </div>
        </section>

        {/* 5. Honest Limitations + 6. Held-out Test Split */}
        <section className="section-band" style={{ borderBottom: 'none' }}>
          <h2 className="band-title" style={{ marginBottom: 18 }}>
            Honest limits &amp; held-out test discipline
          </h2>

          <div className="callout callout-amber" style={{ display: 'flex', flexDirection: 'column', gap: 10, marginBottom: 32 }}>
            <p style={{ margin: 0 }}>
              <strong style={{ color: 'var(--ink)' }}>Precision is the main classical bottleneck.</strong>{' '}
              {headlineSubject && baseline2
                ? `${headlineSubject.label} raises F1 @ 0.3 from ${baseline2.formatted['f1_iou0.3']} to ${headlineSubject.formatted['f1_iou0.3']} and cuts mean count error from ${baseline2.formatted.count_error_mean} to ${headlineSubject.formatted.count_error_mean} on the full dev split (n = ${headlineSubject.image_count?.toLocaleString()}), yet precision stays at ${headlineSubject.formatted['precision_iou0.3']} because polycrystalline grain boundaries mimic dark cracks.`
                : 'Polycrystalline grain boundaries mimic dark cracks, capping box-level precision.'}
            </p>
            <p style={{ margin: 0 }}>
              <strong style={{ color: 'var(--ink)' }}>Box-union IoU barely moves under global thresholding</strong>{' '}
              (staying near <code className="mono">{baseline2?.formatted.box_union_iou_mean ?? '—'}</code>)
              because large dark border/busbar regions dominate the predicted union mask until
              busbar suppression or tuned local thresholds isolate true defects.
            </p>
          </div>

          <div className="band-head" style={{ marginBottom: 14 }}>
            <h3 style={{ margin: 0, fontSize: 18 }}>Held-out test split (data/splits/test.txt)</h3>
            <span className={`meta-chip${data.has_test_results ? ' meta-chip-ok' : ''}`}>
              {data.has_test_results ? 'test split, n = 1,000' : 'locked — pending final run'}
            </span>
          </div>

          {data.has_test_results ? (
            <div className="booktabs-wrap">
              <table className="booktabs">
                <thead>
                  <tr>
                    <th>Run</th>
                    <th>Split</th>
                    <th className="num">Box-union IoU</th>
                    <th className="num">F1 @ 0.3</th>
                    <th className="num">Precision</th>
                    <th className="num">Recall</th>
                    <th className="num">Count error</th>
                    <th className="num">Images</th>
                  </tr>
                </thead>
                <tbody>
                  {data.test_results.map((run) => (
                    <tr key={run.run_id} className="row-best">
                      <td className="mono">{run.run_id}</td>
                      <td>
                        <span className="meta-chip meta-chip-ok">test</span>
                      </td>
                      <td className="num">{run.formatted.box_union_iou ?? '—'}</td>
                      <td className="num">{run.formatted['f1_iou0.3'] ?? '—'}</td>
                      <td className="num">{run.formatted['precision_iou0.3'] ?? '—'}</td>
                      <td className="num">{run.formatted['recall_iou0.3'] ?? '—'}</td>
                      <td className="num">{run.formatted.count_error_mean ?? '—'}</td>
                      <td className="num">{run.image_count?.toLocaleString() ?? '1,000'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="callout callout-cyan">
              The 1,000 held-out external test images in <code className="mono">data/splits/test.txt</code>{' '}
              remain locked for the single final Phase 5 evaluation. Once logged in{' '}
              <code className="mono">experiments/experiment_log.csv</code>, the test-set row renders
              here automatically.
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
