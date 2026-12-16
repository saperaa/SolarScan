import { useCallback, useEffect, useRef, useState } from 'react';
import { SlidersHorizontal, RotateCcw } from 'lucide-react';
import { fetchNotchPreview, type NotchPreviewResponse } from '../lib/api';
import { HERO_CELL, resolveSample } from '../lib/samples';

export function FrequencyExplorer() {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [shouldLoad, setShouldLoad] = useState<boolean>(false);
  const [data, setData] = useState<NotchPreviewResponse | null>(null);
  const [activePeaks, setActivePeaks] = useState<number[]>([0, 1, 2, 3]);
  const [hoveredPeak, setHoveredPeak] = useState<number | null>(null);
  const [splitPct, setSplitPct] = useState<number>(50);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [cachedBlob, setCachedBlob] = useState<{ blob: Blob; filename: string } | null>(null);

  useEffect(() => {
    const el = rootRef.current;
    if (!el) return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          setShouldLoad(true);
          observer.disconnect();
        }
      },
      { rootMargin: '600px 0px' },
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!shouldLoad) return;
    const controller = new AbortController();
    let mounted = true;
    (async () => {
      try {
        const resolved = await resolveSample(HERO_CELL);
        const url = resolved.url || '/samples/img000006.jpg';
        const res = await fetch(url, { signal: controller.signal });
        if (!res.ok) throw new Error('Unable to load dev cell img000006.');
        const blob = await res.blob();
        if (!mounted) return;
        setCachedBlob({ blob, filename: url.split('/').pop() || 'img000006.jpg' });
      } catch (err) {
        if (!mounted || (err instanceof DOMException && err.name === 'AbortError')) return;
        setError(err instanceof Error ? err.message : 'Failed to load cell image.');
        setLoading(false);
      }
    })();
    return () => {
      mounted = false;
      controller.abort();
    };
  }, [shouldLoad]);

  const runPreview = useCallback(
    async (peaks: number[], signal?: AbortSignal) => {
      if (!cachedBlob) return;
      setLoading(true);
      setError(null);
      try {
        const res = await fetchNotchPreview({
          image: cachedBlob.blob,
          filename: cachedBlob.filename,
          nPeaks: 4,
          d0: 3,
          exclude: 10,
          activePeaks: peaks,
          signal,
        });
        setData(res);
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setError(err instanceof Error ? err.message : 'Unable to run frequency notch.');
      } finally {
        setLoading(false);
      }
    },
    [cachedBlob],
  );

  useEffect(() => {
    if (!cachedBlob) return;
    const controller = new AbortController();
    runPreview(activePeaks, controller.signal);
    return () => controller.abort();
  }, [cachedBlob, activePeaks, runPreview]);

  const togglePeak = (idx: number) => {
    setActivePeaks((prev) =>
      prev.includes(idx) ? prev.filter((p) => p !== idx) : [...prev, idx].sort((a, b) => a - b),
    );
  };

  if (error) {
    return (
      <div ref={rootRef} className="callout callout-error" role="alert">
        Interactive frequency notch requires the FastAPI backend ({error}). Omar&apos;s report
        figure is shown below.
      </div>
    );
  }

  const origSrc = data ? `data:image/png;base64,${data.original_png_base64}` : '';
  const notchSrc = data ? `data:image/png;base64,${data.notched_png_base64}` : '';
  const specSrc = data ? `data:image/png;base64,${data.spectrum_before_png_base64}` : '';
  const transferSrc = data ? `data:image/png;base64,${data.transfer_h_png_base64}` : '';

  return (
    <div ref={rootRef} className="freq-lab">
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: 14,
          paddingBottom: 14,
          borderBottom: '1px solid var(--chamber-line)',
        }}
      >
        <div style={{ fontSize: 13.5, color: 'var(--chamber-muted)' }}>
          Toggle any detected peak pair in <code className="mono" style={{ color: '#fff' }}>log(1 + |F|)</code> to
          switch its symmetric notch disc on <code className="mono" style={{ color: '#fff' }}>H(u, v)</code>.
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <button
            type="button"
            className="btn-chamber"
            onClick={() => setActivePeaks([0, 1, 2, 3])}
          >
            <RotateCcw size={12} aria-hidden="true" />
            All 4 peaks
          </button>
          <button
            type="button"
            className="btn-chamber"
            onClick={() => setActivePeaks([])}
          >
            Bypass notch
          </button>
        </div>
      </div>

      <div className="freq-grid">
        <div className="freq-panel">
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5 }}>
            <span style={{ fontWeight: 700, color: '#ffffff' }}>Centred log spectrum</span>
            <span className="mono" style={{ color: 'var(--chamber-muted)' }}>
              {activePeaks.length} / 4 pairs notched
            </span>
          </div>

          <div className="freq-box">
            {specSrc && (
              <img
                src={specSrc}
                alt="Centred 2D Fourier log-magnitude spectrum of dev cell img000006"
              />
            )}
            {data?.peaks.map((peak) => {
              const isHighlighted = hoveredPeak === peak.index;
              const isActive = activePeaks.includes(peak.index);
              return (
                <div key={peak.index} aria-hidden="true">
                  <span
                    className={`peak-ring${isActive ? ' active' : ''}${isHighlighted ? ' hovered' : ''}`}
                    style={{
                      left: `${peak.col_norm * 100}%`,
                      top: `${peak.row_norm * 100}%`,
                    }}
                    onMouseEnter={() => setHoveredPeak(peak.index)}
                    onMouseLeave={() => setHoveredPeak(null)}
                    onClick={() => togglePeak(peak.index)}
                  />
                  <span
                    className={`peak-sym${isActive ? ' active' : ''}${isHighlighted ? ' hovered' : ''}`}
                    style={{
                      left: `${peak.sym_col_norm * 100}%`,
                      top: `${peak.sym_row_norm * 100}%`,
                    }}
                  />
                </div>
              );
            })}
          </div>

          <div className="peak-row">
            {data?.peaks.map((peak) => {
              const isActive = activePeaks.includes(peak.index);
              return (
                <button
                  key={peak.index}
                  type="button"
                  className={`btn-chamber mono${isActive ? ' active' : ''}`}
                  style={{ flexDirection: 'column', gap: 1, minHeight: 46, fontSize: 11.5 }}
                  aria-label={`Toggle spectral peak ${peak.index + 1}, period ${peak.period_px ?? 'unknown'} pixels`}
                  aria-pressed={isActive}
                  onMouseEnter={() => setHoveredPeak(peak.index)}
                  onMouseLeave={() => setHoveredPeak(null)}
                  onFocus={() => setHoveredPeak(peak.index)}
                  onBlur={() => setHoveredPeak(null)}
                  onClick={() => togglePeak(peak.index)}
                >
                  <span>P{peak.index + 1}</span>
                  <span style={{ opacity: 0.78, fontSize: 10 }}>
                    {peak.period_px ? `${peak.period_px} px` : '—'}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="freq-panel">
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5 }}>
            <span style={{ fontWeight: 700, color: '#ffffff' }}>Spatial before / after</span>
            <span className="mono" style={{ color: 'var(--laser-hot)' }}>
              {loading
                ? 'Filtering…'
                : data
                  ? `${data.energy_removed_pct.toFixed(2)}% non-DC energy notched`
                  : ''}
            </span>
          </div>

          <div className="freq-box">
            {origSrc && notchSrc && (
              <>
                <img src={origSrc} alt="Original dev cell img000006" />
                <img
                  src={notchSrc}
                  alt="Dev cell img000006 after busbar notch"
                  style={{
                    position: 'absolute',
                    inset: 0,
                    clipPath: `inset(0 0 0 ${splitPct}%)`,
                  }}
                />
                <div className="split-blade" style={{ left: `${splitPct}%` }} aria-hidden="true" />
                <span className="corner-label left mono">Original</span>
                <span className="corner-label right mono">Notched ({activePeaks.length})</span>
              </>
            )}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
            <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: 6 }}>
              <label
                htmlFor="freq-split-slider"
                className="mono"
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 6,
                  fontSize: 11,
                  color: 'var(--chamber-muted)',
                }}
              >
                <SlidersHorizontal size={12} aria-hidden="true" />
                Compare wipe ({splitPct}%)
              </label>
              <input
                id="freq-split-slider"
                type="range"
                min={0}
                max={100}
                value={splitPct}
                onChange={(e) => setSplitPct(Number(e.target.value))}
                className="optical-range"
              />
            </div>

            {transferSrc && (
              <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 4 }}>
                <img
                  src={transferSrc}
                  alt="Binary notch transfer function H(u, v)"
                  width={52}
                  height={52}
                  style={{ border: '1px solid rgba(238,242,247,0.35)', background: '#fff' }}
                />
                <span className="mono" style={{ fontSize: 10, color: 'var(--chamber-muted)' }}>
                  H(u,v)
                </span>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
