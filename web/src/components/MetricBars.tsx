import { useRef } from 'react';
import { motion, useInView, useReducedMotion } from 'framer-motion';

export interface MetricBarItem {
  id: string;
  label: string;
  value: number;
  displayValue: string;
  highlight?: boolean;
  danger?: boolean;
  note?: string;
}

interface MetricBarsProps {
  items: MetricBarItem[];
  unit?: string;
  ariaLabel: string;
}

export function MetricBars({ items, unit, ariaLabel }: MetricBarsProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const inView = useInView(containerRef, { once: true, amount: 'some' });
  const prefersReduced = useReducedMotion();
  const maxVal = Math.max(...items.map((item) => item.value), 0.0001);

  return (
    <div ref={containerRef} className="metric-bars" role="img" aria-label={ariaLabel}>
      {items.map((item, idx) => {
        const ratio = Math.max(0.018, Math.min(1, item.value / maxVal));
        const fill = item.highlight
          ? 'linear-gradient(90deg, #38BDF8 0%, #818CF8 100%)'
          : item.danger
            ? 'var(--danger)'
            : 'rgba(148, 163, 184, 0.42)';
        return (
          <div key={item.id} className="metric-bar-row">
            <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
              <span
                style={{
                  fontSize: 13.5,
                  fontWeight: item.highlight ? 600 : 400,
                  color: item.highlight ? 'var(--ink)' : 'var(--ink-soft)',
                }}
              >
                {item.label}
              </span>
              {item.note && (
                <span className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
                  {item.note}
                </span>
              )}
            </div>

            <div className="metric-bar-track">
              <motion.div
                className="metric-bar-fill"
                initial={prefersReduced ? { scaleX: ratio } : { scaleX: 0 }}
                animate={{ scaleX: inView ? ratio : 0 }}
                transition={{
                  duration: 0.62,
                  delay: Math.min(idx * 0.04, 0.24),
                  ease: [0.16, 1, 0.3, 1],
                }}
                style={{ width: '100%', background: fill }}
              />
            </div>

            <span
              className="mono"
              style={{
                textAlign: 'right',
                fontSize: 13.5,
                fontWeight: item.highlight ? 600 : 400,
                color: item.highlight
                  ? 'var(--cyan)'
                  : item.danger
                    ? 'var(--danger)'
                    : 'var(--ink)',
                whiteSpace: 'nowrap',
              }}
            >
              {item.displayValue}
              {unit ? ` ${unit}` : ''}
            </span>
          </div>
        );
      })}
    </div>
  );
}
