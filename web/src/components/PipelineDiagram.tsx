import type { PipelineInfo } from '../lib/api';

interface PipelineDiagramProps {
  pipeline: PipelineInfo;
  activeStageId: string;
  onSelectStage: (stageId: string) => void;
}

export function PipelineDiagram({
  pipeline,
  activeStageId,
  onSelectStage,
}: PipelineDiagramProps) {
  return (
    <div role="list" aria-label={`${pipeline.label} typed stage flow`}>
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'baseline',
          paddingBottom: 10,
          fontSize: 12.5,
          color: 'var(--text-muted)',
        }}
      >
        <strong style={{ color: 'var(--text-primary)' }}>{pipeline.label} flow</strong>
        <span className="mono">
          {pipeline.reference_width ? `ref ${pipeline.reference_width} px` : 'unscaled'} · float64
          internal
        </span>
      </div>

      <div className="flow-list">
        {pipeline.stages.map((stage, idx) => {
          const isActive = activeStageId === stage.id;
          return (
            <button
              key={stage.id}
              type="button"
              role="listitem"
              aria-current={isActive ? 'step' : undefined}
              className={`flow-step${isActive ? ' active' : ''}`}
              onClick={() => onSelectStage(stage.id)}
            >
              <span className="mono" style={{ color: isActive ? 'var(--accent)' : 'var(--text-muted)' }}>
                {String(idx + 1).padStart(2, '0')}
              </span>
              <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>{stage.title}</span>
              <span className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                {stage.operations.join(' · ')}
              </span>
              <span
                className="mono"
                style={{
                  fontSize: 11,
                  color: isActive ? 'var(--accent)' : 'var(--text-secondary)',
                  whiteSpace: 'nowrap',
                }}
              >
                → {stage.output_type}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
