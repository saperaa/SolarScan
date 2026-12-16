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
    <div className="flow-plate" role="region" aria-label={`${pipeline.label} typed signal flow`}>
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          padding: '10px 14px',
          background: 'var(--chassis)',
          borderBottom: '1.5px solid var(--ink)',
          fontSize: 12,
          fontWeight: 700,
        }}
      >
        <span>Typed stage pipeline</span>
        <span className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
          {pipeline.config_path}
        </span>
      </div>

      {pipeline.stages.map((stage, idx) => {
        const isActive = activeStageId === stage.id;
        return (
          <button
            key={stage.id}
            type="button"
            className={`flow-step${isActive ? ' active' : ''}`}
            aria-current={isActive ? 'step' : undefined}
            onClick={() => onSelectStage(stage.id)}
          >
            <span
              className="mono"
              style={{
                fontSize: 11,
                fontWeight: 700,
                color: isActive ? '#ffffff' : 'var(--cobalt)',
              }}
            >
              {String(idx + 1).padStart(2, '0')}
            </span>
            <span style={{ fontWeight: 700 }}>{stage.title}</span>
            <span
              className="mono"
              style={{
                fontSize: 11,
                color: isActive ? 'rgba(255,255,255,0.88)' : 'var(--ink-muted)',
                overflow: 'hidden',
                textOverflow: 'ellipsis',
                whiteSpace: 'nowrap',
              }}
            >
              {stage.operations.join(' + ')}
            </span>
            <span
              className="mono"
              style={{
                fontSize: 10.5,
                color: isActive ? '#ffffff' : 'var(--ink-secondary)',
                whiteSpace: 'nowrap',
              }}
            >
              {stage.output_type}
            </span>
          </button>
        );
      })}
    </div>
  );
}
