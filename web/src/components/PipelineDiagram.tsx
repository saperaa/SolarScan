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
    <div className="flow-list" role="region" aria-label={`${pipeline.label} typed signal flow`}>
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
            <span className="mono" style={{ fontSize: 11, color: isActive ? 'var(--cyan)' : 'var(--ink-muted)' }}>
              {String(idx + 1).padStart(2, '0')}
            </span>
            <span style={{ fontWeight: 600 }}>{stage.title}</span>
            <span
              className="mono"
              style={{
                fontSize: 11,
                color: 'var(--ink-muted)',
                overflow: 'hidden',
                textOverflow: 'ellipsis',
                whiteSpace: 'nowrap',
              }}
            >
              {stage.operations.join(' + ')}
            </span>
            <span className="mono" style={{ fontSize: 10.5, color: 'var(--ink-soft)', whiteSpace: 'nowrap' }}>
              {stage.output_type}
            </span>
          </button>
        );
      })}
    </div>
  );
}
