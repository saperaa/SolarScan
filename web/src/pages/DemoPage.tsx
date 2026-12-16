import { useCallback, useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { motion } from 'framer-motion';
import { Upload, CheckCircle2, AlertTriangle, FileCode2, X, Play, ChevronDown } from 'lucide-react';
import {
  analyzeCell,
  fetchPipelines,
  type AnalyzeResponse,
  type PipelineInfo,
  type PipelineKey,
} from '../lib/api';
import { resolveAllDemoSamples, type ResolvedSample } from '../lib/samples';
import { CellViewport } from '../components/CellViewport';

const MAX_MB = 10;

const STAGE_TITLES: Record<string, string> = {
  input: 'Input',
  enhancement: 'Enhancement',
  restoration: 'Restoration',
  frequency: 'Frequency',
  segmentation: 'Segmentation',
  morphology: 'Morphology',
  final_mask: 'Final mask',
};

function formatMs(sec: number | null): string {
  if (sec == null) return 'load';
  if (sec < 1) return `${Math.round(sec * 1000)} ms`;
  return `${sec.toFixed(2)} s`;
}

export function DemoPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialPipe = ['a', 'b', 'c'].includes(searchParams.get('pipeline') || '')
    ? (searchParams.get('pipeline') as PipelineKey)
    : 'c';

  const [pipelines, setPipelines] = useState<PipelineInfo[]>([]);
  const [selectedPipeline, setSelectedPipeline] = useState<PipelineKey>(initialPipe);
  const [samples, setSamples] = useState<ResolvedSample[]>([]);

  const [imageBlob, setImageBlob] = useState<Blob | null>(null);
  const [imageName, setImageName] = useState<string>('');
  const [imagePreviewUrl, setImagePreviewUrl] = useState<string>('');
  const [activeSampleId, setActiveSampleId] = useState<string | null>(null);

  const [xmlBlob, setXmlBlob] = useState<Blob | null>(null);
  const [xmlName, setXmlName] = useState<string>('');

  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [selectedStage, setSelectedStage] = useState<string>('overlay');
  const [selectedBoxIdx, setSelectedBoxIdx] = useState<number | null>(null);
  const [yamlOpen, setYamlOpen] = useState<boolean>(false);

  const [running, setRunning] = useState<boolean>(false);
  const [dragActive, setDragActive] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string>('');

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const xmlInputRef = useRef<HTMLInputElement | null>(null);
  const objectUrlRef = useRef<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchPipelines(controller.signal).then(setPipelines).catch(() => {});
    return () => controller.abort();
  }, []);

  const runAnalysis = useCallback(
    async (
      blob: Blob,
      filename: string,
      pipeKey: PipelineKey,
      annotation?: Blob | null,
      annotationName?: string,
    ) => {
      setRunning(true);
      setError(null);
      setSelectedBoxIdx(null);
      setSelectedStage('overlay');
      setStatusMessage(`Running Pipeline ${pipeKey.toUpperCase()} on ${filename}…`);
      try {
        const data = await analyzeCell({
          image: blob,
          filename,
          pipeline: pipeKey,
          annotation: annotation || undefined,
          annotationFilename: annotationName || undefined,
        });
        setResult(data);
        setStatusMessage(
          `Pipeline ${pipeKey.toUpperCase()} completed in ${data.total_time_s.toFixed(2)} seconds: ${data.count} regions, ${data.area_pct.toFixed(2)}% area, ${data.decision}.`,
        );
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Analysis failed.');
        setStatusMessage('Analysis failed.');
      } finally {
        setRunning(false);
      }
    },
    [],
  );

  const selectSample = useCallback(
    async (sample: ResolvedSample, pipeKey: PipelineKey) => {
      if (!sample.url) return;
      setError(null);
      setActiveSampleId(sample.id);
      try {
        const res = await fetch(sample.url);
        if (!res.ok) throw new Error(`Unable to load ${sample.id}.`);
        const blob = await res.blob();
        const filename = sample.url.split('/').pop() || `${sample.id}.jpg`;
        if (objectUrlRef.current) {
          URL.revokeObjectURL(objectUrlRef.current);
          objectUrlRef.current = null;
        }
        setImageBlob(blob);
        setImageName(filename);
        setImagePreviewUrl(sample.url);

        let sampleXmlBlob: Blob | null = null;
        let sampleXmlName = '';
        if (sample.hasXml && sample.xmlUrl) {
          const xRes = await fetch(sample.xmlUrl);
          if (xRes.ok) {
            sampleXmlBlob = await xRes.blob();
            sampleXmlName = `${sample.id}.xml`;
          }
        }
        setXmlBlob(sampleXmlBlob);
        setXmlName(sampleXmlName);
        await runAnalysis(blob, filename, pipeKey, sampleXmlBlob, sampleXmlName);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Unable to load sample.');
      }
    },
    [runAnalysis],
  );

  useEffect(() => {
    let active = true;
    resolveAllDemoSamples().then((resolved) => {
      if (!active) return;
      setSamples(resolved);
      const firstReady = resolved.find((s) => s.url !== null);
      if (firstReady) selectSample(firstReady, initialPipe);
    });
    return () => {
      active = false;
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    };
  }, [initialPipe, selectSample]);

  const handleImageFile = async (file: File) => {
    setError(null);
    if (file.size > MAX_MB * 1024 * 1024) {
      setError(`File is ${(file.size / 1024 / 1024).toFixed(1)} MB. Maximum allowed is ${MAX_MB} MB.`);
      return;
    }
    if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    const url = URL.createObjectURL(file);
    objectUrlRef.current = url;
    setActiveSampleId(null);
    setImageBlob(file);
    setImageName(file.name);
    setImagePreviewUrl(url);
    await runAnalysis(file, file.name, selectedPipeline, xmlBlob, xmlName);
  };

  const handleXmlFile = async (file: File) => {
    setError(null);
    setXmlBlob(file);
    setXmlName(file.name);
    if (imageBlob) await runAnalysis(imageBlob, imageName, selectedPipeline, file, file.name);
  };

  const handleRemoveXml = async () => {
    setXmlBlob(null);
    setXmlName('');
    if (xmlInputRef.current) xmlInputRef.current.value = '';
    if (imageBlob) await runAnalysis(imageBlob, imageName, selectedPipeline, null, '');
  };

  const handlePipelineChange = async (key: PipelineKey) => {
    setSelectedPipeline(key);
    setSearchParams({ pipeline: key }, { replace: true });
    if (imageBlob) await runAnalysis(imageBlob, imageName, key, xmlBlob, xmlName);
  };

  const activePipeInfo = pipelines.find((p) => p.id === selectedPipeline);
  const activeStageObj = result?.stages.find((s) => s.name === selectedStage) || null;
  const activeStageSrc = activeStageObj
    ? `data:image/png;base64,${activeStageObj.png_base64}`
    : null;

  return (
    <div
      className="demo-shell"
      onDragOver={(e) => {
        e.preventDefault();
        setDragActive(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDragActive(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDragActive(false);
        const file = e.dataTransfer.files?.[0];
        if (file) handleImageFile(file);
      }}
    >
      <h1 className="sr-only">SolarScan live defect inspection workbench</h1>
      <div className="sr-only" role="status" aria-live="polite" aria-atomic="true">
        {statusMessage}
      </div>

      {dragActive && (
        <div
          className="demo-drop-overlay"
          onDragLeave={() => setDragActive(false)}
          onClick={() => setDragActive(false)}
        >
          <div className="demo-drop-frame">
            <Upload size={28} color="#FF9F0A" style={{ margin: '0 auto 12px' }} aria-hidden="true" />
            <div style={{ fontSize: 20, fontWeight: 700, marginBottom: 6 }}>
              Drop grayscale EL cell image
            </div>
            <div className="mono" style={{ fontSize: 12, color: 'var(--chamber-muted)' }}>
              Up to 10 MB · ≤ 4096 px · Processed in memory, never stored
            </div>
          </div>
        </div>
      )}

      <div className="wrap">
        {/* Cleanroom Machined Command Plate */}
        <div className="demo-toolbar-plate">
          <div className="demo-command-row">
            <div className="demo-command-group">
              <input
                id="el-image-upload"
                ref={fileInputRef}
                type="file"
                accept="image/*"
                aria-label="Upload grayscale EL cell image"
                className="sr-only"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) handleImageFile(file);
                }}
              />
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => fileInputRef.current?.click()}
              >
                <Upload size={14} aria-hidden="true" />
                Upload EL cell
              </button>

              <input
                id="voc-xml-upload"
                ref={xmlInputRef}
                type="file"
                accept=".xml,text/xml,application/xml"
                aria-label="Upload Pascal VOC ground truth XML"
                className="sr-only"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) handleXmlFile(file);
                }}
              />
              {xmlBlob ? (
                <span className="btn btn-plate btn-sm active-cyan" style={{ gap: 6 }}>
                  <FileCode2 size={13} aria-hidden="true" />
                  <span className="mono" style={{ fontSize: 11.5 }}>{xmlName}</span>
                  <button
                    type="button"
                    aria-label="Remove ground truth XML"
                    onClick={handleRemoveXml}
                    style={{ border: 'none', background: 'transparent', padding: 0, display: 'inline-flex' }}
                  >
                    <X size={13} />
                  </button>
                </span>
              ) : (
                <button
                  type="button"
                  className="btn btn-plate btn-sm"
                  onClick={() => xmlInputRef.current?.click()}
                >
                  <FileCode2 size={13} aria-hidden="true" />
                  + Ground truth XML
                </button>
              )}

              <span className="mono" style={{ fontSize: 11.5, color: 'var(--ink-muted)' }}>
                {imageName ? imageName : 'Drop anywhere · ≤ 10 MB · nothing stored'}
              </span>
            </div>

            <div className="demo-command-group">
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
                      onClick={() => handlePipelineChange(key)}
                    >
                      Pipeline {key.toUpperCase()}
                      {info?.is_tuned ? ' (tuned)' : ''}
                    </button>
                  );
                })}
              </div>

              <button
                type="button"
                className="btn btn-plate btn-sm"
                disabled={!imageBlob || running}
                onClick={() => {
                  if (imageBlob) runAnalysis(imageBlob, imageName, selectedPipeline, xmlBlob, xmlName);
                }}
              >
                <Play size={12} aria-hidden="true" />
                {running ? 'Running…' : 'Re-run'}
              </button>
            </div>
          </div>

          <div className="demo-samples-row">
            <span className="mono" style={{ fontSize: 11, fontWeight: 700, color: 'var(--ink-muted)', whiteSpace: 'nowrap' }}>
              DEV CELLS (PVEL-AD):
            </span>
            {samples.map((sample) => {
              const isReady = sample.url !== null;
              const isActive = activeSampleId === sample.id;
              return (
                <button
                  key={sample.id}
                  type="button"
                  className={`sample-slot${isActive ? ' active' : ''}`}
                  disabled={!isReady || running}
                  aria-pressed={isActive}
                  title={
                    isReady
                      ? `${sample.id} — ${sample.defectLabel} (dev split)`
                      : `Drop ${sample.id}.jpg into web/public/samples/ to enable`
                  }
                  onClick={() => selectSample(sample, selectedPipeline)}
                >
                  {sample.url && <img src={sample.url} alt="" aria-hidden="true" />}
                  <span className="mono">{sample.id}</span>
                  <span style={{ color: 'var(--ink-muted)', fontSize: 11 }}>
                    {isReady ? sample.shortLabel : 'pending'}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        {error && (
          <div className="callout callout-error" role="alert" style={{ marginBottom: 16 }}>
            {error}
          </div>
        )}

        {/* Main Grid: Recessed Darkroom Chamber + Ceramic Telemetry Rail */}
        <div className="demo-work-grid">
          <div className="demo-chamber-card">
            {running && !result ? (
              <div style={{ padding: '72px 24px', textAlign: 'center' }}>
                <div
                  style={{
                    width: 260,
                    height: 3,
                    margin: '0 auto 16px',
                    background: 'rgba(255,255,255,0.14)',
                    position: 'relative',
                    overflow: 'hidden',
                  }}
                >
                  <div
                    style={{
                      position: 'absolute',
                      inset: 0,
                      width: '45%',
                      background: 'linear-gradient(90deg, transparent, #FF9F0A, #fff, transparent)',
                      animation: 'scanRun 1.1s linear infinite',
                    }}
                  />
                </div>
                <div className="mono" style={{ fontSize: 12.5, color: 'var(--chamber-muted)' }}>
                  Executing Pipeline {selectedPipeline.toUpperCase()}…
                </div>
              </div>
            ) : result && imagePreviewUrl ? (
              <CellViewport
                originalSrc={imagePreviewUrl}
                activeStageSrc={selectedStage === 'overlay' ? null : activeStageSrc}
                activeStageLabel={STAGE_TITLES[selectedStage] || selectedStage}
                imageShape={result.image_shape}
                boxes={result.boxes}
                groundTruthBoxes={result.ground_truth?.boxes ?? null}
                selectedBoxIndex={selectedBoxIdx}
                onSelectBox={setSelectedBoxIdx}
                showBoxesOnActiveStage={selectedStage === 'overlay'}
                pipelineLabel={`Pipeline ${result.pipeline.toUpperCase()}`}
              />
            ) : (
              <div style={{ padding: '80px 24px', textAlign: 'center', color: 'var(--chamber-muted)' }}>
                Upload a grayscale EL image or select a dev sample cell above.
              </div>
            )}

            {/* Backlit Light-Table Contact Sheet */}
            {result && (
              <div className="contact-sheet">
                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    justifyContent: 'space-between',
                    alignItems: 'baseline',
                    gap: 8,
                  }}
                >
                  <span style={{ fontSize: 13, fontWeight: 700, color: '#ffffff' }}>
                    Stage contact sheet{' '}
                    <span style={{ fontWeight: 400, color: 'var(--chamber-muted)' }}>
                      (click any frame to inspect full-size)
                    </span>
                  </span>
                  <span className="mono" style={{ fontSize: 11, color: 'var(--chamber-muted)' }}>
                    {result.config_path}
                  </span>
                </div>

                <div className="contact-strip" role="group" aria-label="Pipeline stages">
                  {result.stages.map((stage, idx) => {
                    const isActive = selectedStage === stage.name;
                    return (
                      <motion.button
                        key={`${result.pipeline}-${stage.name}`}
                        type="button"
                        aria-pressed={isActive}
                        className={`contact-frame${isActive ? ' active' : ''}`}
                        initial={{ opacity: 0, y: 6 }}
                        animate={{ opacity: 1, y: 0 }}
                        transition={{ duration: 0.2, delay: idx * 0.04 }}
                        onClick={() => setSelectedStage(stage.name)}
                      >
                        <div className="contact-thumb">
                          <img
                            src={`data:image/png;base64,${stage.png_base64}`}
                            alt={`${STAGE_TITLES[stage.name] || stage.name} stage`}
                            loading="lazy"
                          />
                        </div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', fontSize: 11.5 }}>
                          <span style={{ fontWeight: 700, color: isActive ? 'var(--laser-hot)' : '#ffffff' }}>
                            {idx + 1}. {STAGE_TITLES[stage.name] || stage.name}
                          </span>
                          <span className="mono" style={{ fontSize: 10.5, color: 'var(--chamber-muted)' }}>
                            {formatMs(stage.time_s)}
                          </span>
                        </div>
                        <span className="mono" style={{ fontSize: 10, color: 'var(--chamber-muted)' }}>
                          {stage.dtype}
                        </span>
                      </motion.button>
                    );
                  })}

                  <motion.button
                    type="button"
                    aria-pressed={selectedStage === 'overlay'}
                    className={`contact-frame${selectedStage === 'overlay' ? ' active' : ''}`}
                    initial={{ opacity: 0, y: 6 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.2, delay: result.stages.length * 0.04 }}
                    onClick={() => setSelectedStage('overlay')}
                  >
                    <div className="contact-thumb">
                      <img src={imagePreviewUrl} alt="Final boxes overlay" />
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', fontSize: 11.5 }}>
                      <span style={{ fontWeight: 700, color: selectedStage === 'overlay' ? 'var(--laser-hot)' : '#ffffff' }}>
                        {result.stages.length + 1}. Boxes
                      </span>
                      <span className="mono" style={{ fontSize: 10.5, color: 'var(--laser-hot)' }}>
                        {result.count}
                      </span>
                    </div>
                    <span className="mono" style={{ fontSize: 10, color: 'var(--chamber-muted)' }}>
                      {result.area_pct.toFixed(1)}% area
                    </span>
                  </motion.button>
                </div>
              </div>
            )}
          </div>

          {/* Right Ceramic Telemetry Rail */}
          <aside className="demo-rail" aria-label="Inspection measurements">
            <div className="rail-stat-grid">
              <div className="rail-stat">
                <span className="rail-k">Decision</span>
                <span className="rail-v">
                  {result ? (
                    result.decision === 'defective' ? (
                      <span style={{ color: 'var(--warn)', display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: 16 }}>
                        <AlertTriangle size={15} aria-hidden="true" />
                        Defective
                      </span>
                    ) : (
                      <span style={{ color: 'var(--ok)', display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: 16 }}>
                        <CheckCircle2 size={15} aria-hidden="true" />
                        OK
                      </span>
                    )
                  ) : (
                    '—'
                  )}
                </span>
                <span className="rail-sub mono">count &gt; 0</span>
              </div>

              <div className="rail-stat">
                <span className="rail-k">Defect count</span>
                <span className="rail-v tabular">{result ? result.count : '—'}</span>
                <span className="rail-sub mono">
                  {result?.ground_truth
                    ? `GT ${result.ground_truth.count}, |Δ|=${result.ground_truth.count_error}`
                    : '8-connected'}
                </span>
              </div>

              <div className="rail-stat">
                <span className="rail-k">Defect area</span>
                <span className="rail-v tabular">
                  {result ? `${result.area_pct.toFixed(2)}%` : '—'}
                </span>
                <span className="rail-sub mono">
                  {result ? `${result.image_shape[1]}×${result.image_shape[0]} px` : '—'}
                </span>
              </div>

              <div className="rail-stat">
                <span className="rail-k">Runtime</span>
                <span className="rail-v tabular">
                  {result ? `${result.total_time_s.toFixed(3)}s` : '—'}
                </span>
                <span className="rail-sub mono">
                  {result?.ground_truth
                    ? `IoU ${result.ground_truth.box_union_iou.toFixed(3)}`
                    : 'CPU only'}
                </span>
              </div>
            </div>

            {activePipeInfo && (
              <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--rule-soft)', background: 'var(--plate-pure)' }}>
                <div style={{ fontSize: 13, fontWeight: 800, marginBottom: 3 }}>
                  {activePipeInfo.label}
                </div>
                <div className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)', lineHeight: 1.5 }}>
                  {activePipeInfo.description}
                </div>
              </div>
            )}

            <div>
              <div className="boxes-ledger-head">
                <span>Bounding boxes ({result?.count ?? 0})</span>
                <span className="mono" style={{ fontSize: 10.5, color: 'var(--ink-muted)' }}>
                  x0, y0, x1, y1
                </span>
              </div>

              <div className="boxes-ledger-scroll">
                {result && result.boxes.length > 0 ? (
                  result.boxes.slice(0, 120).map((box, idx) => {
                    const [x0, y0, x1, y1] = box;
                    const isSel = selectedBoxIdx === idx;
                    return (
                      <button
                        key={idx}
                        type="button"
                        className={`box-ledger-row mono${isSel ? ' selected' : ''}`}
                        onClick={() => {
                          setSelectedStage('overlay');
                          setSelectedBoxIdx(isSel ? null : idx);
                        }}
                      >
                        <span style={{ fontWeight: 700, color: isSel ? 'var(--cobalt)' : 'var(--ink)' }}>
                          #{idx + 1}
                        </span>
                        <span style={{ color: 'var(--ink-muted)' }}>
                          ({x0}, {y0}, {x1}, {y1})
                        </span>
                        <span style={{ color: 'var(--ink-secondary)' }}>
                          {x1 - x0 + 1}×{y1 - y0 + 1}
                        </span>
                      </button>
                    );
                  })
                ) : (
                  <div style={{ padding: 16, fontSize: 13, color: 'var(--ink-muted)' }}>
                    No defect boxes detected.
                  </div>
                )}
              </div>
            </div>

            {/* Expandable Width-Scaled Effective YAML Inspector */}
            {result && (
              <div className="yaml-drawer">
                <button
                  type="button"
                  onClick={() => setYamlOpen((v) => !v)}
                  aria-expanded={yamlOpen}
                  style={{
                    width: '100%',
                    padding: '11px 16px',
                    border: 'none',
                    background: 'transparent',
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    fontSize: 12,
                    fontWeight: 700,
                    color: 'var(--ink)',
                  }}
                >
                  <span className="mono">Effective scaled config</span>
                  <ChevronDown
                    size={15}
                    aria-hidden="true"
                    style={{
                      transform: yamlOpen ? 'rotate(180deg)' : 'none',
                      transition: 'transform 150ms ease',
                    }}
                  />
                </button>
                {yamlOpen && (
                  <pre className="yaml-pre">
                    {JSON.stringify(result.effective_config, null, 2)}
                  </pre>
                )}
              </div>
            )}
          </aside>
        </div>
      </div>
    </div>
  );
}
