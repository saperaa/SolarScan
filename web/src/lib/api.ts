export type PipelineKey = 'a' | 'b' | 'c';

export interface PipelineStageBlock {
  id: string;
  title: string;
  operations: string[];
  output_type: string;
}

export interface PipelineInfo {
  id: PipelineKey;
  name: string;
  label: string;
  description: string;
  config_path: string;
  is_tuned: boolean;
  reference_width: number | null;
  has_frequency_notch: boolean;
  stages: PipelineStageBlock[];
  config: Record<string, unknown>;
}

export interface StageImage {
  name: string;
  dtype: 'uint8' | 'bool';
  width: number;
  height: number;
  time_s: number | null;
  png_base64: string;
}

export interface DetectionPRF {
  tp: number;
  fp: number;
  fn: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface GroundTruthObject {
  class_name: string;
  box: [number, number, number, number];
  in_scope: boolean;
}

export interface GroundTruthResult {
  count: number;
  boxes: [number, number, number, number][];
  objects: GroundTruthObject[];
  box_union_iou: number;
  count_error: number;
  detection_at_0_3: DetectionPRF;
  detection_at_0_5: DetectionPRF;
}

export interface AnalyzeResponse {
  pipeline: PipelineKey;
  pipeline_name: string;
  config_path: string;
  is_tuned: boolean;
  image_shape: [number, number];
  effective_config: Record<string, unknown>;
  decision: 'defective' | 'ok';
  count: number;
  area_pct: number;
  boxes: [number, number, number, number][];
  timings_s: Record<string, number>;
  total_time_s: number;
  stages: StageImage[];
  ground_truth: GroundTruthResult | null;
}

export interface LoggedRun {
  run_id: string;
  date: string;
  author: string;
  pipeline: string;
  stage: string;
  method: string;
  params: Record<string, unknown>;
  seed: number | null;
  time_s: number | null;
  split: 'dev' | 'test';
  image_count: number | null;
  is_full_split: boolean;
  is_smoke_test: boolean;
  is_tuned: boolean;
  notes: string;
  metrics: Record<string, number>;
  formatted: Record<string, string>;
}

export interface ComparisonRow extends LoggedRun {
  key: string;
  label: string;
}

export interface HeadlineSummary {
  subject_key: string;
  subject_label: string;
  subject_run_id: string;
  baseline_label: string;
  baseline_run_id: string;
  split: 'dev' | 'test';
  image_count: number | null;
  metrics: {
    'f1_iou0.3': {
      value: number | null;
      formatted: string | null;
      baseline_value: number | null;
      baseline_formatted: string | null;
      delta_pct: number | null;
    };
    count_error_mean: {
      value: number | null;
      formatted: string | null;
      baseline_value: number | null;
      baseline_formatted: string | null;
      delta_pct: number | null;
    };
    box_union_iou: {
      mean: number | null;
      std: number | null;
      formatted: string | null;
      mean_formatted: string | null;
      std_formatted: string | null;
      baseline_mean: number | null;
      baseline_formatted: string | null;
      delta_pct: number | null;
    };
  };
}

export interface PsrnFilterResult {
  method: string;
  psnr_mean: number;
  formatted: string | null;
}

export interface PsnrCondition {
  noise: string;
  level: number;
  split: 'dev' | 'test';
  image_count: number | null;
  best_method: string | null;
  filters: PsrnFilterResult[];
}

export interface ResultsResponse {
  source: string;
  total_runs: number;
  has_test_results: boolean;
  headline: HeadlineSummary | null;
  comparisons: ComparisonRow[];
  segmentation_study: {
    threshold: LoggedRun[];
    detector: LoggedRun[];
  };
  psnr_study: {
    split: 'dev' | 'test';
    image_count: number | null;
    date: string | null;
    conditions: PsnrCondition[];
  };
  morphology_study: {
    element: LoggedRun[];
    element_is_smoke_test: boolean;
    order: LoggedRun[];
  };
  resolution_study: LoggedRun[];
  ablations: LoggedRun[];
  test_results: LoggedRun[];
  runs: LoggedRun[];
}

export interface NotchPeak {
  index: number;
  active: boolean;
  row: number;
  col: number;
  row_norm: number;
  col_norm: number;
  sym_row: number;
  sym_col: number;
  sym_row_norm: number;
  sym_col_norm: number;
  offset: [number, number];
  period_px: number | null;
}

export interface NotchPreviewResponse {
  image_shape: [number, number];
  n_peaks: number;
  d0: number;
  exclude: number;
  energy_removed_pct: number;
  peaks: NotchPeak[];
  original_png_base64: string;
  notched_png_base64: string;
  spectrum_before_png_base64: string;
  spectrum_after_png_base64: string;
  transfer_h_png_base64: string;
}

const RAW_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || '';
export const API_BASE = RAW_BASE.replace(/\/+$/, '');

function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

async function parseJsonOrThrow<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const data = await response.json();
      if (typeof data?.detail === 'string') {
        message = data.detail;
      }
    } catch {
      // keep default status text
    }
    throw new Error(message);
  }
  return (await response.json()) as T;
}

export async function fetchHealth(signal?: AbortSignal): Promise<boolean> {
  try {
    const res = await fetch(apiUrl('/api/health'), { signal });
    if (!res.ok) return false;
    const body = await res.json();
    return body?.status === 'ok';
  } catch {
    return false;
  }
}

export async function fetchPipelines(signal?: AbortSignal): Promise<PipelineInfo[]> {
  const res = await fetch(apiUrl('/api/pipelines'), { signal });
  const body = await parseJsonOrThrow<{ pipelines: PipelineInfo[] }>(res);
  return body.pipelines;
}

export async function fetchResults(signal?: AbortSignal): Promise<ResultsResponse> {
  const res = await fetch(apiUrl('/api/results'), { signal });
  return parseJsonOrThrow<ResultsResponse>(res);
}

export async function analyzeCell(params: {
  image: Blob;
  filename: string;
  pipeline: PipelineKey;
  annotation?: Blob | null;
  annotationFilename?: string;
  signal?: AbortSignal;
}): Promise<AnalyzeResponse> {
  const form = new FormData();
  form.append('image', params.image, params.filename);
  form.append('pipeline', params.pipeline);
  if (params.annotation && params.annotationFilename) {
    form.append('annotation', params.annotation, params.annotationFilename);
  }
  const res = await fetch(apiUrl('/api/analyze'), {
    method: 'POST',
    body: form,
    signal: params.signal,
  });
  return parseJsonOrThrow<AnalyzeResponse>(res);
}

export async function fetchNotchPreview(params: {
  image: Blob;
  filename: string;
  nPeaks?: number;
  d0?: number;
  exclude?: number;
  activePeaks?: number[];
  signal?: AbortSignal;
}): Promise<NotchPreviewResponse> {
  const form = new FormData();
  form.append('image', params.image, params.filename);
  form.append('n_peaks', String(params.nPeaks ?? 4));
  form.append('d0', String(params.d0 ?? 3));
  form.append('exclude', String(params.exclude ?? 10));
  if (params.activePeaks) {
    form.append('active_peaks', JSON.stringify(params.activePeaks));
  }
  const res = await fetch(apiUrl('/api/notch-preview'), {
    method: 'POST',
    body: form,
    signal: params.signal,
  });
  return parseJsonOrThrow<NotchPreviewResponse>(res);
}
