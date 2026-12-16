export interface SampleCell {
  id: string;
  defectLabel: string;
  shortLabel: string;
  split: 'dev';
  candidateUrls: string[];
  xmlUrl?: string;
  role: 'hero' | 'demo';
}

/**
 * Approved dev-split cells from data/splits/dev.txt (never test.txt).
 * Drop img000383.jpg, img001934.jpg, img001330.jpg, img000830.jpg, and
 * img021107.jpg (plus optional .xml files) into web/public/samples/ to enable
 * all five demo presets automatically.
 */
export const HERO_CELL: SampleCell = {
  id: 'img000006',
  defectLabel: 'Crack and finger interruptions',
  shortLabel: 'dev cell',
  split: 'dev',
  candidateUrls: ['/samples/img000006.jpg', '/samples/img000006.png'],
  xmlUrl: '/samples/img000006.xml',
  role: 'hero',
};

export const DEMO_SAMPLE_CELLS: SampleCell[] = [
  {
    id: 'img000383',
    defectLabel: 'Crack',
    shortLabel: 'crack',
    split: 'dev',
    candidateUrls: ['/samples/img000383.jpg', '/samples/img000383.png'],
    xmlUrl: '/samples/img000383.xml',
    role: 'demo',
  },
  {
    id: 'img001934',
    defectLabel: 'Finger interruption',
    shortLabel: 'finger',
    split: 'dev',
    candidateUrls: ['/samples/img001934.jpg', '/samples/img001934.png'],
    xmlUrl: '/samples/img001934.xml',
    role: 'demo',
  },
  {
    id: 'img001330',
    defectLabel: 'Black core',
    shortLabel: 'b. core',
    split: 'dev',
    candidateUrls: ['/samples/img001330.jpg', '/samples/img001330.png'],
    xmlUrl: '/samples/img001330.xml',
    role: 'demo',
  },
  {
    id: 'img000830',
    defectLabel: 'Star crack',
    shortLabel: 'star',
    split: 'dev',
    candidateUrls: ['/samples/img000830.jpg', '/samples/img000830.png'],
    xmlUrl: '/samples/img000830.xml',
    role: 'demo',
  },
  {
    id: 'img021107',
    defectLabel: 'Horizontal dislocation',
    shortLabel: 'h. disloc',
    split: 'dev',
    candidateUrls: ['/samples/img021107.jpg', '/samples/img021107.png'],
    xmlUrl: '/samples/img021107.xml',
    role: 'demo',
  },
];

export interface ResolvedSample extends SampleCell {
  url: string | null;
  hasXml: boolean;
}

async function probeImageUrl(url: string): Promise<boolean> {
  try {
    const res = await fetch(url, { method: 'HEAD' });
    const ct = res.headers.get('content-type') || '';
    return res.ok && ct.startsWith('image/');
  } catch {
    return false;
  }
}

async function probeXmlUrl(url?: string): Promise<boolean> {
  if (!url) return false;
  try {
    const res = await fetch(url, { method: 'HEAD' });
    const ct = res.headers.get('content-type') || '';
    return res.ok && (ct.includes('xml') || ct.includes('text/plain'));
  } catch {
    return false;
  }
}

export async function resolveSample(sample: SampleCell): Promise<ResolvedSample> {
  let foundUrl: string | null = null;
  for (const url of sample.candidateUrls) {
    if (await probeImageUrl(url)) {
      foundUrl = url;
      break;
    }
  }
  const hasXml = foundUrl ? await probeXmlUrl(sample.xmlUrl) : false;
  return { ...sample, url: foundUrl, hasXml };
}

export async function resolveAllDemoSamples(): Promise<ResolvedSample[]> {
  const results = await Promise.all(DEMO_SAMPLE_CELLS.map(resolveSample));
  const anyReady = results.some((s) => s.url !== null);
  if (anyReady) {
    return results;
  }
  // Until the 5 JPEGs are added to web/public/samples/, expose hero dev cell img000006
  // alongside the 5 named dev slots so users can test live inference immediately.
  const heroResolved = await resolveSample(HERO_CELL);
  return heroResolved.url ? [heroResolved, ...results] : results;
}
