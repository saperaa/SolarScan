export interface RolePackage {
  number: number;
  title: string;
  files: string[];
  numpyImplementations: string[];
  mainExperiment: string;
}

export interface TeamMember {
  name: string;
  github: string;
  githubUrl: string;
  roles: RolePackage[];
}

/**
 * Sourced directly from docs/roles.md.
 */
export const TEAM_MEMBERS: TeamMember[] = [
  {
    name: 'Mohamed Alaa',
    github: '@saperaa',
    githubUrl: 'https://github.com/saperaa',
    roles: [
      {
        number: 1,
        title: 'Tech Lead',
        files: ['src/pipeline.py', 'configs/'],
        numpyImplementations: ['Connected-component labelling', 'boxes_to_mask'],
        mainExperiment: 'Final pipeline at 3 noise levels x 3 seeds',
      },
      {
        number: 5,
        title: 'Segmentation',
        files: ['src/segmentation.py'],
        numpyImplementations: ['Otsu threshold', 'Sobel magnitude'],
        mainExperiment: 'Detector & threshold-method studies',
      },
    ],
  },
  {
    name: 'Abdelrahman Wanas',
    github: '@abdelrahman22wanas',
    githubUrl: 'https://github.com/abdelrahman22wanas',
    roles: [
      {
        number: 2,
        title: 'Data & Baseline',
        files: ['src/data.py', 'src/metrics.py', 'src/baselines.py', 'baseline configs'],
        numpyImplementations: ['Global threshold', 'Nearest-neighbour downsampling'],
        mainExperiment: 'Resolution & gray-level study; Pipeline A vs baselines',
      },
      {
        number: 6,
        title: 'Morphology & Evaluation',
        files: ['src/morphology.py', 'src/evaluate.py', 'src/run_pipeline.py', 'app/'],
        numpyImplementations: ['Erosion & dilation', 'Hole filling'],
        mainExperiment: 'Structuring-element size/shape study; failure analysis',
      },
    ],
  },
  {
    name: 'Yousef Elhusseiny',
    github: '@YousefElhusseiny',
    githubUrl: 'https://github.com/YousefElhusseiny',
    roles: [
      {
        number: 3,
        title: 'Enhancement',
        files: ['src/enhancement.py'],
        numpyImplementations: ['2-D convolution', 'Histogram equalization'],
        mainExperiment: 'Enhancement comparison; kernel-size study',
      },
    ],
  },
  {
    name: 'Omar Hany Elazab',
    github: '@OmarElshaer1',
    githubUrl: 'https://github.com/OmarElshaer1',
    roles: [
      {
        number: 4,
        title: 'Restoration & Frequency',
        files: ['src/restoration.py', 'src/frequency.py', 'src/psnr_study.py'],
        numpyImplementations: ['Median filter', 'Butterworth / notch filter'],
        mainExperiment: 'PSNR per noise type; spatial vs frequency ablation',
      },
    ],
  },
];

export const REPO_URL = 'https://github.com/saperaa/SolarScan';

export const PVEL_AD_CITATION =
  'B. Su, Z. Zhou, and H. Chen, "PVEL-AD: A Large-Scale Open-World Dataset for Photovoltaic Cell Anomaly Detection," IEEE Trans. Ind. Inform., 2022, doi: 10.1109/TII.2022.3162846.';

export const PVEL_AD_BIBTEX = `@article{su2022pvelad,
  author  = {Su, Binyi and Zhou, Zhong and Chen, Haiyong},
  title   = {PVEL-AD: A Large-Scale Open-World Dataset for Photovoltaic Cell Anomaly Detection},
  journal = {IEEE Transactions on Industrial Informatics},
  year    = {2022},
  doi     = {10.1109/TII.2022.3162846}
}`;
