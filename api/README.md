# SolarScan API

FastAPI backend exposing SolarScan's classical image-processing pipelines (`src.pipeline.run` and `src.config.load_pipeline_config`) without duplicating image processing in the browser.

## Endpoints

- `GET /api/health` — liveness check.
- `GET /api/pipelines` — active Pipeline A, B, and C definitions read directly from `configs/tuned/pipeline_*.yaml` (falling back to `configs/pipeline_*.yaml`).
- `POST /api/analyze` — multipart form upload (`image`, `pipeline=a|b|c`, optional Pascal VOC `annotation` XML). Returns `boxes`, `count`, `area_pct`, `decision`, `timings_s`, base64 PNGs of every stage downscaled to <= 512 px, and ground-truth metrics when an XML is provided.
- `GET /api/results` — live summary parsed from `experiments/experiment_log.csv`.
- `POST /api/notch-preview` — runs `src.frequency` busbar peak detection and selective notch filtering for interactive frequency-domain inspection.

Limits: images up to 10 MB and 4096 px per side, decoded via `src.data.load_image`. No uploaded file is retained on disk.

## Run locally

From the repository root:

```bash
uvicorn api.main:app --reload --port 8000
```

Run API tests and lint:

```bash
flake8 api
pytest api/test_api.py
```

## Docker (Hugging Face Spaces)

Build from the repository root so `src/`, `configs/`, and `experiments/experiment_log.csv` are available in the build context:

```bash
docker build -f api/Dockerfile -t solarscan-api .
docker run -p 7860:7860 solarscan-api
```
