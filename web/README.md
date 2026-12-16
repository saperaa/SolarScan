# SolarScan Web

React + Vite + TypeScript frontend for SolarScan. Calls the real FastAPI backend in `api/` and reads all benchmark numbers live from `GET /api/results` (never hard-coded).

## Local development

Start the FastAPI backend from the repo root:

```bash
uvicorn api.main:app --port 8001
```

Then start the frontend:

```bash
cd web
npm install
npm run dev
```

Vite proxies `/api/*` to `http://127.0.0.1:8001` by default (override with `VITE_API_PROXY_TARGET`).

## Sample dev cells

Drop the five approved PVEL-AD dev-split JPEGs (and optional Pascal VOC `.xml` annotations) into `web/public/samples/`:

- `img000383.jpg` (crack)
- `img001934.jpg` (finger)
- `img001330.jpg` (black core)
- `img000830.jpg` (star crack)
- `img021107.jpg` (horizontal dislocation)

Hero cell: `img000006.png` (or `img000006.jpg`). Never place any `data/splits/test.txt` image in `web/public/samples/`.

## Production build (Vercel)

Set `VITE_API_BASE_URL` to your deployed Hugging Face Space URL (for example `https://<space>.hf.space`) and build with:

```bash
npm run build
```
