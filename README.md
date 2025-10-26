# LLM Visual Dashboard (React + FastAPI)

Interactive transformer visualization with a React (TypeScript) frontend and FastAPI backend. Enter any prompt, watch live generation progress, and explore attention heatmaps, top‑k choices, entropy, and generated artifacts. A chat‑style history sidebar lets you load, rename, and delete past runs.

## Features
- Prompt input in the UI; backend runs a parameterized Python visualizer.
- Dual-index token selection (absIdx vs genIdx) with prompt-aware gating.
- Plots: attention heatmaps (Plotly), confidence over time, entropy bars.
- Generated images gallery (PNG artifacts) per run.
- Live progress bar via SSE (percent + current stage text).
- Clean error reporting (Markdown) with a “View logs” link per run.
- Chat-style history sidebar: load runs, inline rename, delete, refresh; own scrollbar.
- Keyboard navigation: left/right arrows move the generation step.

## Repository Layout
```
Transformer Visualizations/
  backend/
    main.py          # FastAPI app
    service.py       # run orchestration, status/results, history
    requirements.txt
  frontend/
    index.html
    vite.config.js
    package.json
    tsconfig.json
    src/
      App.tsx
      main.tsx
      styles.css
  ultimate_transformer_viz.py   # invoked by backend; emits JSON + images
  runs/                         # created at runtime; one folder per run
```

## Requirements
- Python 3.9+ for backend
- Node 18+ for frontend
- Local Hugging Face model directory (downloaded separately)

## Environment
- `VIZ_MODEL_PATH` (preferred) or `MODEL_PATH`: absolute path to your local model directory
  - PowerShell: `$env:VIZ_MODEL_PATH='C:\\path\\to\\model'`
  - CMD: `set VIZ_MODEL_PATH=C:\\path\\to\\model`
  - Bash: `export VIZ_MODEL_PATH=/abs/path/to/model`

The Python visualizer uses `local_files_only=True`; the model path must exist locally.

## Quick Start
### 1) Backend
```
python -m venv .venv
# Activate the venv
#   Windows PowerShell: .\.venv\Scripts\Activate.ps1
#   Windows CMD:        .\.venv\Scripts\activate.bat
#   Unix/macOS:         source .venv/bin/activate

pip install -r "Transformer Visualizations/backend/requirements.txt"

# Set model path (example for PowerShell)
$env:VIZ_MODEL_PATH='C:\\path\\to\\local\\model'

uvicorn "Transformer Visualizations.backend.main:app" --reload --port 8000
```
Verify: open `http://127.0.0.1:8000/health` → `{ "status": "ok" }`.

### 2) Frontend
```
cd "Transformer Visualizations/frontend"
npm install
npm run dev
```
Open the shown URL (typically `http://localhost:5173`). The dev server proxies `/api/*` to the backend (see `vite.config.js`). Alternatively set `VITE_API_BASE=http://127.0.0.1:8000` and the app will call the API directly.

## Usage
1) Enter a prompt, click Run.
2) Watch the determinate progress bar (percent + current stage).
3) Click tokens to inspect attention plots; use the slider or `<`/`>` arrows for generation steps; keyboard left/right works too.
4) View generated images in the “Generated Images” card (thumbnails link to PNGs).
5) Use the History sidebar:
   - Click a run to load it instantly (no rerun)
   - Click ✏️ to rename (Enter to save, Esc to cancel)
   - Click 🗑️ to delete (with confirmation)
   - Click Refresh to rescan the runs folder
6) On errors, a red card shows a Markdown-formatted message and a “View logs” link.

## API Overview
- `GET /health` → status
- `POST /run` → blocking run; returns final JSON
- `POST /run/start` → async run; returns `{ run_id }`
- `GET /progress/{run_id}` → SSE progress stream (typed events)
- `GET /status/{run_id}` → latest status (typed JSON)
- `GET /result/{run_id}` →
  - 200 `{ type: "result", data: {...} }` when done
  - 202 `{ type: "status", status: "pending", progress: {...} }` when running
  - 500 `{ type: "error", error: "...", progress: {...} }` on error
- `GET /history` → list runs (id, mtime, prompt, name, images)
- `POST /history/{run_id}/rename` → set friendly name
- `DELETE /history/{run_id}` → delete run
- Static artifacts: `/api/runs/{run_id}/...` (images, JSON, logs)

All status-like payloads include a `type` field: `"status"`, `"error"`, or `"result"`.

## Artifacts
Each run folder `runs/{run_id}/` contains:
- `transformer_viz_data.json` (rendered by the UI)
- `*.png` plots (optional reference; UI renders from JSON)
- `run.log` (full stdout/stderr; linked in error UI)

## Troubleshooting
- 501 “Unsupported method ('POST')”
  - The request hit a static server (not FastAPI). Use Vite’s proxy or set `VITE_API_BASE` to the backend URL.
- HFValidationError: Repo id must be…
  - The model path is invalid. Set `VIZ_MODEL_PATH` to an absolute directory that exists.
- No progress updates
  - Verify `/progress/{run_id}` streams in your browser. Ensure the frontend base URL points to the FastAPI server.
- Images don’t render
  - Ensure dev proxy maps `/api` to the backend; images are served under `/api/runs/...`.

## Customization
- Visualizer stages: add more `PROGRESS {...}` prints in `ultimate_transformer_viz.py` for finer-grained progress.
- Sidebar: add search, make it collapsible/resizable, persist width.
- Packaging: add Dockerfiles and a compose stack for one‑command dev.

---

If you’d like a production build (Nginx serving the built frontend and proxying to FastAPI), or a Docker setup, open an issue or PR.
