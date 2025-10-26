Backend (FastAPI)

Config:
- Set `VIZ_MODEL_PATH` (preferred) or `MODEL_PATH` env var to the local model directory.

Endpoints:
- GET `/health` → simple health check
- POST `/run` → body: `{ "prompt": string, "max_new_tokens"?: number }`
  - Runs the visualizer using the model path from env.
  - Returns the generated `transformer_viz_data.json` as JSON.

Run locally:
1) Create a venv and install deps
   - `python -m venv .venv && source .venv/bin/activate` (Windows: `.venv\\Scripts\\activate`)
   - `pip install -r backend/requirements.txt`
2) Ensure your model is available locally. Set env:
   - Linux/macOS: `export VIZ_MODEL_PATH=/path/to/local/model`
   - Windows CMD: `set VIZ_MODEL_PATH=C:\\path\\to\\model`
   - Windows PowerShell: `$env:VIZ_MODEL_PATH='C:\\path\\to\\model'`
3) Start the API: `uvicorn backend.server:app --reload --port 8000`

Notes:
- The service stores each run under `runs/<id>/` with the JSON and any generated images.
- The script uses `local_files_only=True` on transformers; ensure the referenced model path exists.
