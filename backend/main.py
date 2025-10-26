import os
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse, JSONResponse
import asyncio
import json
from pydantic import BaseModel
from .service import TransformerVizService

# Layout detection:
# This server lives in either:
#  - <repo_root>/backend/server.py
#  - <repo_root>/Transformer Visualizations/backend/server.py
# We want TRANSFORMER_DIR to point to the folder containing ultimate_transformer_viz.py
service = TransformerVizService.build_default()

app = FastAPI(title="Transformer Viz Service")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve run artifacts (images/JSON) under /runs and /api/runs for dev proxy
app.mount("/runs", StaticFiles(directory=str(service.cfg.runs_dir)), name="runs")
app.mount("/api/runs", StaticFiles(directory=str(service.cfg.runs_dir)), name="api_runs")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/history")
def history():
    return service.list_runs()

class RunRequest(BaseModel):
    prompt: str
    max_new_tokens: Optional[int] = None

class RenameRequest(BaseModel):
    name: str


@app.post("/run")
def run_viz(body: RunRequest):
    try:
        return service.run_viz(prompt=body.prompt, max_new_tokens=body.max_new_tokens)
    except TimeoutError:
        raise HTTPException(status_code=504, detail="generation timed out")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/run/start")
def run_start(body: RunRequest):
    run_id = service.start_run(prompt=body.prompt, max_new_tokens=body.max_new_tokens)
    return {"run_id": run_id}


@app.get("/status/{run_id}")
def get_status(run_id: str):
    status = service.get_status(run_id)
    if status is None:
        raise HTTPException(status_code=404, detail="unknown run_id")
    return status


@app.get("/result/{run_id}")
def get_result(run_id: str):
    res = service.get_result(run_id)
    if res is None:
        status = service.get_status(run_id) or {"run_id": run_id, "done": False}
        # If an error occurred, return typed error payload
        if status.get("error"):
            return JSONResponse({"type": "error", "error": status.get("error"), "progress": status}, status_code=500)
        return JSONResponse({"type": "status", "status": "pending", "progress": status}, status_code=202)
    # Success: wrap with type for consistency
    return JSONResponse({"type": "result", "data": res})


@app.get("/progress/{run_id}")
async def progress_stream(run_id: str):
    async def event_gen():
        last = None
        while True:
            status = service.get_status(run_id)
            if status is not None and status != last:
                # Ensure a type is present
                payload_obj = {**status}
                if payload_obj.get("error"):
                    payload_obj.setdefault("type", "error")
                else:
                    payload_obj.setdefault("type", "status")
                payload = json.dumps(payload_obj)
                yield f"data: {payload}\n\n"
                last = status.copy()
                if status.get("done"):
                    break
            await asyncio.sleep(0.5)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.get("/history")
def history():
    return service.list_runs()


@app.post("/history/{run_id}/rename")
def rename_run(run_id: str, body: RenameRequest):
    try:
        service.rename_run(run_id, body.name)
        return {"ok": True}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="unknown run_id")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/history/{run_id}")
def delete_run(run_id: str):
    try:
        service.delete_run(run_id)
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
