from __future__ import annotations

import os
import json
import uuid
import sys
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Dict, Any
import threading
import time
import json as jsonlib
import shutil
from dotenv import load_dotenv
load_dotenv()

@dataclass
class VizServiceConfig:
    transformer_dir: Path
    script_path: Path
    runs_dir: Path
    python_executable: str
    model_path: Optional[str]
    timeout_sec: int = 60 * 60


class TransformerVizService:
    def __init__(self, cfg: VizServiceConfig) -> None:
        self.cfg = cfg
        self.cfg.runs_dir.mkdir(parents=True, exist_ok=True)
        self._status: Dict[str, Dict[str, Any]] = {}
        self._results: Dict[str, Dict[str, Any]] = {}

    # ---------- Async run with progress ----------
    def start_run(self, prompt: str, max_new_tokens: Optional[int] = None) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        run_id = uuid.uuid4().hex[:8]
        out_dir = self.cfg.runs_dir / run_id
        out_dir.mkdir(parents=True, exist_ok=True)

        self._status[run_id] = {
            "run_id": run_id,
            "pct": 0,
            "stage": "starting",
            "message": "Starting run",
            "done": False,
            "type": "status",
        }

        t = threading.Thread(target=self._worker, args=(run_id, prompt, max_new_tokens, out_dir), daemon=True)
        t.start()
        return run_id

    def get_status(self, run_id: str) -> Optional[Dict[str, Any]]:
        st = self._status.get(run_id)
        if st is None:
            # If run folder exists on disk, report done status so clients can fetch results
            out_dir = self.cfg.runs_dir / run_id
            if out_dir.exists():
                return {"run_id": run_id, "done": True, "pct": 100, "type": "status"}
        return st

    def get_result(self, run_id: str) -> Optional[Dict[str, Any]]:
        res = self._results.get(run_id)
        if res is not None:
            return res
        # Fallback: load from disk
        out_dir = self.cfg.runs_dir / run_id
        json_path = out_dir / "transformer_viz_data.json"
        if json_path.exists():
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                images = sorted([p.name for p in out_dir.glob("*.png")])
                image_urls = [f"/api/runs/{run_id}/{name}" for name in images]
                data.setdefault("_run", {"id": run_id, "images": image_urls})
                self._results[run_id] = data
                return data
            except Exception:
                return None
        return None

    def list_runs(self) -> list[Dict[str, Any]]:
        items: list[Dict[str, Any]] = []
        for d in sorted(self.cfg.runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not d.is_dir():
                continue
            run_id = d.name
            mtime = d.stat().st_mtime
            json_path = d / "transformer_viz_data.json"
            meta_path = d / "meta.json"
            entry: Dict[str, Any] = {"id": run_id, "mtime": mtime}
            if meta_path.exists():
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    if isinstance(meta, dict) and meta.get("name"):
                        entry["name"] = meta.get("name")
                except Exception:
                    pass
            if json_path.exists():
                try:
                    with open(json_path, "r", encoding="utf-8") as f:
                        obj = json.load(f)
                    prompt = obj.get("metadata", {}).get("prompt", "")
                    gen_text = obj.get("metadata", {}).get("generated_text", "")
                    entry.update({
                        "prompt": prompt,
                        "generated_text": gen_text,
                        "num_tokens": obj.get("metadata", {}).get("num_tokens"),
                        "prompt_length": obj.get("metadata", {}).get("prompt_length"),
                    })
                    images = sorted([p.name for p in d.glob("*.png")])
                    entry["images"] = [f"/api/runs/{run_id}/{name}" for name in images]
                except Exception:
                    pass
            items.append(entry)
        return items

    def rename_run(self, run_id: str, name: str) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be non-empty string")
        out_dir = self.cfg.runs_dir / run_id
        if not out_dir.exists():
            raise FileNotFoundError("unknown run_id")
        meta_path = out_dir / "meta.json"
        meta = {"name": name.strip()}
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f)

    def delete_run(self, run_id: str) -> None:
        out_dir = self.cfg.runs_dir / run_id
        if out_dir.exists():
            shutil.rmtree(out_dir)
        self._status.pop(run_id, None)
        self._results.pop(run_id, None)

    def _worker(self, run_id: str, prompt: str, max_new_tokens: Optional[int], out_dir: Path) -> None:
        # Resolve model path
        resolved_model_path = self.cfg.model_path
        if resolved_model_path and not os.path.isabs(resolved_model_path):
            # Resolve relative to the transformer dir's parent (repo root)
            resolved_model_path = str((self.cfg.transformer_dir.parent / resolved_model_path).resolve())
        if resolved_model_path and not os.path.isdir(resolved_model_path):
            self._status[run_id] = {**self._status.get(run_id, {}), "done": True, "type": "error", "error": f"Model directory not found: `{resolved_model_path}`.\nSet VIZ_MODEL_PATH to an absolute path."}
            return

        cmd = [self.cfg.python_executable, str(self.cfg.script_path)]
        cmd += ["--prompt", prompt]
        if resolved_model_path:
            cmd += ["--model-path", resolved_model_path]
        if isinstance(max_new_tokens, int):
            cmd += ["--max-new-tokens", str(max_new_tokens)]
        cmd += ["--out-dir", str(out_dir)]

        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env.setdefault("PYTHONUTF8", "1")

        log_path = out_dir / "run.log"
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.cfg.transformer_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=False,  # read raw bytes; we'll decode safely
            env=env,
        )

        try:
            if proc.stdout is None:
                raise RuntimeError("no stdout from process")
            tail: list[str] = []
            with open(log_path, "ab") as logf:
                for raw in iter(proc.stdout.readline, b""):
                    try:
                        logf.write(raw)
                    except Exception:
                        pass
                    line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                    if len(tail) > 200:
                        tail.pop(0)
                    tail.append(line)
                    if line.startswith("PROGRESS "):
                        try:
                            payload = jsonlib.loads(line[len("PROGRESS "):])
                            self._status[run_id] = {**self._status.get(run_id, {}), **payload, "run_id": run_id, "type": "status"}
                        except Exception:
                            # Ignore malformed progress lines
                            pass
                    else:
                        # Heartbeat with last non-progress line as message
                        cur = self._status.get(run_id, {})
                        # Only update if message changes to avoid flooding
                        if cur.get("message") != line:
                            self._status[run_id] = {**cur, "message": line, "run_id": run_id, "type": cur.get("type", "status")}
            rc = proc.wait()
        except Exception as e:
            rc = -1
            self._status[run_id] = {**self._status.get(run_id, {}), "done": True, "error": str(e), "type": "error", "log_url": f"/runs/{run_id}/run.log"}

        if rc != 0:
            # Attempt to capture any final output already consumed
            tail_msg = "\n".join(tail[-50:]) if 'tail' in locals() else ""
            msg = f"process exited with {rc}"
            if tail_msg:
                msg += f"\n--- tail ---\n{tail_msg}"
            self._status[run_id] = {**self._status.get(run_id, {}), "done": True, "error": msg, "type": "error", "log_url": f"/runs/{run_id}/run.log"}
            return

        # Build result JSON
        json_path = out_dir / "transformer_viz_data.json"
        if not json_path.exists():
            self._status[run_id] = {**self._status.get(run_id, {}), "done": True, "error": "transformer_viz_data.json not produced", "type": "error"}
            return

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        images = sorted([p.name for p in out_dir.glob("*.png")])
        # Provide both /api/runs and /runs; frontend generally uses /api/runs via dev proxy
        image_urls = [f"/api/runs/{run_id}/{name}" for name in images]
        data.setdefault("_run", {"id": run_id, "images": image_urls})
        self._results[run_id] = data
        final_pct = max(int(self._status.get(run_id, {}).get("pct", 0)), 100)
        self._status[run_id] = {**self._status.get(run_id, {}), "done": True, "pct": final_pct, "type": "status", "log_url": f"/api/runs/{run_id}/run.log"}

    def run_viz(self, prompt: str, max_new_tokens: Optional[int] = None) -> Dict[str, Any]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        run_id = uuid.uuid4().hex[:8]
        out_dir = self.cfg.runs_dir / run_id
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [self.cfg.python_executable, str(self.cfg.script_path)]
        cmd += ["--prompt", prompt]
        if self.cfg.model_path:
            cmd += ["--model-path", self.cfg.model_path]
        if isinstance(max_new_tokens, int):
            cmd += ["--max-new-tokens", str(max_new_tokens)]
        cmd += ["--out-dir", str(out_dir)]

        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env.setdefault("PYTHONUTF8", "1")

        proc = subprocess.run(
            cmd,
            cwd=str(self.cfg.transformer_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            timeout=self.cfg.timeout_sec,
        )

        if proc.returncode != 0:
            tail = "\n".join(proc.stdout.splitlines()[-50:])
            raise RuntimeError(f"visualizer failed with code {proc.returncode}\n{tail}")

        json_path = out_dir / "transformer_viz_data.json"
        if not json_path.exists():
            raise FileNotFoundError("transformer_viz_data.json not produced")

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Collect generated images
        images = sorted([p.name for p in out_dir.glob("*.png")])
        image_urls = [f"/runs/{run_id}/{name}" for name in images]
        data.setdefault("_run", {"id": run_id, "images": image_urls})
        return data

    @staticmethod
    def build_default() -> "TransformerVizService":
        """Build a service using repo-relative paths and env for model path.
        Looks for env vars VIZ_MODEL_PATH or MODEL_PATH (in that order)."""
        here = Path(__file__).resolve()
        parent = here.parents[1]
        grandparent = here.parents[2]

        # If server lives under Transformer Visualizations/backend
        if (parent / "transformer_viz.py").exists():
            transformer_dir = parent
            repo_root = grandparent
        else:
            repo_root = parent
            cand = repo_root / "Transformer Visualizations"
            transformer_dir = cand if (cand / "transformer_viz.py").exists() else repo_root

        script_path = "backend\\transformer_viz.py"
        runs_dir = repo_root / "runs"
        python_exec = sys.executable
        model_path = os.environ.get("MODEL_PATH")
        cfg = VizServiceConfig(
            transformer_dir=transformer_dir,
            script_path=script_path,
            runs_dir=runs_dir,
            python_executable=python_exec,
            model_path=model_path,
        )
        return TransformerVizService(cfg)
