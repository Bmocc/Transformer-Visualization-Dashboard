Frontend (React + Vite)

Dev server:
- Install deps: `npm install`
- Start: `npm run dev`
- The dev server proxies `/api/*` to `http://localhost:8000/*` (FastAPI), see `vite.config.js`.

Usage:
- Enter a prompt and optional local `model_path`.
- Click Run. The app calls the backend `/run`, receives the JSON, and renders the dashboard.
- Click tokens to switch selection; use controls inside the Main Visualization to change layer/head/mode.

Notes:
- Plotly is loaded from CDN in `index.html`. If you prefer local deps, install `plotly.js-dist-min` and wire it up.
