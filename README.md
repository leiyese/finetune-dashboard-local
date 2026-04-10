# Fine-Tune Dashboard (Local)
Local web dashboard for LLM fine-tuning on macOS Apple Silicon with:
- **Frontend**: Next.js App Router + Tailwind + Recharts
- **Backend**: FastAPI + SSE + subprocess control
- **Persistence**: SQLite run history (metrics + logs)

## Features
- **Current Run tab**
  - Dataset selector + model input
  - Start / Stop controls (Stop sends `SIGTERM` to training process)
  - Live training loss and grad norm charts
  - Live GPU/RAM/Unified Memory utilization (GPU mocked for now)
  - Live streaming logs via SSE
- **History tab**
  - Table of all past runs
  - Click a run to open the same dashboard layout in historical replay mode

## Project structure
- `backend/`
  - `main.py`: FastAPI entrypoint
  - `app/run_manager.py`: current run orchestration + process lifecycle + stream events
  - `app/mock_trainer.py`: mock trainer producing log + metric stdout events
  - `app/database.py`: SQLite schema and queries
  - `app/monitoring.py`: psutil-based memory sampling + GPU mock provider
- `frontend/`
  - `app/`: Next.js App Router
  - `components/dashboard-app.tsx`: dashboard UI + SSE client
- `datasets/`
  - Sample dataset files for dropdown discovery

## Run locally
### 1) Backend
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

### 2) Frontend
```bash
cd frontend
cp .env.local.example .env.local
npm install
npm run dev
```

Open `http://localhost:3000`.

## mlx-tune integration hook
Replace the command built by the `start_training()` function in:
- `backend/app/run_manager.py`

That function is intentionally isolated as the handoff point to your real `mlx_lm.lora` / `mlx-tune` command.
