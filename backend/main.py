from __future__ import annotations

import asyncio
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.config import get_settings
from app.database import get_run_detail, init_db, list_runs
from app.run_manager import RunManager
from app.schemas import (
    CurrentRunResponse,
    DatasetOption,
    RunDetail,
    RunSummary,
    StartRunRequest,
)

settings = get_settings()
init_db(settings.db_path)
run_manager = RunManager(settings)

app = FastAPI(
    title="Local Fine-tune Dashboard API",
    version="0.1.0",
    description="FastAPI backend for local LLM fine-tune orchestration, streaming, and history.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/datasets", response_model=list[DatasetOption])
def get_datasets() -> list[DatasetOption]:
    dataset_dir = settings.dataset_dir
    return [
        DatasetOption(name=name, path=str(dataset_dir / name))
        for name in run_manager.list_datasets()
    ]


@app.get("/api/run/current", response_model=CurrentRunResponse)
def get_current_run() -> CurrentRunResponse:
    payload = run_manager.get_current_payload()
    return CurrentRunResponse.model_validate(payload)


@app.post("/api/run/start", response_model=CurrentRunResponse)
def start_run(request: StartRunRequest) -> CurrentRunResponse:
    try:
        payload = run_manager.start_run(
            dataset_name=request.dataset_name,
            model_name=request.model_name,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return CurrentRunResponse.model_validate(payload)


@app.post("/api/run/stop", response_model=CurrentRunResponse)
def stop_run() -> CurrentRunResponse:
    try:
        payload = run_manager.stop_run()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return CurrentRunResponse.model_validate(payload)


@app.get("/api/run/stream", response_class=EventSourceResponse)
async def stream_run_events(request: Request) -> EventSourceResponse:
    async def event_generator():
        cursor = 0
        while True:
            if await request.is_disconnected():
                break

            events = run_manager.get_events_after(cursor)
            if events:
                for stream_event in events:
                    cursor = stream_event.id
                    yield ServerSentEvent(
                        id=str(stream_event.id),
                        event=stream_event.event,
                        data=stream_event.data,
                    )
            else:
                await asyncio.sleep(0.2)

    return EventSourceResponse(event_generator())


@app.get("/api/runs", response_model=list[RunSummary])
def get_runs(limit: int = Query(default=200, ge=1, le=1000)) -> list[RunSummary]:
    rows = list_runs(settings.db_path, limit=limit)
    return [RunSummary.model_validate(row) for row in rows]


@app.get("/api/runs/{run_id}", response_model=RunDetail)
def get_run(run_id: int) -> RunDetail:
    detail = get_run_detail(settings.db_path, run_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found.")
    return RunDetail.model_validate(detail)
