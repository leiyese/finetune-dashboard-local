from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DatasetOption(BaseModel):
    name: str
    path: str


class StartRunRequest(BaseModel):
    dataset_name: str = Field(min_length=1)
    model_name: str = Field(default="mlx-tune-mock-model", min_length=1)


class MetricPoint(BaseModel):
    timestamp: str
    value: float
    step: int | None = None


class LogEntry(BaseModel):
    timestamp: str
    level: Literal["info", "warning", "error"] = "info"
    message: str


class MetricsSeries(BaseModel):
    loss: list[MetricPoint] = Field(default_factory=list)
    grad_norm: list[MetricPoint] = Field(default_factory=list)
    ram_percent: list[MetricPoint] = Field(default_factory=list)
    unified_memory_percent: list[MetricPoint] = Field(default_factory=list)
    gpu_util_percent: list[MetricPoint] = Field(default_factory=list)


class RunSummary(BaseModel):
    id: int
    model_name: str
    dataset_name: str
    status: str
    final_loss: float | None = None
    duration_seconds: float | None = None
    start_time: str
    end_time: str | None = None
    created_at: str


class RunDetail(BaseModel):
    id: int
    model_name: str
    dataset_name: str
    status: str
    start_time: str
    end_time: str | None = None
    duration_seconds: float | None = None
    final_loss: float | None = None
    metrics: MetricsSeries = Field(default_factory=MetricsSeries)
    logs: list[LogEntry] = Field(default_factory=list)


class CurrentRunResponse(BaseModel):
    is_active: bool
    stop_supported: bool = True
    run: RunDetail | None = None
    message: str | None = None
