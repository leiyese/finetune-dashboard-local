from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import Settings
from .database import (
    create_run,
    insert_log,
    insert_metric,
    update_run_completion,
)
from .monitoring import AppleUnifiedMemoryMonitor, build_gpu_monitor


TRAINING_METRIC_KEYS = ("loss", "grad_norm")
SYSTEM_METRIC_KEYS = ("ram_percent", "unified_memory_percent", "gpu_util_percent")
ALL_METRIC_KEYS = TRAINING_METRIC_KEYS + SYSTEM_METRIC_KEYS


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _as_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def start_training(dataset_path: Path, model_name: str) -> list[str]:
    """Hook function for real mlx-tune integration.

    Replace this command body with your real mlx_lm.lora / mlx-tune invocation.
    """
    return [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("mock_trainer.py")),
        "--dataset",
        str(dataset_path),
        "--model",
        model_name,
    ]


@dataclass(slots=True)
class StreamEvent:
    id: int
    event: str
    data: dict[str, Any]


@dataclass(slots=True)
class RunState:
    run_id: int
    model_name: str
    dataset_name: str
    status: str
    start_time: str
    metrics: dict[str, deque[dict[str, Any]]]
    logs: deque[dict[str, Any]]
    stop_requested: bool = False
    end_time: str | None = None
    duration_seconds: float | None = None
    final_loss: float | None = None


class RunManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self._process: subprocess.Popen[str] | None = None
        self._state: RunState | None = None
        self._event_counter = 0
        self._events: deque[StreamEvent] = deque(maxlen=6000)

        self._memory_monitor = AppleUnifiedMemoryMonitor(
            total_gb_override=settings.unified_memory_total_gb_override,
        )
        self._gpu_monitor = build_gpu_monitor()

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def list_datasets(self) -> list[str]:
        dataset_dir = self.settings.dataset_dir
        dataset_dir.mkdir(parents=True, exist_ok=True)
        allowed_suffixes = {".json", ".jsonl", ".csv", ".txt", ".parquet"}

        datasets = [
            path.name
            for path in dataset_dir.iterdir()
            if path.is_dir() or path.suffix.lower() in allowed_suffixes
        ]
        return sorted(datasets)

    def start_run(self, *, dataset_name: str, model_name: str) -> dict[str, Any]:
        with self._lock:
            if self.is_active:
                raise RuntimeError("A training run is already active.")

            dataset_path = self.settings.dataset_dir / dataset_name
            if not dataset_path.exists():
                raise ValueError(f"Dataset '{dataset_name}' was not found.")

            start_time = utc_now_iso()
            run_id = create_run(
                self.settings.db_path,
                model_name=model_name,
                dataset_name=dataset_name,
                start_time=start_time,
                created_at=start_time,
                status="running",
            )

            state = RunState(
                run_id=run_id,
                model_name=model_name,
                dataset_name=dataset_name,
                status="running",
                start_time=start_time,
                metrics={key: deque(maxlen=self.settings.max_current_points) for key in ALL_METRIC_KEYS},
                logs=deque(maxlen=self.settings.max_current_logs),
            )
            self._state = state

            command = start_training(dataset_path, model_name)
            popen_kwargs: dict[str, Any] = {
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "text": True,
                "bufsize": 1,
            }
            if os.name != "nt":
                popen_kwargs["preexec_fn"] = os.setsid
            process = subprocess.Popen(command, **popen_kwargs)
            self._process = process

            self._append_log(run_id, f"Launched training process PID={process.pid}.")
            self._emit_state_event()

            started_at_perf = time.perf_counter()
            threading.Thread(
                target=self._consume_process_output,
                args=(run_id, process, started_at_perf),
                daemon=True,
            ).start()
            threading.Thread(
                target=self._collect_system_metrics,
                args=(run_id, process),
                daemon=True,
            ).start()

        return self.get_current_payload()

    def stop_run(self) -> dict[str, Any]:
        with self._lock:
            if not self.is_active or self._process is None or self._state is None:
                raise RuntimeError("There is no active run to stop.")

            self._state.stop_requested = True
            self._state.status = "stopping"
            process = self._process
            run_id = self._state.run_id

            if os.name != "nt":
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            else:
                process.terminate()

            self._append_log(run_id, "SIGTERM sent to training process.", level="warning")
            self._emit_state_event()
        return self.get_current_payload()

    def get_current_payload(self) -> dict[str, Any]:
        with self._lock:
            if self._state is None:
                return {
                    "is_active": False,
                    "stop_supported": True,
                    "run": None,
                    "message": "No run has started yet.",
                }
            return {
                "is_active": self.is_active,
                "stop_supported": True,
                "run": self._state_to_dict(self._state),
            }

    def get_events_after(self, event_id: int) -> list[StreamEvent]:
        with self._lock:
            return [event for event in self._events if event.id > event_id]

    def _state_to_dict(self, state: RunState) -> dict[str, Any]:
        return {
            "id": state.run_id,
            "model_name": state.model_name,
            "dataset_name": state.dataset_name,
            "status": state.status,
            "start_time": state.start_time,
            "end_time": state.end_time,
            "duration_seconds": state.duration_seconds,
            "final_loss": state.final_loss,
            "metrics": {key: list(points) for key, points in state.metrics.items()},
            "logs": list(state.logs),
        }

    def _emit_event(self, event_name: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._event_counter += 1
            self._events.append(
                StreamEvent(
                    id=self._event_counter,
                    event=event_name,
                    data=payload,
                ),
            )

    def _emit_state_event(self) -> None:
        self._emit_event("state", self.get_current_payload())

    def _append_log(self, run_id: int, message: str, level: str = "info") -> None:
        timestamp = utc_now_iso()
        log_entry = {"timestamp": timestamp, "level": level, "message": message}

        with self._lock:
            if self._state and self._state.run_id == run_id:
                self._state.logs.append(log_entry)

        insert_log(
            self.settings.db_path,
            run_id=run_id,
            level=level,
            message=message,
            timestamp=timestamp,
        )
        self._emit_event("log", {"run_id": run_id, **log_entry})

    def _append_metric(
        self,
        *,
        run_id: int,
        metric_type: str,
        value: float,
        timestamp: str,
        step: int | None = None,
    ) -> None:
        point = {
            "timestamp": timestamp,
            "value": round(float(value), 6),
            "step": step,
        }
        with self._lock:
            if self._state and self._state.run_id == run_id:
                if metric_type not in self._state.metrics:
                    self._state.metrics[metric_type] = deque(maxlen=self.settings.max_current_points)
                self._state.metrics[metric_type].append(point)
                if metric_type == "loss":
                    self._state.final_loss = point["value"]

        insert_metric(
            self.settings.db_path,
            run_id=run_id,
            metric_type=metric_type,
            value=point["value"],
            step=step,
            timestamp=timestamp,
        )
        event_name = "metric" if metric_type in TRAINING_METRIC_KEYS else "system"
        self._emit_event(
            event_name,
            {"run_id": run_id, "metric_type": metric_type, **point},
        )

    def _consume_process_output(
        self,
        run_id: int,
        process: subprocess.Popen[str],
        started_at_perf: float,
    ) -> None:
        if process.stdout is None:
            return

        for raw_line in process.stdout:
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("METRIC "):
                try:
                    payload = json.loads(line.removeprefix("METRIC ").strip())
                except json.JSONDecodeError:
                    self._append_log(run_id, f"Could not parse metric payload: {line}", level="warning")
                    continue

                timestamp = payload.get("timestamp") or utc_now_iso()
                step = _as_int(payload.get("step"))
                if payload.get("loss") is not None:
                    self._append_metric(
                        run_id=run_id,
                        metric_type="loss",
                        value=float(payload["loss"]),
                        step=step,
                        timestamp=timestamp,
                    )
                if payload.get("grad_norm") is not None:
                    self._append_metric(
                        run_id=run_id,
                        metric_type="grad_norm",
                        value=float(payload["grad_norm"]),
                        step=step,
                        timestamp=timestamp,
                    )
                continue

            if line.startswith("FINAL_LOSS "):
                maybe_loss = line.removeprefix("FINAL_LOSS ").strip()
                try:
                    final_loss = float(maybe_loss)
                except ValueError:
                    self._append_log(run_id, line)
                else:
                    with self._lock:
                        if self._state and self._state.run_id == run_id:
                            self._state.final_loss = final_loss
                    self._append_log(run_id, f"Final loss reported: {final_loss:.6f}")
                continue

            self._append_log(run_id, line)

        exit_code = process.wait()
        end_time = utc_now_iso()
        duration_seconds = round(time.perf_counter() - started_at_perf, 2)

        with self._lock:
            state = self._state if self._state and self._state.run_id == run_id else None
            if state is None:
                return

            if state.stop_requested:
                state.status = "stopped"
            elif exit_code == 0:
                state.status = "completed"
            else:
                state.status = "failed"

            state.end_time = end_time
            state.duration_seconds = duration_seconds
            if state.final_loss is None and state.metrics["loss"]:
                state.final_loss = state.metrics["loss"][-1]["value"]
            final_loss = state.final_loss

            if self._process is process:
                self._process = None

        update_run_completion(
            self.settings.db_path,
            run_id=run_id,
            status=state.status,
            end_time=end_time,
            duration_seconds=duration_seconds,
            final_loss=final_loss,
        )
        self._append_log(run_id, f"Training process exited with code {exit_code}.")
        self._emit_state_event()

    def _collect_system_metrics(self, run_id: int, process: subprocess.Popen[str]) -> None:
        while process.poll() is None:
            timestamp = utc_now_iso()
            memory_sample = self._memory_monitor.sample(process.pid)
            gpu_percent = self._gpu_monitor.sample_utilization_percent()

            self._append_metric(
                run_id=run_id,
                metric_type="ram_percent",
                value=float(memory_sample["ram_percent"]),
                step=None,
                timestamp=timestamp,
            )
            self._append_metric(
                run_id=run_id,
                metric_type="unified_memory_percent",
                value=float(memory_sample["unified_memory_percent"]),
                step=None,
                timestamp=timestamp,
            )
            self._append_metric(
                run_id=run_id,
                metric_type="gpu_util_percent",
                value=float(gpu_percent),
                step=None,
                timestamp=timestamp,
            )
            self._emit_event(
                "system_snapshot",
                {
                    "run_id": run_id,
                    "timestamp": timestamp,
                    **memory_sample,
                    "gpu_util_percent": gpu_percent,
                },
            )
            time.sleep(1.0)
