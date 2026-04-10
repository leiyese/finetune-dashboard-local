from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _parse_origins(raw_value: str) -> list[str]:
    return [origin.strip() for origin in raw_value.split(",") if origin.strip()]


@dataclass(frozen=True, slots=True)
class Settings:
    base_dir: Path
    dataset_dir: Path
    db_path: Path
    allowed_origins: list[str]
    unified_memory_total_gb_override: float | None
    max_current_points: int
    max_current_logs: int


def get_settings() -> Settings:
    base_dir = Path(__file__).resolve().parents[2]
    dataset_dir = Path(
        os.getenv("DATASET_DIR", str(base_dir / "datasets")),
    ).expanduser()
    db_path = Path(
        os.getenv("DB_PATH", str(base_dir / "backend" / "runs.db")),
    ).expanduser()

    raw_unified_mem = os.getenv("UNIFIED_MEMORY_TOTAL_GB")
    unified_mem_override = float(raw_unified_mem) if raw_unified_mem else None

    return Settings(
        base_dir=base_dir,
        dataset_dir=dataset_dir,
        db_path=db_path,
        allowed_origins=_parse_origins(
            os.getenv(
                "ALLOWED_ORIGINS",
                "http://localhost:3000,http://127.0.0.1:3000",
            ),
        ),
        unified_memory_total_gb_override=unified_mem_override,
        max_current_points=int(os.getenv("MAX_CURRENT_POINTS", "400")),
        max_current_logs=int(os.getenv("MAX_CURRENT_LOGS", "1200")),
    )
