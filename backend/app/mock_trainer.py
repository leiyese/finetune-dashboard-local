from __future__ import annotations

import argparse
import json
import math
import random
import signal
import time
from datetime import UTC, datetime


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mock trainer for dashboard-first UI development.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--steps", type=int, default=140)
    parser.add_argument("--step-sleep", type=float, default=0.25)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(time.time())
    stop_requested = False

    def _handle_stop(_sig: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True
        print("[trainer] Received SIGTERM. Gracefully shutting down...", flush=True)

    signal.signal(signal.SIGTERM, _handle_stop)

    print(
        f"[trainer] Starting mock training for model={args.model} dataset={args.dataset}",
        flush=True,
    )
    print("[trainer] Hook note: replace mock trainer command with mlx-tune in start_training().", flush=True)

    final_loss = None
    for step in range(1, args.steps + 1):
        if stop_requested:
            print(f"[trainer] Stop requested at step {step}.", flush=True)
            break

        trend = math.exp(-step / 90.0)
        loss = max(0.048, 1.95 * trend + random.uniform(-0.03, 0.02))
        grad_norm = max(0.02, 1.25 * math.exp(-step / 120.0) + random.uniform(-0.02, 0.025))
        final_loss = round(loss, 6)

        payload = {
            "step": step,
            "loss": round(loss, 6),
            "grad_norm": round(grad_norm, 6),
            "timestamp": utc_now_iso(),
        }
        print(f"METRIC {json.dumps(payload)}", flush=True)

        if step % 20 == 0:
            print(f"[trainer] checkpoint written at step={step}", flush=True)

        time.sleep(args.step_sleep)

    if stop_requested:
        print("[trainer] Training interrupted by user.", flush=True)
    else:
        print("[trainer] Training completed successfully.", flush=True)

    if final_loss is not None:
        print(f"FINAL_LOSS {final_loss:.6f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
