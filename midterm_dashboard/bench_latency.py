"""measure repeated live libero requests through the dashboard backend."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np

from .backend import Backend, Target

POLICY_REASON = "The deployment did not report server-side CUDA-synchronized policy timing for every trial."


def not_measured(reason: str) -> dict[str, str]:
    return {"status": "not measured", "reason": reason.partition("\n")[0]}


def timing_stats(values: list[float], label: str) -> dict[str, float]:
    return {
        f"median_{label}_ms": float(np.median(values)),
        f"p95_{label}_ms": float(np.percentile(values, 95, method="linear")),
    }


def benchmark(backend: Backend, profile: str, task: int, trials: int, warmup: int) -> dict[str, Any]:
    round_trip: list[float] = []
    policy: list[float] = []
    discarded = 0
    artifact = None
    returned_steps = None
    try:
        reset = backend.dispatch("reset", task, profile)
        if reset["status"].startswith("ERROR"):
            raise RuntimeError(reset["status"])
        for index in range(warmup + trials):
            result = backend.dispatch("infer", task, profile)
            if (
                not result["status"].startswith("LIVE remote inference succeeded:")
                or not result["action_chunks"]
                or result["latency"] is None
            ):
                raise RuntimeError(result["status"])
            step_count = len(result["action_chunks"][0])
            if index == 0:
                artifact = result["artifact"]
                returned_steps = step_count
            elif result["artifact"] != artifact or step_count != returned_steps:
                raise RuntimeError("Deployment artifact or returned chunk length changed during sampling.")
            if index < warmup:
                discarded += 1
                continue
            elapsed = result["latency"]
            if not math.isfinite(elapsed) or elapsed < 0:
                raise RuntimeError("Backend returned an invalid round-trip duration.")
            round_trip.append(elapsed)
            synchronized = result["policy_cuda_synchronized_ms"]
            if synchronized is not None and math.isfinite(synchronized) and synchronized >= 0:
                policy.append(synchronized)
    except Exception as exc:
        unavailable = not_measured(str(exc))
        return {
            **unavailable,
            "trial_count": len(round_trip),
            "warmup_chunks_discarded": discarded,
            **{
                f"{metric}_{kind}_ms": unavailable
                for kind in ("round_trip", "policy")
                for metric in ("median", "p95")
            },
        }
    policy_stats = (
        timing_stats(policy, "policy")
        if len(policy) == trials
        else {f"{key}_policy_ms": not_measured(POLICY_REASON) for key in ("median", "p95")}
    )
    return {
        "status": "measured" if len(policy) == trials else "partially measured",
        "trial_count": len(round_trip),
        "warmup_chunks_discarded": discarded,
        "actions_per_chunk": returned_steps,
        "artifact_identity": artifact,
        **timing_stats(round_trip, "round_trip"),
        **policy_stats,
    }


def main() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, help="JSON profile map accepted by the dashboard")
    parser.add_argument("--profile", action="append", help="profile name, repeat to select several")
    parser.add_argument("--task", type=int, choices=range(10), default=0)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output", type=Path, help="write JSON to this path instead of stdout")
    args = parser.parse_args()
    if args.trials < 1 or args.warmup < 0:
        parser.error("trials must be positive and warmup must be nonnegative")
    targets = None
    if args.targets:
        targets = {name: Target(**fields) for name, fields in json.loads(args.targets.read_text()).items()}
        if not targets:
            parser.error("targets must not be empty")
    backend = Backend(targets)
    try:
        names = args.profile or list(backend.targets)
        for name in names:
            if name not in backend.targets:
                parser.error(f"unknown profile: {name}")
        with redirect_stdout(sys.stderr):
            profiles = {name: benchmark(backend, name, args.task, args.trials, args.warmup) for name in names}
        report = {
            "task_suite": "libero_object",
            "task_id": args.task,
            "requested_trials_per_profile": args.trials,
            "requested_warmup_chunks_per_profile": args.warmup,
            "method": {
                "round_trip": (
                    "Backend client.infer wall-clock interval. The server copies actions to CPU before "
                    "replying. Excludes connection setup and simulator steps."
                ),
                "policy": (
                    "Server predict_action_chunk wall-clock interval with CUDA synchronization before "
                    "starting and stopping the clock, reported by the instrumented bench server."
                ),
                "observation": (
                    "One initial LIBERO observation per profile, reset seed 42 and no simulated actions executed."
                ),
                "p95": "NumPy 95th percentile with linear interpolation.",
            },
            "profiles": profiles,
        }
        content = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(content, encoding="utf-8")
        else:
            print(content, end="")
    finally:
        backend.close()


if __name__ == "__main__":
    main()
