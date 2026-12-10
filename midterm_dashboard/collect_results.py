"""collect live rollout outcomes and paired action differences."""

import argparse
import json
from pathlib import Path

import numpy as np

from .backend import Backend

CHANNELS = ("ΔX", "ΔY", "ΔZ", "RotVec X", "RotVec Y", "RotVec Z", "Gripper")
TASK_IDS = tuple(range(10))
CHUNK_LIMIT = 6


def unavailable(reason: str) -> dict[str, str]:
    return {"status": "not measured", "reason": reason.splitlines()[0]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", type=int, choices=TASK_IDS, default=TASK_IDS)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    task_ids = tuple(dict.fromkeys(args.tasks))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    fidelity = {"task_ids_requested": task_ids, "devices": {}}
    success = {
        "suite": "libero_object",
        "task_ids_requested": task_ids,
        "reset_seed": 42,
        "chunk_limit": CHUNK_LIMIT,
        "note": "One attempted episode per task and profile. A completed rollout at the chunk limit counts as unsuccessful if LIBERO reports no success.",
        "profiles": {},
    }
    artifacts = {}
    backend = Backend()
    try:
        for task_id in task_ids:
            for device in ("Jetson AGX Orin", "PC2 RTX 4090"):
                models = (device, f"{device} (INT8)")
                entry = fidelity["devices"].setdefault(device, {})
                a, b = backend.compare(task_id, *models, 0)
                for result in (a, b):
                    if "artifact" in result:
                        artifacts[result["deployment"]] = result["artifact"]
                if reason := a.get("error") or b.get("error"):
                    entry[str(task_id)] = unavailable(reason)
                else:
                    left, right = np.asarray(a["actions"]), np.asarray(b["actions"])
                    if left.shape != right.shape:
                        entry[str(task_id)] = unavailable(
                            f"Different returned action shapes: {left.shape} and {right.shape}."
                        )
                    else:
                        errors = np.mean(np.abs(left - right), axis=0)
                        entry[str(task_id)] = {
                            "mean_absolute_action_difference": {
                                label: float(f"{error:.4f}")
                                for label, error in zip(CHANNELS, errors, strict=True)
                            },
                            "steps_per_prediction": len(left),
                        }
                print(f"Fidelity {task_id} {device}: {entry[str(task_id)]}", flush=True)
                (output / "fidelity.json").write_text(
                    json.dumps(fidelity, indent=2, ensure_ascii=False) + "\n"
                )
                for result, model in zip((a, b), models, strict=True):
                    profile = success["profiles"].setdefault(model, {})
                    if "error" in result:
                        profile[str(task_id)] = unavailable(result["error"])
                    else:
                        reset = backend.dispatch("reset", task_id, model)
                        view = (
                            reset
                            if reset["status"].startswith("ERROR")
                            else backend.dispatch("rollout", task_id, model, CHUNK_LIMIT)
                        )
                        recording = (
                            backend.recording_snapshot() if not view["status"].startswith("ERROR") else None
                        )
                        if recording is None:
                            profile[str(task_id)] = unavailable(view["status"])
                        else:
                            profile[str(task_id)] = {
                                "episodes_run": 1,
                                "successes": int(recording["success"]),
                                "executed_steps": sum(chunk["executed"] for chunk in recording["chunks"]),
                                "returned_chunk_lengths": [
                                    len(chunk["actions"]) for chunk in recording["chunks"]
                                ],
                            }
                    print(f"Rollout {task_id} {model}: {profile[str(task_id)]}", flush=True)
                    (output / "success.json").write_text(json.dumps(success, indent=2) + "\n")
    finally:
        backend.close()
    print("Server artifacts:", json.dumps(artifacts), flush=True)


if __name__ == "__main__":
    main()
