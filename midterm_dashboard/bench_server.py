"""run a benchmark deployment with server-side cuda timing around policy inference."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import torch

from lerobot.remote_inference import load_deployment
from lerobot.scripts import lerobot_policy_server as server

from .quantized_server import load_quantized_deployment

if TYPE_CHECKING:
    from lerobot.inference.contracts import ActionChunk
    from lerobot.inference.policy_runner import PolicyRunner
    from lerobot.remote_inference import ServerConfig

logger = logging.getLogger(__name__)


def instrument(runner: PolicyRunner, device: torch.device) -> None:
    predict = runner.predict
    predict_action_chunk = runner.policy.predict_action_chunk

    def predict_with_timing(*args: Any, **kwargs: Any) -> ActionChunk:
        duration = None

        def timed_action_chunk(*args: Any, **kwargs: Any) -> torch.Tensor:
            nonlocal duration
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            actions = predict_action_chunk(*args, **kwargs)
            torch.cuda.synchronize(device)
            duration = time.perf_counter() - started
            return actions

        with patch.object(runner.policy, "predict_action_chunk", timed_action_chunk):
            result = predict(*args, **kwargs)
        if duration is None:
            raise RuntimeError("Policy did not call predict_action_chunk.")
        return replace(
            result,
            server_durations={**result.server_durations, "policy_cuda_synchronized": duration},
        )

    runner.predict = predict_with_timing


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--int8", action="store_true")
    args, remaining = parser.parse_known_args()
    load = load_quantized_deployment if args.int8 else load_deployment

    def timed_deployment(config: ServerConfig) -> tuple[PolicyRunner, str]:
        device = torch.device(config.model.device)
        if device.type != "cuda":
            raise ValueError("CUDA timing requires a CUDA deployment.")
        runner, identity = load(config)
        instrument(runner, device)
        logger.info("Reporting server-side CUDA-synchronized predict_action_chunk timing for %s", device)
        return runner, identity

    with (
        patch.object(sys, "argv", [sys.argv[0], *remaining]),
        patch.object(server, "load_deployment", timed_deployment),
    ):
        server.main()


if __name__ == "__main__":
    main()
