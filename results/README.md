# Live measurements

Collected December 10, 2026 from PC1 through the dashboard backend and the
existing SSH tunnels. The screenshots show the running dashboard.

- **Latency** uses LIBERO-Object task 0, reset seed 42, three discarded warm-up
  requests, and 20 timed requests per reachable profile. The PC1 timer covers
  the inference request and completed response. Explicitly CUDA-synchronized
  server policy time requires the instrumented benchmark server. Missing
  measurements have a status and reason in the JSON.
- **Rollouts** use one episode per reachable profile on tasks 0, 3, and 6,
  with reset seed 42 and a six-chunk cap. The counts are pilot outcomes.
- **Action fidelity** compares the canonical predictions from a shared initial
  observation. SmolVLA samples its actions, so the observed differences may
  include sampling variation as well as quantization effects.
- **Memory and power** require telemetry from the target devices. The reported
  selected-layer weight-storage bytes describe conversion evidence. The launcher
  converts in memory and creates no separate quantized checkpoint file.

Run the collectors from the repository root while the desired deployments and
tunnels are available:

```bash
MUJOCO_GL=egl midterm_dashboard/.venv/bin/python -m midterm_dashboard.bench_latency \
  --trials 20 --warmup 3 --output results/latency.json
MUJOCO_GL=egl midterm_dashboard/.venv/bin/python -m midterm_dashboard.collect_results
```

For explicit CUDA-synchronized server policy timings, launch the same server
configuration on the inference host with `python -m midterm_dashboard.bench_server
--config_path=...`. Add `--int8` for the selective INT8 deployment. The
measurement wrapper synchronizes CUDA around policy prediction.
