# Live measurements

Collected December 10, 2026 from PC1 through the dashboard backend and the
existing SSH tunnels. The screenshots show the running dashboard.

- **Latency** uses LIBERO-Object task 0, reset seed 42, three discarded warm-up
  requests, and 20 timed requests per reachable profile. The PC1 timer covers
  the inference request and completed response. Explicitly CUDA-synchronized
  server policy time requires the instrumented benchmark server. Missing
  measurements have a status and reason in the JSON.
- **Rollouts** use one episode per profile on each LIBERO-Object task (IDs
  0-9), with reset seed 42 and a six-chunk cap.
- **Action fidelity** compares the canonical predictions from a shared initial
  observation. SmolVLA samples its actions, so the observed differences may
  include sampling variation as well as quantization effects.
- **Memory and power** require telemetry from the target devices. The reported
  selected-layer weight-storage bytes describe conversion evidence. The launcher
  converts in memory and creates no separate quantized checkpoint file.

## Task comparison

The table shows executed simulator steps. All tasks ask the robot to place
the named object in the basket. Each cell uses one episode from one
initial state. Repeated trials would be needed to estimate success rates.

| Task ID | Object | Jetson reference | Jetson INT8 | PC2 reference | PC2 INT8 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Alphabet soup | 126 | 126 | 126 | 127 |
| 1 | Cream cheese | 117 | 119 | 120 | 122 |
| 2 | Salad dressing | 115 | 115 | 111 | 115 |
| 3 | BBQ sauce | 126 | 126 | 129 | 127 |
| 4 | Ketchup | 138 | 138 | 139 | 138 |
| 5 | Tomato sauce | 122 | 122 | 124 | 123 |
| 6 | Butter | 147 | 145 | 147 | 147 |
| 7 | Milk | 128 | 127 | 126 | 127 |
| 8 | Chocolate pudding | 142 | 142 | 142 | 144 |
| 9 | Orange juice | 300 (unsuccessful) | 300 (unsuccessful) | 300 (unsuccessful) | 129 |
| | **Successful episodes** | **9/10** | **9/10** | **9/10** | **10/10** |

Orange juice was the only task with an unsuccessful episode. PC2 INT8
completed it in 129 steps. The other profiles reached the six-chunk cap
without LIBERO reporting success.

The [rollout data](success.json) includes the returned chunk lengths.
The [action fidelity data](fidelity.json) gives seven channel differences
for the reference and INT8 predictions on each device and task.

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
