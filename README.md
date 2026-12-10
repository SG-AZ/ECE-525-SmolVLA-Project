# SmolVLA Toolkit

ECE 425/525 Final Project (University of Arizona). Team: Parsa Mirfasihi, Sujan Ghimire.

- **Live deployment:** none. The toolkit drives LIBERO/MuJoCo and a remote SmolVLA policy server over an SSH tunnel to a lab RTX 4090 workstation or Jetson AGX Orin, which cannot be hosted on a free static or serverless platform. Use the one-command local launch below to reproduce it instead.
- **Demo video:** submitted alongside this repository per the course's video deadline (see the project submission for the file).
- **Report:** `P01_FinalProject_Report.pdf` in the project submission (source in `report_source/`).

An interactive Gradio toolkit for watching a vision-language-action model run in closed loop. It runs the LIBERO simulator on one machine and sends real observations to SmolVLA running on either an NVIDIA Jetson AGX Orin or an RTX 4090 workstation, at either the model's native BF16 precision or a selective INT8 weight-only variant of the action expert.

![SmolVLA Toolkit: Learn, Model Explorer, Developer View, and the prediction-to-motion slider](docs/toolkit_overview.png)

The toolkit has four pages, reachable from one navigation bar:

- **Learn** (`/`) — a conceptual walkthrough of the architecture, a prediction-to-motion slider, and a hands-on quantization lesson. No simulator or inference server required.
- **Run a Task** (`/dashboard/`) — the original single-target dashboard: two LIBERO camera views, the 8D robot state and task instruction, the first and last action of each returned 7D action chunk with inference latency, a video per inference chunk, and one combined video for a full rollout.
- **Model Explorer** (`/how-smolvla-works/`) — run any two deployments (different hardware, different precision, or both) against the same task and compare round-trip latency, server policy duration, LIBERO success, and a per-channel mean-absolute action difference.
- **Developer View** (`/developer/`) — traces every number shown on the other three pages back to the exact computation and source file that produced it.

## Requirements

- Linux with a GPU that supports MuJoCo EGL rendering. LIBERO is Linux only.
- Python 3.12 and Conda.
- A SmolVLA policy server for inference. This can be the same machine, another workstation, or a Jetson.

## Install

Clone with the LeRobot submodule, which is pinned to the tested commit:

```bash
git clone --recurse-submodules https://github.com/SG-AZ/ECE-525-SmolVLA-Project.git
cd ECE-525-SmolVLA-Project
```

Create the environment and install LeRobot with the SmolVLA, LIBERO, and remote-inference extras:

```bash
conda create -n smolvla python=3.12 -y
conda activate smolvla
pip install -e "./lerobot[smolvla,libero,remote]"
```

Create the dashboard overlay. It reuses the Conda environment through system site packages:

```bash
python -m venv --system-site-packages midterm_dashboard/.venv
midterm_dashboard/.venv/bin/pip install -r midterm_dashboard/requirements-ui-lock.txt
```

## Check the simulator

This resets LIBERO and captures a real observation. It does not need a policy server:

```bash
MUJOCO_GL=egl midterm_dashboard/.venv/bin/python -m midterm_dashboard.smoke
```

## Start the toolkit

Run from the repository root. One process serves all four pages:

```bash
MUJOCO_GL=egl midterm_dashboard/.venv/bin/python -m midterm_dashboard.app
```

Open:

```text
http://localhost:7860/
```

**Learn** works with no policy server. **Run a Task**'s Single Run/Run Full Task buttons and **Model Explorer**'s comparisons need at least one reachable deployment, and they report a connection error in the status panel if none is available.

The server listens only on `127.0.0.1`. When using VS Code Remote SSH, forward port `7860` as a private port.

If port `7860` is already in use, check whether the dashboard is already running:

```bash
pgrep -af midterm_dashboard.app
ss -ltnp | grep ':7860 '
```

## Use the toolkit

1. On **Learn**, click through the architecture diagram and the quantization lesson before touching real hardware.
2. On **Run a Task**, select a LIBERO task, select **Jetson AGX Orin** or **PC2 RTX 4090** (reference or INT8), click **Start**, then **Single Run & Record** or **Run Full Task & Record**.
3. On **Model Explorer**, pick a task and two deployments (e.g. a device's reference profile vs. its INT8 profile, or the same precision on two devices), set a rollout chunk limit, and click **Run comparison**. Use **Commands by chunk** to replay a specific chunk/step on both runs side by side.
4. On **Developer View**, look up how any reported number is computed.

SmolVLA returns up to 50 actions per request. At the 20 Hz LIBERO control rate, one complete chunk represents up to 2.5 seconds of movement.

## Run on one machine

If the policy server runs on the dashboard machine, no SSH tunnel is needed. Start the server with `configs/libero_server.yaml`, then point the dashboard at it:

```bash
cat > targets.local.json <<'EOF'
{
  "Local GPU": {
    "endpoint": "tcp/127.0.0.1:7447",
    "deployment": "smolvla_libero",
    "semantics": "libero-relative-eef-v1",
    "zenoh_mode": "client"
  }
}
EOF

MUJOCO_GL=egl midterm_dashboard/.venv/bin/python -m midterm_dashboard.app --targets targets.local.json
```

## Jetson server and tunnel

Start the reference server on the Jetson:

```bash
ssh <JETSON_USER>@<JETSON_IP>

source smolvla/smolvla/bin/activate
cd smolvla/lerobot

lerobot-policy-server --config_path=libero_server.yaml
```

Wait for `Policy server ready`, then leave the terminal open.

Start the tunnel from PC1 in another terminal:

```bash
ssh -N \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -L 127.0.0.1:7447:127.0.0.1:7447 \
  <JETSON_USER>@<JETSON_IP>
```

`ssh -N` stays open with no output. That is normal.

Jetson dashboard configuration:

```text
Endpoint:   tcp/127.0.0.1:7447
Deployment: libero_jetson
Semantics:  libero-relative-eef-v1
Zenoh mode: peer
```

## PC2 server and tunnel

On PC2, enter WSL and start the reference server:

```bash
conda activate smolvla
cd ece525-smolvla/lerobot

lerobot-policy-server \
  --config_path=../configs/libero_server.yaml
```

Verify the listener on PC2:

```bash
ss -ltnp | grep ':7447 '
```

Start the tunnel from PC1:

```bash
ssh -N \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -L 127.0.0.1:17447:127.0.0.1:7447 \
  <PC2_USER>@<PC2_IP>
```

PC2 dashboard configuration:

```text
Endpoint:   tcp/127.0.0.1:17447
Deployment: smolvla_libero
Semantics:  libero-relative-eef-v1
Zenoh mode: client
```

If the tunnel reports `Connection refused`, the remote policy server is not reachable at its destination. Check the server terminal and listener before changing the dashboard.

## Selective INT8 deployment

`midterm_dashboard/quantized_server.py` serves the same checkpoint with its action-expert MLP linear weights converted to symmetric per-output-channel INT8 codes (decoded to floating point for every matmul). Launch it exactly like `lerobot-policy-server`, on a separate port from the reference server:

```bash
# Jetson, port 7448 instead of 7447
python -m midterm_dashboard.quantized_server --config_path=libero_server.yaml --port 7448

# PC2 (inside WSL), port 17448 instead of 17447
python -m midterm_dashboard.quantized_server --config_path=../configs/libero_server.yaml --port 17448
```

Tunnel each INT8 port the same way as its reference port (`-L 127.0.0.1:7448:127.0.0.1:7448` for Jetson, `-L 127.0.0.1:17448:127.0.0.1:7448` for PC2). Point the dashboard at both the reference and INT8 profiles for a device using `midterm_dashboard/jetson_targets.example.json` and `midterm_dashboard/pc2_targets.example.json` as templates:

```bash
MUJOCO_GL=egl midterm_dashboard/.venv/bin/python -m midterm_dashboard.app \
  --targets midterm_dashboard/jetson_targets.example.json
```

A successful INT8 inference reports an `artifact_identity` of the form `sha256:<hash of checkpoint identity + method>`; the same hash on both devices confirms both launchers applied the documented conversion to the same checkpoint.

## Benchmarks and results

- `midterm_dashboard/bench_latency.py` — repeatable client-side round-trip latency benchmark (fixed task, discarded warm-up chunks, median/p95 over a fixed trial count) against one or more configured profiles.
- `midterm_dashboard/bench_server.py` — an instrumented server wrapper that adds CUDA-synchronized server-side policy timing; run it on the inference host in place of `lerobot-policy-server`/`quantized_server.py` to capture server-side durations alongside `bench_latency.py`.
- `midterm_dashboard/collect_results.py` — drives paired rollouts across all ten `libero_object` tasks for success/action-fidelity comparison, matching what `Backend.compare()` does interactively in Model Explorer.
- `results/` — committed JSON/Markdown output of the above (latency, memory, fidelity, success, quantization log, roadblocks, user-study status) and the screenshots used in the final report, each with an explicit `"status": "not measured"` entry where a value was not available rather than an estimate.

Run the collectors from the repository root while the desired deployments and tunnels are available:

```bash
MUJOCO_GL=egl midterm_dashboard/.venv/bin/python -m midterm_dashboard.bench_latency \
  --trials 20 --warmup 3 --output results/latency.json
MUJOCO_GL=egl midterm_dashboard/.venv/bin/python -m midterm_dashboard.collect_results
```

## Dependencies

UI dependency versions are recorded in:

```text
midterm_dashboard/requirements.txt
midterm_dashboard/requirements-ui-lock.txt
```

On a machine that already has the `smolvla` Conda environment, do not reinstall CUDA, PyTorch, LeRobot, or LIBERO for the dashboard. Only create the overlay.

## Acknowledgments

This toolkit is built on open-source work we did not create: [LeRobot](https://github.com/huggingface/lerobot) and [SmolVLA](https://huggingface.co/papers/2506.01844) (policy and remote-inference stack), [LIBERO](https://libero-project.github.io/) (benchmark tasks), [MuJoCo](https://mujoco.org/) (physics/rendering), [Zenoh](https://zenoh.io/) (remote-inference transport), and [Gradio](https://www.gradio.app/) (UI framework). The `lerobot/smolvla_libero` checkpoint is a pretrained third-party model; we did not train it. See `report_source/template.bib` for full citations.
