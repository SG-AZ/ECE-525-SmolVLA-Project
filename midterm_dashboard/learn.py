"""beginner lessons and navigation for the smolvla toolkit."""

from __future__ import annotations

from functools import partial
from typing import Any

PAGE_CSS = """
footer { display: none !important; }
html { scrollbar-gutter: stable; }
.gradio-container {
    width: calc(100% - 48px) !important;
    max-width: 1320px !important;
    margin: 0 auto !important;
    padding: 24px 32px 48px !important;
    box-sizing: border-box !important;
}
@media (max-width: 760px) {
    .gradio-container {
        width: calc(100% - 24px) !important;
        padding: 16px 12px 32px !important;
    }
}
"""


def navigation(active: str) -> str:
    pages = (
        ("Beginner", "Learn", "/"),
        ("Intermediate", "Run a Task", "/dashboard/"),
        ("Advanced", "Model Explorer", "/how-smolvla-works/"),
        ("Developer", "Developer View", "/developer/"),
    )
    links = []
    for level, label, url in pages:
        current = ' aria-current="page"' if level == active else ""
        links.append(f'<a href="{url}"{current}>{label}</a>')
    return (
        """<style>
        .toolkit-nav {display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between;
          gap:8px 20px; padding:8px 0 12px; border-bottom:1px solid var(--border-color-primary);}
        .toolkit-brand {font-size:1rem; font-weight:750; color:var(--body-text-color);}
        .toolkit-links {display:flex; flex-wrap:wrap; gap:4px; padding:4px; border-radius:12px;
          background:var(--background-fill-secondary);}
        .toolkit-links a {display:block; padding:9px 13px; border-radius:8px; font-size:.9rem;
          font-weight:600; color:var(--body-text-color) !important; text-decoration:none !important;}
        .toolkit-links a:hover {background:var(--background-fill-primary);}
        .toolkit-links a[aria-current="page"] {background:var(--button-primary-background-fill);
          color:var(--button-primary-text-color) !important;}
        </style>
        <nav class="toolkit-nav" aria-label="Toolkit navigation">
        <span class="toolkit-brand">SmolVLA Toolkit</span><div class="toolkit-links">"""
        + "".join(links)
        + "</div></nav>"
    )


def chunk_graph(steps: int) -> str:
    steps = int(steps)
    seconds = steps / 20
    return (
        f'<div role="img" aria-label="{steps} of 50 actions executed" style="padding:16px 0">'
        f'<progress value="{steps}" max="50" style="width:100%;height:24px"></progress>'
        f"<p><strong>{steps} executed</strong> · {50 - steps} unused · {seconds:.2f} s of simulated control</p>"
        "</div>"
    )


def workspace_plot(steps: int) -> str:
    steps = int(steps)
    # the first segment reaches the can and the second carries it to the basket.
    start, pickup, basket = (68, 158), (238, 95), (516, 127)
    path = []
    for step in range(51):
        a, b, fraction = (start, pickup, step / 20) if step <= 20 else (pickup, basket, (step - 20) / 30)
        path.append(
            tuple(
                start_axis + (end_axis - start_axis) * fraction
                for start_axis, end_axis in zip(a, b, strict=True)
            )
        )

    def coordinates(points: list[tuple[float, ...]]) -> str:
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)

    x, y = path[steps]
    can_x, can_y = pickup if steps < 20 else (x, y)
    finger_gap = 12 if 20 <= steps < 50 else 19
    status = (
        "Reaching for the can" if steps < 20 else "Carrying the can" if steps < 50 else "Can at the basket"
    )
    return (
        f'<svg viewBox="0 0 600 215" style="width:100%;max-height:340px;background:#172033;border-radius:12px" '
        f'role="img" aria-label="{status}. {steps} steps executed.">'
        '<text x="24" y="31" fill="#e2e8f0" font-size="17">Illustrative workspace · top view</text>'
        '<g transform="translate(516 127)">'
        '<path d="M-20 -22 Q0 -52 20 -22" fill="none" stroke="#e7bb83" stroke-width="4"/>'
        '<path d="M-33 -23 H33 L25 25 H-25 Z" fill="#603c27" stroke="#e7bb83" stroke-width="3"/>'
        '<path d="M-30 -10 H30 M-28 2 H28 M-26 14 H26 M-15 -10 L-11 24 M0 -10 V24 M15 -10 L11 24" '
        'fill="none" stroke="#bd8b59" stroke-width="2"/>'
        '<path d="M-34 -23 H34" stroke="#ffdbad" stroke-width="5" stroke-linecap="round"/></g>'
        '<text x="516" y="179" text-anchor="middle" fill="#e2e8f0" font-size="16">Basket</text>'
        '<text x="238" y="68" text-anchor="middle" fill="#e2e8f0" font-size="16">Pickup point</text>'
        f'<polyline points="{coordinates(path)}" fill="none" stroke="#94a3b8" stroke-width="3" stroke-dasharray="7 6"/>'
        f'<polyline points="{coordinates(path[: steps + 1])}" fill="none" stroke="#67e8f9" stroke-width="5"/>'
        f'<g transform="translate({can_x} {can_y})">'
        '<rect x="-8" y="-9" width="16" height="20" rx="3" fill="#be3a25" stroke="#fecaca"/>'
        '<path d="M-7 -2 H7 V5 H-7 Z" fill="#ffd992"/>'
        '<ellipse cy="-9" rx="8" ry="3" fill="#e2e8f0" stroke="#94a3b8"/>'
        '<path d="M-2 -9 H2" stroke="#64748b" stroke-width="1.5" stroke-linecap="round"/></g>'
        f'<g transform="translate({x} {y})">'
        '<rect x="-7" y="-34" width="14" height="11" rx="4" fill="#64748b"/>'
        f'<path d="M{-finger_gap} -20 H{finger_gap} M{-finger_gap} -20 V9 H{-finger_gap + 4} '
        f'M{finger_gap} -20 V9 H{finger_gap - 4}" fill="none" stroke="#67e8f9" '
        'stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>'
        '<rect x="-10" y="-25" width="20" height="10" rx="4" fill="#155e75" stroke="#a5f3fc"/></g>'
        f"</svg><p><strong>{status}</strong> · {steps} executed · {50 - steps} remaining</p>"
        "<p>Solid line: executed path. Dashed line: remaining prediction. "
        "The gripper fingers close at pickup and open at the basket.</p>"
    )


def precision_graph(bits: str) -> str:
    widths = {"BF16": 16, "INT8": 8, "INT4": 4}
    selected = widths[bits]
    rows = []
    for label, width in widths.items():
        color = "var(--primary-500)" if label == bits else "var(--neutral-400)"
        rows.append(
            f"<p><strong>{label}</strong> · {width} bits per weight</p>"
            f'<div style="height:14px;width:{width / 16:.0%};background:{color};border-radius:4px"></div>'
        )
    return (
        f'<div role="img" aria-label="{bits} uses {selected} bits per weight versus 16 for BF16">'
        + "".join(rows)
        + f"<p><strong>{bits}</strong> uses {selected / 16:.0%} of the BF16 weight storage in this example.</p></div>"
    )


LESSON_FIGURES = {
    "Vision gives the robot two perspectives": (
        ("External camera", "Workspace: can, basket, and arm"),
        ("Wrist camera", "Close-up: fingers and grasp area"),
        ("Vision encoder", "Two RGB arrays → image representations"),
    ),
    "Language specifies the goal": (
        ("Instruction", "Place the soup can in the basket"),
        ("Tokenizer", "Text → token IDs"),
        ("Embedding", "Each ID → a learned vector"),
    ),
    "Robot state locates the arm": (
        ("3 position values", "End-effector X, Y, Z"),
        ("3 orientation values", "Axis-angle components"),
        ("2 joint values", "One reading per finger"),
    ),
    "SmolVLM builds context": (
        ("Input representations", "Image vectors + text vectors + projected state"),
        ("Transformer layers", "Attention exchanges information across positions"),
        ("Context", "Conditions the action expert"),
    ),
    "Why SmolVLA uses a compact backbone": (
        ("Visual sequence", "Limit the number of image tokens"),
        ("Backbone", "Use an early portion of the pretrained layers"),
        ("Action expert", "Generate motion from the resulting context"),
    ),
    "The action expert refines a trajectory": (
        ("Start", "Noisy candidate action sequence"),
        ("Refine", "Update the sequence using context"),
        ("Return", "A chunk of seven-value action rows"),
    ),
    "LIBERO executes the chunk and observes again": (
        ("Predict a chunk", "Example: 50 action rows"),
        ("Execute one row at a time", "50 ms of simulated time per step"),
        ("Observe again", "Use the changed scene for the next prediction"),
    ),
    "Why control rate and inference latency differ": (
        ("PC1 → server → PC1", "One measured inference round trip"),
        ("LIBERO", "50 actions cover 2.5 s of simulated motion"),
    ),
    "What changes when the robot gets more feedback?": (
        ("Object slips", "The original grasp no longer holds"),
        ("Fresh observation", "Cameras can reveal the new object position"),
        ("New prediction", "The same model can propose another grasp"),
    ),
    "Why hardware and precision matter": (
        ("Stored weights", "Precision affects bytes per weight"),
        ("Runtime memory", "Weights + activations + temporary buffers"),
        ("Measured outcomes", "Compare latency and LIBERO success separately"),
    ),
}


def build_home(css: str) -> Any:
    import gradio as gr

    from .app import action_chart
    from .explainer import CSS, FLOW_CSS, STAGE_CLICK_JS, STAGES, architecture, explanation

    stages = {
        "Observe": "Two cameras show the scene and wrist view. Eight state values describe the arm pose "
        "and finger positions. Task text describes the goal.",
        "Predict": "SmolVLA encodes the observation and predicts a sequence of seven-value actions. "
        "Each action commands translation, rotation, and the gripper.",
        "Execute": "LIBERO applies actions at 20 Hz. If the episode ends early, remaining predictions "
        "go unused. Otherwise the next inference can use the changed scene.",
    }
    lesson_css = """
    #vla-flow fieldset > div {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;}
    #vla-flow label {min-height:64px;justify-content:center;}
    """
    example = {"live": False, "task": "Pick up the alphabet soup and place it in the basket", "state": None}
    with gr.Blocks(
        title="SmolVLA Learning Toolkit", css=css + CSS + FLOW_CSS + lesson_css, js=STAGE_CLICK_JS
    ) as page:
        gr.HTML(navigation("Beginner"))
        gr.Markdown(
            "# How SmolVLA works\n"
            "## What is a vision-language-action model?\n"
            "A VLA uses **vision** to see the scene, **language** to understand the goal, and "
            "robot state to tell where the arm and fingers are. It predicts **actions** that a "
            "controller can execute. For a task like putting alphabet soup in a basket, it needs "
            "to locate the can and basket, reach the can, grasp it, and move it to the basket."
            "\n\nA **vision-language model (VLM)** could describe the can and basket in a picture. "
            "A **vision-language-action model (VLA)** adds an action interface. In SmolVLA, "
            "that interface produces numerical commands the robot controller can use."
        )
        gr.Markdown(
            "## Explore the architecture\n"
            "Select a stage in the diagram to see how SmolVLA turns an observation into robot commands."
        )
        diagram = gr.HTML(architecture(example))
        detail = gr.HTML(explanation(example, "Overview"), elem_id="architecture-detail")

        def inspect(stage_name: str) -> tuple[str, str]:
            return architecture(example, stage_name), explanation(example, stage_name)

        for index, stage_name in enumerate(STAGES):
            trigger = gr.Button(
                stage_name, elem_id=f"architecture-stage-{index}", elem_classes="architecture-event"
            )
            trigger.click(
                partial(inspect, stage_name),
                outputs=[diagram, detail],
                api_name=f"stage_{stage_name.lower().replace(' ', '_')}",
            )

        gr.Markdown(
            "## Watch a prediction become motion\n"
            "Drag the slider from the first observation to the basket. Stop at step 26 and look "
            "at where the can is now. A new inference at that point would start from this changed "
            "scene. This is a simplified example path."
        )
        progress = gr.Slider(0, 50, value=0, step=1, label="Executed action steps")
        workspace = gr.HTML(workspace_plot(0))
        progress.change(workspace_plot, progress, workspace, api_name="lesson_workspace")

        gr.Markdown("## Follow one prediction\nWalk through the simulator loop using an example.")
        stage = gr.Radio(
            [
                ("Observe · Inputs", "Observe"),
                ("Predict · SmolVLA", "Predict"),
                ("Execute · LIBERO", "Execute"),
            ],
            value="Observe",
            label="VLA loop",
            elem_id="vla-flow",
        )
        with gr.Group(visible=True) as observation:
            gr.Markdown(
                "### Observe\n"
                + stages["Observe"]
                + "\n\n**Example task:** Pick up the alphabet soup and place it in the basket."
                + "\n\nThe external camera helps locate objects. The wrist camera gives a close-up "
                "near the gripper. The state describes position, orientation, and two finger joints."
            )
        with gr.Group(visible=False) as prediction:
            gr.Markdown(
                "### Predict\n"
                + stages["Predict"]
                + "\n\n**SmolVLM backbone:** An encoder turns images into numerical representations. "
                "The instruction is tokenized, and the robot state is projected into the model's "
                "representation space. The backbone processes this combined context."
                "\n\n**Action expert:** A smaller network uses the context to refine a noisy candidate "
                "trajectory over several flow-matching steps. The result is a sequence of commands."
                + "\n\n**Example output:** 50 rows × 7 commands. One row is issued per simulator step."
            )
        with gr.Group(visible=False) as execution:
            gr.Markdown(
                "### Execute\n"
                + stages["Execute"]
                + "\n\nEach row contains three translation commands, three rotation components, "
                "and one gripper command. Two fingers can be measured separately while sharing one command."
                "\n\nMove the slider to see how much of a 50-action prediction gets used. At 20 Hz, "
                "all 50 commands cover 2.5 seconds. After motion changes the scene, a fresh observation "
                "lets the policy adjust its next prediction."
            )
            steps = gr.Slider(0, 50, value=26, step=1, label="Executed actions in the example")
            chunk = gr.HTML(chunk_graph(26))
            steps.change(chunk_graph, steps, chunk, api_name="lesson_chunk")

        def select_stage(value: str) -> tuple[Any, ...]:
            return tuple(gr.update(visible=value == name) for name in stages)

        stage.change(select_stage, stage, [observation, prediction, execution], api_name="lesson_stage")

        gr.Markdown(
            "## Build one robot command\n"
            "Change how the arm moves and what the gripper does. The chart shows one illustrative "
            "action in controller units. A full inference chunk contains a sequence of these rows."
        )
        with gr.Row():
            translation = gr.Slider(-1, 1, value=0.4, step=0.05, label="X translation command")
            rotation = gr.Slider(-1, 1, value=0, step=0.05, label="Z rotation-vector command")
            grip = gr.Radio([("Open", -1), ("Hold", 0), ("Close", 1)], value=0, label="Gripper")

        def example_action(dx: float, rz: float, gripper: int) -> str:
            return action_chart([dx, 0, 0, 0, 0, rz, gripper])

        command_chart = gr.HTML(example_action(0.4, 0, 0))
        gr.on(
            [translation.change, rotation.change, grip.change],
            example_action,
            [translation, rotation, grip],
            command_chart,
            api_name="lesson_action",
        )

        gr.Markdown(
            "## What does quantization change?\n"
            "Weight quantization stores approximate weights using fewer bits. Compare the ideal "
            "storage for the same number of weights. Real model sizes also depend on scales, "
            "metadata, and layers kept at higher precision. Speed and task success need measured runs."
            "\n\n**Weight-only quantization** compresses stored weights while activations can stay "
            "in floating point. **Weight-and-activation quantization** also reduces the precision of "
            "values computed during inference. Hardware and runtime support determine what can run efficiently."
        )
        bits = gr.Radio(["BF16", "INT8", "INT4"], value="BF16", label="Weight format in the example")
        weights = gr.HTML(precision_graph("BF16"))
        bits.change(precision_graph, bits, weights, api_name="lesson_precision")
        gr.Markdown(
            "### Try quantizing one weight\n"
            "This example maps weights in −1 to +1 to a symmetric integer grid. "
            "Choose the bit width above and move the weight slider. The rounding error "
            "is the difference between the decoded value and the original."
        )
        weight = gr.Slider(-1, 1, value=0.37, step=0.01, label="Original weight")

        def rounding_example(fmt: str, value: float) -> str:
            if fmt == "BF16":
                return (
                    "Select INT8 or INT4 to inspect the integer grid. BF16 is the floating-point reference."
                )
            bound = {"INT8": 127, "INT4": 7}[fmt]
            code = round(value * bound)
            decoded = code / bound
            original_x = 30 + (value + 1) * 270
            decoded_x = 30 + (decoded + 1) * 270
            ticks = "".join(
                f'<line x1="{30 + i * 540 / (2 * bound):.2f}" y1="55" '
                f'x2="{30 + i * 540 / (2 * bound):.2f}" y2="63" stroke="#94a3b8"/>'
                for i in range(2 * bound + 1)
            )
            return (
                '<svg viewBox="0 0 600 122" style="width:100%;max-height:165px;background:#172033;border-radius:8px" '
                f'role="img" aria-label="{fmt}: original {value:+.5f}, decoded {decoded:+.5f}">'
                '<line x1="30" y1="59" x2="570" y2="59" stroke="#cbd5e1"/>'
                f'{ticks}<path d="M{original_x} 35 L{decoded_x} 83" stroke="#e2e8f0" stroke-dasharray="3 3"/>'
                f'<circle cx="{original_x}" cy="35" r="6" fill="#67e8f9"/>'
                f'<rect x="{decoded_x - 5}" y="78" width="10" height="10" rx="2" fill="#fbbf24"/>'
                '<g fill="#f8fafc" font-size="14" text-anchor="middle">'
                '<text x="30" y="109">−1</text><text x="300" y="109">0</text><text x="570" y="109">+1</text>'
                "</g></svg>"
                f"<p>● Original <strong>{value:+.5f}</strong> · ■ Decoded <strong>{decoded:+.5f}</strong>"
                f" · Integer code {code} · Rounding error <strong>{decoded - value:+.5f}</strong></p>"
                f"<p>The ticks show the {2 * bound + 1} levels in this symmetric teaching example.</p>"
            )

        rounding = gr.HTML(rounding_example("BF16", 0.37))
        gr.on([bits.change, weight.change], rounding_example, [bits, weight], rounding)
        gr.Markdown(
            "The midterm checkpoint stores most weights in BF16. The Jetson and RTX 4090 entries "
            "select hardware. This lesson's INT8 and INT4 examples do not change the deployed model.\n\n"
            "[Try a real LIBERO task](/dashboard/) · "
            "[Compare deployments in Model Explorer](/how-smolvla-works/)"
        )
        lesson = """
## From observation to action, step by step

### Vision gives the robot two perspectives

Imagine the can is visible beside the basket. The external camera shows their relative locations.
The wrist camera shows what is immediately in front of the gripper as it approaches the can.
Each camera sends an RGB array with shape **256 × 256 × 3** in our dashboard. Preprocessing
prepares these images for the vision encoder, which turns image regions into vectors the
model can process alongside its other inputs.

### Language specifies the goal

The scene can contain several objects. “Pick up the alphabet soup and place it in the basket”
specifies which object to move and where it should go. A tokenizer breaks the string into token
IDs. A learned embedding maps each ID to a vector so that the text can be processed by the model.

### Robot state locates the arm

The **eight state values** are three end-effector coordinates, three axis-angle orientation
components, and two finger-joint measurements. The policy normalizes the state and projects it
into its representation space. Two pictures of a similar scene can require different commands
if the arm starts from a different pose.

### SmolVLM builds context

The vision-language backbone processes representations of the scene and instruction, with the
projected robot state as additional context. Transformer attention lets representations draw
information from other positions. A learner can think of this as combining evidence about
the requested object and the visible scene. The architecture diagram is schematic, and the
dashboard receives the final actions from the server.

### Why SmolVLA uses a compact backbone

SmolVLA starts with a pretrained image-and-text model and uses an early portion of its
transformer layers. It also limits the number of visual tokens it processes. Fewer layers
and tokens reduce the computation needed to build context. The separate action expert
then uses that context for robot control. These architecture choices already reduce
compute before any weight quantization is applied.

### The action expert refines a trajectory

The expert starts with a noisy candidate sequence. At each flow-matching integration step,
it estimates how that candidate should change given the observation context. After several
refinements, the sequence represents a short plan for moving the end effector and controlling
the gripper. The refinement steps happen inside **one inference**. The action rows are then
consumed individually by the simulator.

### LIBERO executes the chunk and observes again

Each row carries relative XYZ commands, three rotation-vector components, and a coordinated
gripper command. At 20 Hz, the simulator issues one row every 50 ms of simulated control time.
After the chunk, the robot can observe where it ended up and request another sequence.
If LIBERO reports success or ends an episode early, the rest of the predicted rows go unused.
Try the **Execute** slider above to see this case.

### Why control rate and inference latency differ

The simulator consumes commands at 20 Hz in simulated time. A server can return many commands
in a single request. In this dashboard, the rollout waits for a chunk, executes it, and then
requests another. SmolVLA's research implementation also describes asynchronous inference,
where the next prediction can overlap execution. That overlap is a runtime design choice.

### What changes when the robot gets more feedback?

Try imagining that the can slips after the gripper closes. The next camera observations
could reveal where it landed. A tactile sensor could provide a different signal about
contact or grip. Some systems described as **VLA+** explore additional sensing or ways to
learn from corrections. Our LIBERO example uses cameras and robot state as feedback.
Requesting a new prediction from that feedback leaves the model weights unchanged.

## Why hardware and precision matter

Weight storage affects how much memory the parameters occupy. Peak runtime memory also includes
activations and temporary buffers. Latency depends on which kernels run on the device,
and the dashboard's round-trip timer includes the request and response path. A smaller model
can still take longer if the runtime has to unpack weights or falls back to less efficient kernels.

In a controlled comparison, use the same task, initial state, and execution settings.
Compare the timing alongside the LIBERO outcome. A change in the predicted gripper command,
for example, can affect whether a rollout completes even if the new profile responds faster.

## Further reading

- [Turing Post's overview of VLA architectures and VLA+](https://www.turingpost.com/p/vlaplus)
- [SmolVLA paper](https://arxiv.org/abs/2506.01844)
"""
        for section in lesson.strip().split("\n\n## "):
            if not section.startswith("## "):
                section = "## " + section
            for index, part in enumerate(section.split("\n\n### ")):
                if index:
                    part = "### " + part
                gr.Markdown(part)
                heading = part.splitlines()[0].lstrip("# ")
                if figure := LESSON_FIGURES.get(heading):
                    cards = "".join(
                        '<div style="flex:1 1 180px;padding:12px 14px;border-top:3px solid '
                        f'{color};background:var(--background-fill-secondary);border-radius:6px">'
                        f"<strong>{label}</strong><br>{detail}</div>"
                        for (label, detail), color in zip(
                            figure, ("#38bdf8", "#a78bfa", "#34d399"), strict=False
                        )
                    )
                if heading == "The action expert refines a trajectory":
                    gr.HTML(
                        '<svg viewBox="0 0 540 100" style="width:100%;max-height:145px;background:#172033" '
                        'role="img" aria-label="Illustrative paths become smoother across refinement stages">'
                        '<path d="M15 65 L40 27 L63 68 L86 32 L111 62 L148 31 M194 65 Q228 26 255 51 Q284 69 328 31 '
                        'M374 65 C414 65 451 31 508 31" fill="none" stroke="#67e8f9" stroke-width="3"/>'
                        '<g fill="#f8fafc" font-size="14" text-anchor="middle"><text x="82" y="89">Noisy candidate</text>'
                        '<text x="260" y="89">Intermediate update</text><text x="440" y="89">Final candidate</text>'
                        "</g></svg>"
                    )
                if heading == "LIBERO executes the chunk and observes again":
                    gr.HTML(chunk_graph(26))
                    gr.HTML(
                        '<figure aria-label="Schematic summary" style="display:flex;flex-wrap:wrap;'
                        'gap:10px;margin:0">' + cards + "</figure>"
                    )
    return page
