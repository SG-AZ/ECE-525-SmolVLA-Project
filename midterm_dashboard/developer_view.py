"""technical reference for dashboard measurements and commands."""

from typing import Any

from .learn import PAGE_CSS, navigation


def build_developer_view() -> Any:
    import gradio as gr

    with gr.Blocks(title="Developer View", css=PAGE_CSS) as page:
        gr.HTML(navigation("Developer"))
        gr.Markdown(
            """
# Developer View

Trace the dashboard results to the code.

| What you see | How it is produced | Source |
|---|---|---|
| **Inference round trip** | The PC1 timer starts immediately before `client.infer(request)` and stops when it returns. Simulator capture, connection setup, and video encoding are outside that interval. | [Inference handler](https://github.com/SG-AZ/ECE-525-SmolVLA-Project/blob/main/midterm_dashboard/backend.py) |
| **Server policy duration** | The inference server reports its policy time in seconds. The dashboard converts it to milliseconds. For rollouts, the table averages the available chunk timings. | [Comparison results](https://github.com/SG-AZ/ECE-525-SmolVLA-Project/blob/main/midterm_dashboard/explainer.py) |
| **Predicted and executed actions** | The returned chunk has one row per predicted step and seven values per row. LIBERO applies rows in order and can stop early on success, termination, or truncation. | [Simulator step loop](https://github.com/SG-AZ/ECE-525-SmolVLA-Project/blob/main/midterm_dashboard/backend.py) |
| **Selective INT8** | The launcher stores selected action-expert MLP weights as INT8 codes with per-output scales. It decodes them for floating-point matrix multiplication. | [Quantization launcher](https://github.com/SG-AZ/ECE-525-SmolVLA-Project/blob/main/midterm_dashboard/quantized_server.py) |
"""
        )
    return page
