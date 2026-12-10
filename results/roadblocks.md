# Technical roadblocks since the midterm

- SmolVLA reads attention projection dtypes during inference, so selective INT8 conversion was limited to action-expert MLP linear weights.
- The INT8 launcher decodes weights for floating-point matrix multiplication, so its storage reduction does not establish accelerated INT8 computation.
- Starting a second PC2 INT8 server failed because the first instance already occupied port 7448.
- PC2 and Jetson address changes broke SSH until their updated lab addresses were used.
- SSH could listen on PC1 even when the Jetson server was down, producing remote connection refusals and dashboard timeouts.
- The running Jetson reference server continued returning 10-action chunks after its YAML was edited and needed a restart to pick up the new setting.
- A rollout can finish within a predicted chunk, so comparing the last predicted action with the last video frame can compare different moments.
- The rollout inspector originally showed only the latest completed recording, so side-by-side inspection required saving both comparison runs in session state.
- The Learn page had to distinguish illustrative paths and quantization examples from live simulator predictions and measurements.
