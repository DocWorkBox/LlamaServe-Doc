# LlamaServe-Doc Generate

Starts or reuses the configured `llama-server`, sends a streaming chat-completion request, and returns the generated text plus performance data.

## Important inputs

- **system_prompt / user_prompt**: Chat messages sent to the model.
- **images**: Optional ComfyUI `IMAGE` input. A single image or an entire
  `[B,H,W,C]` batch is sent to the model in batch order. The selected Loader
  must include a matching `mmproj`.
- **reasoning**: `off` disables Qwen thinking output, `auto` uses the model default, and `on` enables thinking.
- **stop_server_after_generate**:
  - `false`: Keep the server and model loaded for fast repeated generation.
  - `true`: Stop the owned server after success or failure and release its model memory.

ComfyUI interruption is checked while the server starts and while response chunks are being received.
Connected images are written as temporary PNG files inside ComfyUI's managed
media directory and removed after generation, including when generation fails.

## Outputs

- **text**: Generated assistant text.
- **performance_json**: llama.cpp timing data and managed-server state.
