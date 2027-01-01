# VoiceMate AI — NVIDIA AI API Integration

- **Base URL**: `https://integrate.api.nvidia.com/v1` (OpenAI-compatible `/v1/chat/completions` & `/v1/models`)
- **Authentication**: `Authorization: Bearer $NVIDIA_API_KEY` (stored strictly in gitignored `.env`)
- **Live Discovered & Verified Models (`nvidia_provider.py`)**:
  - **General / Fast**: `nvidia/nemotron-3.5-lightning-30b-a3b`
  - **Reasoning**: `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`
  - **Coding & Math**: `qwen/qwen4-35b-a3b`
- **Capabilities**: Text chat, multi-turn history, SSE token streaming (`stream: true`), usage metadata, `max_tokens` headroom for reasoning models, and no exposure of hidden `reasoning_content`.
