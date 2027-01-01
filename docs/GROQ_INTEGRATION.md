# Groq Integration

## Overview
`GroqProvider` (`backend/app/providers/groq_provider.py`) connects to Groq's OpenAI-compatible inference API (`https://api.groq.com/openai/v1`) using `GROQ_API_KEY`.

## Live-Discovered Models (`GET /openai/v1/models` -> `200 OK`)
Live chat completions were verified `200 OK` on:
- `openai/gpt-oss-20b` (Fast general chat, `315–875 ms` in benchmark)
- `openai/gpt-oss-120b` (Reasoning, `562–625 ms` in benchmark)
- `qwen/qwen3.8-27b` (Coding / ultra-low latency, `220–434 ms` in benchmark)

## Implementation Notes
- Reasoning-capable Groq models (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`) emit internal reasoning tokens before `content`. `GroqProvider` enforces `effective_max = max(max_tokens, 1024)` so final assistant `content` is not truncated to empty.
- Supports both non-streaming (`generate`) and SSE streaming (`stream`).
