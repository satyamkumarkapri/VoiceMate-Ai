# VoiceMate AI — Intelligent Model Routing

## Auto Mode (`selected_model="auto"`)
1. **Image / Vision**: `gemini-2.5-flash` (verified multimodal).
2. **Web / Identity / Current Info / Deep Research**: Firecrawl v2 + `gemini-3.5-flash-lite` (fallback: `nvidia/nemotron-3.5-lightning-30b-a3b`).
3. **Programming & Technical**: `gemini-2.5-flash` (fallback: `qwen/qwen4-35b-a3b`).
4. **Academic / Complex Reasoning**: `gemini-2.5-pro` (fallback: `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`).
5. **General Chat**: `gemini-3.5-flash-lite` (fallback: `nvidia/nemotron-3.5-lightning-30b-a3b` → local `Qwen2.5-0.5B-Instruct`).

## Manual Mode (`selected_model="<provider>:<model_id>"`)
- Uses the exact model chosen in the AI Chat Model Selector (`GET /api/chat/models`).
- Preserves conversation history when switching models mid-conversation.
- Never silently overrides an explicit manual selection if the chosen provider errors.
