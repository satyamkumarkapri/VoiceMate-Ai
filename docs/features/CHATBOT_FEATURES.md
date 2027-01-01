# Chatbot Features

`AIChatPage.tsx` serves as the primary VoiceMate AI interface backed by `services/ai_engine/api.py`:
- **Multi-turn Conversations**: Persistent history, create, rename, pin, search, export, and delete conversations.
- **Streaming & Controls**: Real-time SSE streaming (`/api/chat/stream`), Stop generation (`AbortController`), Regenerate, Edit User Message (`edit_message_id`), Continue generation, Copy, and Thumbs Up/Down feedback.
- **Formatting & Citations**: Markdown, tables, code blocks, mathematical notation, and clickable source citations.
- **Model Selector**: Auto intelligent routing or manual selection across Gemini, NVIDIA NIM, Groq, Cloudflare, and Local.
