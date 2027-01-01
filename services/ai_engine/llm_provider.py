"""Model Abstraction Layer for Foundation & Local Instruction Models."""
import logging
import os
from threading import Thread
from typing import AsyncGenerator, Dict, List, Optional, Tuple

import httpx
import torch

from services.ai_engine.gemini_provider import gemini_provider
from services.shared.config import get_settings

logger = logging.getLogger("voicemate.llm_provider")


class FoundationLLMProvider:
    """Unified interface supporting Gemini API, OpenAI API, and local Qwen2.5-0.5B-Instruct."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._tok = None
        self._model = None

    def _load_local_qwen(self):
        if self._model is None:
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise RuntimeError("transformers is not installed in this environment.") from exc
            local_dir = self.settings.OFFLINE_MODEL_LOCAL_DIR
            if not os.path.exists(local_dir):
                raise RuntimeError(f"Local model directory missing: {local_dir}")
            logger.info("Loading local foundation model from %s", local_dir)
            self._tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
            if self._tok.pad_token is None:
                self._tok.pad_token = self._tok.eos_token
            self._model = AutoModelForCausalLM.from_pretrained(local_dir, local_files_only=True)
            adapter_dir = getattr(self.settings, "OPENFRONTIER_ADAPTER_DIR", "")
            if adapter_dir and os.path.exists(adapter_dir):
                try:
                    from peft import PeftModel
                    self._model = PeftModel.from_pretrained(self._model, adapter_dir)
                    logger.info("Loaded OpenFrontier LoRA adapter from %s", adapter_dir)
                except Exception as exc:
                    logger.warning("Could not load OpenFrontier LoRA adapter: %s", type(exc).__name__)
            self._model.eval()
        return self._tok, self._model

    def _build_messages(self, query: str, context: str = "", concise: bool = False, history: Optional[List[Dict]] = None):
        style = (
            "Be concise (2-4 sentences) and clear for spoken audio."
            if concise
            else "Provide a well-structured, clear explanation with headings, bullet points, or code blocks where helpful."
        )
        if context:
            grounding_rules = (
                "Strict factual reliability rules: "
                "1) Use ONLY facts supported by the provided Context sources, cite them as [1], [2], and explain any disagreement. "
                "2) Never invent biographies, professions, education, awards, or URLs. "
                "3) If the Context does not verify a specific person, organization, or claim, respond: "
                "\"I couldn't verify that information from reliable sources.\""
            )
        else:
            grounding_rules = (
                "Answer clearly, accurately, and helpfully. "
                "Never invent biographies of obscure people, fake citations, or fake URLs. "
                "Only abstain if asked about an unverified private/obscure individual or real-time event you cannot verify."
            )
        sys_msg = (
            "You are VoiceMate AI, an intelligent, helpful general-purpose AI assistant. "
            f"{style} {grounding_rules}"
        )
        msgs = [{"role": "system", "content": sys_msg}]
        if history:
            if len(history) > 12:
                older = history[:-12]
                topics = [m.get("content", "")[:100].replace("\n", " ") for m in older if m.get("role") == "user"]
                if topics:
                    msgs.append(
                        {
                            "role": "system",
                            "content": "Earlier conversation topics summary: " + " | ".join(topics[-5:]),
                        }
                    )
            for m in history[-12:]:
                if m.get("role") in ("user", "assistant") and m.get("content"):
                    msgs.append({"role": m["role"], "content": m["content"][:1000]})
        user_content = f"Context:\n{context[:2800]}\n\nQuestion: {query}" if context else query
        msgs.append({"role": "user", "content": user_content})
        return msgs

    async def generate(
        self,
        query: str,
        context: str = "",
        concise: bool = False,
        history: Optional[List[Dict]] = None,
        max_new_tokens: int = 240,
    ) -> tuple[str, str]:
        msgs = self._build_messages(query, context, concise, history)

        # 1. Google Gemini API (primary cloud foundation model when configured)
        if self.settings.GEMINI_API_KEY:
            gemini_text, _ = await gemini_provider.generate(
                msgs, max_new_tokens=180 if concise else max(max_new_tokens, 512)
            )
            if gemini_text:
                return gemini_text, f"google/{self.settings.GEMINI_MODEL}"

        # 2. Optional OpenAI API if configured
        if self.settings.OPENAI_API_KEY:
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(
                        "https://api.openai.com/v1/chat/completions",
                        headers={"Authorization": f"Bearer {self.settings.OPENAI_API_KEY}"},
                        json={"model": "gpt-4o-mini", "messages": msgs, "max_tokens": max_new_tokens},
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        return data["choices"][0]["message"]["content"].strip(), "openai/gpt-4o-mini"
            except Exception as exc:
                logger.warning("External OpenAI call failed, falling back to local model: %s", type(exc).__name__)

        # 3. Local Qwen2.5-0.5B-Instruct fallback
        try:
            tok, model = self._load_local_qwen()
            prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = tok(prompt_text, return_tensors="pt", truncation=True, max_length=1024)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=140 if concise else max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.1,
                    pad_token_id=tok.eos_token_id,
                )
            answer = tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            return answer or "I could not generate a response for that query.", self.settings.OFFLINE_MODEL_ID
        except RuntimeError as exc:
            logger.warning("No live foundation LLM available locally: %s", exc)
            if context:
                return (
                    f"No external LLM API key or local Qwen weights are available in this environment. "
                    f"Based on retrieved evidence:\n\n{context[:900]}",
                    "extractive_context_fallback",
                )
            return (
                "No external LLM API key (GEMINI_API_KEY / OPENAI_API_KEY) or local model weights "
                f"({self.settings.OFFLINE_MODEL_LOCAL_DIR}) are currently configured. "
                "You can still use math evaluation, document RAG, tokenization, Transformer labs, "
                "and Prompt Studio tools locally.",
                "provider_unconfigured",
            )

    async def stream_generate_with_meta(
        self,
        query: str,
        context: str = "",
        concise: bool = False,
        history: Optional[List[Dict]] = None,
        max_new_tokens: int = 240,
    ) -> AsyncGenerator[Tuple[str, str], None]:
        msgs = self._build_messages(query, context, concise, history)
        if self.settings.GEMINI_API_KEY:
            model_name = f"google/{self.settings.GEMINI_MODEL}"
            yielded = False
            async for chunk in gemini_provider.stream_generate(
                msgs, max_new_tokens=180 if concise else max(max_new_tokens, 512)
            ):
                yielded = True
                yield chunk, model_name
            if yielded:
                return

        try:
            from transformers import TextIteratorStreamer
            tok, model = self._load_local_qwen()
        except Exception:
            fallback_text, model_used = await self.generate(query, context, concise, history, max_new_tokens)
            for word in fallback_text.split(" "):
                yield word + " ", model_used
            return

        prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt_text, return_tensors="pt", truncation=True, max_length=1024)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": 140 if concise else max_new_tokens,
            "do_sample": False,
            "repetition_penalty": 1.1,
            "pad_token_id": tok.eos_token_id,
        }
        thread = Thread(target=model.generate, kwargs=gen_kwargs)
        thread.start()
        for chunk in streamer:
            if chunk:
                yield chunk, self.settings.OFFLINE_MODEL_ID
        thread.join()

    async def stream_generate(
        self,
        query: str,
        context: str = "",
        concise: bool = False,
        history: Optional[List[Dict]] = None,
        max_new_tokens: int = 240,
    ) -> AsyncGenerator[str, None]:
        async for chunk, _ in self.stream_generate_with_meta(query, context, concise, history, max_new_tokens):
            yield chunk


llm_provider = FoundationLLMProvider()
