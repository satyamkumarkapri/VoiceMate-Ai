"""Model Abstraction Layer for Foundation & Local Instruction Models."""
import logging
import os
from threading import Thread
from typing import AsyncGenerator, Dict, List, Optional, Tuple

import httpx
try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from backend.app.providers import provider_registry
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

    def _build_structure_instruction(self, response_format: str, depth: str, concise: bool) -> str:
        if concise or depth == "short":
            return (
                "Be concise (2-4 clear sentences) and natural for spoken audio. "
                "Give the direct answer immediately without unnecessary preamble."
            )

        depth_map = {
            "beginner": "Use simple, beginner-friendly language, expand technical abbreviations on first use, and include an intuitive everyday example.",
            "advanced": "Provide a rigorous, advanced explanation with precise terminology, edge cases, and formal reasoning.",
            "detailed": "Provide a thorough, step-by-step explanation with clear headings, concrete examples, and key takeaways.",
            "balanced": "Use clear, natural language; expand technical abbreviations on first use; avoid long introductions; keep simple questions concise.",
        }
        format_map = {
            "educational": (
                "Adapt structure to: 1) Definition, 2) Clear Explanation, 3) Key Concepts, "
                "4) Concrete Example, 5) Practical Application, 6) Short Summary."
            ),
            "technical": (
                "Adapt structure to: 1) Problem, 2) Root Cause or Concept, 3) Solution, "
                "4) Implementation or Code, 5) Explanation, 6) Verification."
            ),
            "comparison": (
                "Use a concise Markdown comparison table for the main criteria, explain important differences, "
                "and finish with a balanced conclusion."
            ),
            "location": (
                "Identify the exact location, state/province, country, and key geographical context, "
                "and explicitly disambiguate any places with similar names."
            ),
            "college_university": (
                "Identify the institution accurately; cover courses, location, and facilities when verified; "
                "clearly separate Official Verified Facts from General Academic Guidance; never invent fees, syllabuses, rankings, or affiliations."
            ),
            "ordinary": (
                "Keep simple factual questions brief and direct. For broader questions, use: "
                "Direct Answer -> Simple Explanation -> Key Details -> Example (if helpful) -> Short Conclusion."
            ),
        }
        return f"{depth_map.get(depth, depth_map['balanced'])} {format_map.get(response_format, format_map['ordinary'])}"

    def _build_messages(
        self,
        query: str,
        context: str = "",
        concise: bool = False,
        history: Optional[List[Dict]] = None,
        category: str = "general_knowledge",
        response_format: str = "ordinary",
        depth: str = "balanced",
    ):
        style = self._build_structure_instruction(response_format, depth, concise)
        if context and ("[Web Source]" in context or "[Uploaded Document]" in context):
            grounding_rules = (
                "Strict factual reliability & educational clarity rules: "
                "1) Cite retrieved [Web Source] or [Uploaded Document] facts as [1], [2]. "
                "2) Clearly distinguish: (a) Officially Verified / Web-Retrieved facts, (b) Uploaded Document facts, "
                "(c) Standard Academic Curriculum / General Educational Knowledge, "
                "and (d) Unverified details (never invent fees, dates, faculty names, placements, or URLs). "
                "3) If asked about a specific person or unverified private entity without evidence, respond: "
                "\"I couldn't verify that information from reliable sources.\""
            )
        elif context:
            grounding_rules = (
                "Educational & Syllabus Guidance rules: "
                "1) Provide a helpful, well-structured answer using established general educational/curriculum knowledge. "
                "2) Clearly label general curriculum or overview sections as General Educational Knowledge, and explicitly note "
                "which university/school-specific details (exact fees, current admission dates, faculty, regulation-specific credits) "
                "could not be verified from a live official portal. "
                "3) Never invent fees, dates, faculty names, placements, or fake URLs."
            )
        else:
            grounding_rules = (
                "Answer clearly, accurately, and helpfully across academic subjects, programming, math, and general knowledge. "
                "Support beginner-friendly explanations, 10-mark exam answers, step-by-step derivations, code examples, and revision notes when asked. "
                "Never invent biographies of obscure people, institution fees/dates, fake citations, or fake URLs."
            )
        domain_note = ""
        if category == "health_medicine":
            domain_note = " Clearly distinguish general medical/health education from professional medical advice, diagnosis, or treatment."
        elif category == "law_government":
            domain_note = " Identify the relevant legal jurisdiction (e.g., India, US, UK, or general comparative principles) and note that statutes/regulations should be verified against official current sources."

        sys_msg = (
            "You are VoiceMate AI, an intelligent, helpful general-purpose AI assistant. "
            f"{style} {grounding_rules}{domain_note}"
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
        category: str = "general_knowledge",
        selected_model: str = "auto",
        response_format: str = "ordinary",
        depth: str = "balanced",
    ) -> tuple[str, str]:
        msgs = self._build_messages(
            query,
            context,
            concise,
            history,
            category=category,
            response_format=response_format,
            depth=depth,
        )
        effective_max = 180 if (concise or depth == "short") else max(max_new_tokens, 640)

        # 1. Unified Multi-Model Provider Registry (Gemini + NVIDIA + Groq + Cloudflare + Local, Auto or Manual)
        if (
            selected_model != "auto"
            or provider_registry.gemini.is_configured
            or provider_registry.nvidia.is_configured
            or provider_registry.groq.is_configured
            or provider_registry.cloudflare.is_configured
        ):
            resp = await provider_registry.generate_with_routing(
                msgs,
                category=category,
                selected_model=selected_model,
                max_tokens=effective_max,
            )
            if resp.content and not resp.error:
                prefix = "google/" if resp.provider == "gemini" else (f"{resp.provider}/" if resp.provider in ("nvidia", "groq", "cloudflare") else "")
                return resp.content, f"{prefix}{resp.model_id}"
            if selected_model != "auto":
                # Manual selection failed -> do NOT silently switch providers
                return (
                    f"Selected model ({selected_model}) could not complete the request: {resp.error or 'Provider error'}.",
                    selected_model,
                )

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
        category: str = "general_knowledge",
        selected_model: str = "auto",
        response_format: str = "ordinary",
        depth: str = "balanced",
    ) -> AsyncGenerator[Tuple[str, str], None]:
        msgs = self._build_messages(
            query,
            context,
            concise,
            history,
            category=category,
            response_format=response_format,
            depth=depth,
        )
        effective_max = 180 if (concise or depth == "short") else max(max_new_tokens, 640)

        if (
            selected_model != "auto"
            or provider_registry.gemini.is_configured
            or provider_registry.nvidia.is_configured
            or provider_registry.groq.is_configured
            or provider_registry.cloudflare.is_configured
        ):
            stream_gen, prov_name, mid = await provider_registry.stream_with_routing(
                msgs,
                category=category,
                selected_model=selected_model,
                max_tokens=effective_max,
            )
            prefix = "google/" if prov_name == "gemini" else (f"{prov_name}/" if prov_name in ("nvidia", "groq", "cloudflare") else "")
            model_label = f"{prefix}{mid}"
            yielded = False
            async for chunk in stream_gen:
                yielded = True
                yield chunk, model_label
            if yielded:
                return
            # Fallback to non-streaming generate (respecting manual vs auto)
            text, used = await self.generate(
                query, context, concise, history, max_new_tokens, category=category, selected_model=selected_model
            )
            for word in text.split(" "):
                yield word + " ", used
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
