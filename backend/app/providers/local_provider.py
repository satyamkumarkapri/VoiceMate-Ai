"""Local Offline Qwen2.5-0.5B-Instruct (+ OpenFrontier LoRA) Provider Adapter."""
import os
from threading import Thread
import time
from typing import Any, AsyncGenerator, Dict, List, Optional

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from backend.app.providers.base import BaseLLMProvider, ModelCapabilities, ProviderResponse
from services.shared.config import get_settings


class LocalOfflineProvider(BaseLLMProvider):
    name = "local"

    def __init__(self) -> None:
        self._tok = None
        self._model = None

    @property
    def is_configured(self) -> bool:
        return os.path.exists(get_settings().OFFLINE_MODEL_LOCAL_DIR)

    def _load(self):
        if self._model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            s = get_settings()
            if not os.path.exists(s.OFFLINE_MODEL_LOCAL_DIR):
                raise RuntimeError(f"Local model directory missing: {s.OFFLINE_MODEL_LOCAL_DIR}")
            self._tok = AutoTokenizer.from_pretrained(s.OFFLINE_MODEL_LOCAL_DIR, local_files_only=True)
            if self._tok.pad_token is None:
                self._tok.pad_token = self._tok.eos_token
            self._model = AutoModelForCausalLM.from_pretrained(s.OFFLINE_MODEL_LOCAL_DIR, local_files_only=True)
            adapter_dir = getattr(s, "OPENFRONTIER_ADAPTER_DIR", "")
            if adapter_dir and os.path.exists(adapter_dir):
                try:
                    from peft import PeftModel
                    self._model = PeftModel.from_pretrained(self._model, adapter_dir)
                except Exception:
                    pass
            self._model.eval()
        return self._tok, self._model

    def get_capabilities(self) -> List[ModelCapabilities]:
        s = get_settings()
        return [
            ModelCapabilities(
                provider="local",
                model_id=s.OFFLINE_MODEL_ID,
                label="Local Offline (Qwen2.5-0.5B + LoRA)",
                role="offline",
                purpose="Private offline inference on local MacBook hardware",
                configured=self.is_configured,
                modalities=["text"],
                supports_streaming=True,
                supports_tools=False,
                supports_json=False,
                max_output_tokens=512,
                context_window=2048,
            )
        ]

    async def generate(
        self,
        messages: List[Dict[str, str]],
        model_id: Optional[str] = None,
        max_tokens: int = 240,
        temperature: float = 0.0,
    ) -> ProviderResponse:
        s = get_settings()
        t0 = time.perf_counter()
        try:
            tok, model = self._load()
            prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tok(prompt_text, return_tensors="pt", truncation=True, max_length=1024)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    repetition_penalty=1.1,
                    pad_token_id=tok.eos_token_id,
                )
            text = tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            return ProviderResponse(
                content=text,
                provider="local",
                model_id=s.OFFLINE_MODEL_ID,
                finish_reason="stop",
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )
        except Exception as exc:
            return ProviderResponse(
                content="",
                provider="local",
                model_id=s.OFFLINE_MODEL_ID,
                error=f"Local model error: {type(exc).__name__}",
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )

    async def stream(
        self,
        messages: List[Dict[str, str]],
        model_id: Optional[str] = None,
        max_tokens: int = 240,
        temperature: float = 0.0,
    ) -> AsyncGenerator[str, None]:
        from transformers import TextIteratorStreamer

        tok, model = self._load()
        prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt_text, return_tensors="pt", truncation=True, max_length=1024)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        thread = Thread(
            target=model.generate,
            kwargs={
                **inputs,
                "streamer": streamer,
                "max_new_tokens": max_tokens,
                "do_sample": False,
                "repetition_penalty": 1.1,
                "pad_token_id": tok.eos_token_id,
            },
        )
        thread.start()
        for chunk in streamer:
            if chunk:
                yield chunk
        thread.join()

    async def list_models(self) -> List[str]:
        return [get_settings().OFFLINE_MODEL_ID] if self.is_configured else []

    async def health_check(self) -> Dict[str, Any]:
        return {
            "configured": self.is_configured,
            "status": "healthy" if self.is_configured else "missing",
            "default_model": get_settings().OFFLINE_MODEL_ID,
        }
