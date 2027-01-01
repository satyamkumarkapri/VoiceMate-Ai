"""Download & Validate Qwen/Qwen2.5-0.5B-Instruct and LoRA Adapter for 100% Offline Operation."""
import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Dict, List

from services.shared.config import get_settings

REQUIRED_MODEL_FILES = ["config.json", "tokenizer_config.json", "tokenizer.json"]
WEIGHT_CANDIDATES = ["model.safetensors", "pytorch_model.bin"]
ADAPTER_WEIGHT_CANDIDATES = ["adapter_model.safetensors", "adapter_model.bin"]


def validate_offline_model(local_dir: str) -> Dict[str, Any]:
    """Verify local base model directory completeness without loading weights into RAM."""
    p = Path(local_dir)
    if not p.exists():
        return {
            "available": False,
            "status": "missing_directory",
            "missing_files": REQUIRED_MODEL_FILES + ["model.safetensors"],
            "size_mb": 0.0,
        }

    missing: List[str] = [f for f in REQUIRED_MODEL_FILES if not (p / f).is_file()]
    weight_file = next((p / w for w in WEIGHT_CANDIDATES if (p / w).is_file()), None)
    if weight_file is None or weight_file.stat().st_size < 10_000_000:
        missing.append("model.safetensors")

    total_bytes = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    ok = len(missing) == 0
    return {
        "available": ok,
        "status": "ready" if ok else "incomplete_download",
        "missing_files": missing,
        "size_mb": round(total_bytes / (1024 * 1024), 1),
    }


def validate_lora_adapter(adapter_dir: str, expected_base_model: str) -> Dict[str, Any]:
    """Verify LoRA adapter config, weights, and base-model compatibility."""
    p = Path(adapter_dir)
    if not p.exists():
        return {"available": False, "compatible": False, "status": "missing_adapter"}

    cfg_path = p / "adapter_config.json"
    weight_path = next((p / w for w in ADAPTER_WEIGHT_CANDIDATES if (p / w).is_file()), None)
    if not cfg_path.is_file() or weight_path is None:
        return {"available": False, "compatible": False, "status": "incomplete_adapter"}

    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return {"available": False, "compatible": False, "status": "corrupted_adapter_config"}

    base_ref = (cfg.get("base_model_name_or_path") or "").lower()
    exp_short = expected_base_model.split("/")[-1].lower()
    compatible = (not base_ref) or (exp_short in base_ref) or ("qwen2.5-0.5b" in base_ref)
    return {
        "available": True,
        "compatible": compatible,
        "status": "ready" if compatible else "incompatible_base_model",
        "base_model_ref": cfg.get("base_model_name_or_path", ""),
        "lora_r": cfg.get("r"),
    }


def get_module4_environment_status() -> Dict[str, Any]:
    settings = get_settings()
    model_check = validate_offline_model(settings.OFFLINE_MODEL_LOCAL_DIR)
    adapter_check = validate_lora_adapter(settings.OFFLINE_ADAPTER_DIR, settings.OFFLINE_MODEL_ID)
    runtime_ok = (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )
    cloud_host = bool(os.getenv("RENDER"))

    cloud_providers = []
    if (getattr(settings, "GROQ_API_KEY", "") or "").strip():
        cloud_providers.append("groq")
    if (getattr(settings, "GEMINI_API_KEY", "") or "").strip():
        cloud_providers.append("gemini")
    if (getattr(settings, "CLOUDFLARE_API_KEY", "") or "").strip() and (
        getattr(settings, "CLOUDFLARE_ACCOUNT_ID", "") or ""
    ).strip():
        cloud_providers.append("cloudflare")
    cloud_fallback_available = len(cloud_providers) > 0

    if cloud_host and not model_check["available"]:
        fallback_note = (
            f"Cloud Fallback ready ({' -> '.join(p.capitalize() for p in cloud_providers)})."
            if cloud_fallback_available
            else "Configure GROQ_API_KEY, GEMINI_API_KEY, or CLOUDFLARE_API_KEY for Cloud Fallback."
        )
        msg = (
            "Cloud deployment mode: local Qwen2.5-0.5B weights are not bundled on 512 MB ephemeral instances. "
            f"{fallback_note}"
        )
    elif not runtime_ok:
        msg = (
            "PyTorch or Transformers is not installed in this lean runtime environment."
            + (" Cloud Fallback is available." if cloud_fallback_available else "")
        )
    elif not model_check["available"]:
        msg = (
            f"Offline model incomplete/missing ({model_check['status']}). "
            "Run: python ml/module4/download_model.py"
            + (" or use Cloud Fallback." if cloud_fallback_available else "")
        )
    else:
        msg = f"Offline model ready ({model_check['size_mb']} MB on disk)."

    return {
        "model_id": settings.OFFLINE_MODEL_ID,
        "local_dir": settings.OFFLINE_MODEL_LOCAL_DIR,
        "model_available": model_check["available"],
        "model_status": model_check["status"],
        "missing_files": model_check["missing_files"],
        "model_size_mb": model_check["size_mb"],
        "adapter_available": adapter_check["available"],
        "adapter_compatible": adapter_check["compatible"],
        "adapter_status": adapter_check["status"],
        "runtime_available": runtime_ok,
        "cloud_host": cloud_host,
        "cloud_fallback_available": cloud_fallback_available,
        "cloud_fallback_providers": cloud_providers,
        "message": msg,
    }


def download_offline_model(force: bool = False) -> Dict[str, Any]:
    settings = get_settings()
    model_id = settings.OFFLINE_MODEL_ID
    local_dir = settings.OFFLINE_MODEL_LOCAL_DIR

    if not force:
        existing = validate_offline_model(local_dir)
        if existing["available"]:
            print(f"Offline model already verified at {local_dir} ({existing['size_mb']} MB). Skipping duplicate download.")
            return existing

    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(local_dir, exist_ok=True)
    print(f"Downloading {model_id} (~950 MB) to {local_dir} ...")
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.save_pretrained(local_dir)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    model.save_pretrained(local_dir)
    result = validate_offline_model(local_dir)
    print("Offline model verification:", result)
    return result


if __name__ == "__main__":
    download_offline_model()
