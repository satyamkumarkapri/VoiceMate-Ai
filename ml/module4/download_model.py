"""Download Qwen/Qwen2.5-0.5B-Instruct locally for 100% offline operation."""
import os
from transformers import AutoModelForCausalLM, AutoTokenizer

from services.shared.config import get_settings


def download_offline_model():
    settings = get_settings()
    model_id = settings.OFFLINE_MODEL_ID
    local_dir = settings.OFFLINE_MODEL_LOCAL_DIR
    os.makedirs(local_dir, exist_ok=True)
    print(f"Downloading {model_id} to {local_dir} ...")
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.save_pretrained(local_dir)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    model.save_pretrained(local_dir)
    print("Offline model saved successfully.")


if __name__ == "__main__":
    download_offline_model()
