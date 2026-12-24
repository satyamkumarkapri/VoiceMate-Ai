"""Unified Inference Module for upgraded VoiceMate AI Transformers."""
import os
import torch
import torch.nn.functional as F

from ml.module2.models import (
    DecoderLMTransformer,
    EncoderClassifierTransformer,
    EncoderDecoderSimplifier,
)
from ml.module2.tokenizer import EducationalTokenizer
from training.prepare_dataset import CLASSES_10


class VoiceMateInference:
    def __init__(self, ckpt_dir: str = "checkpoints"):
        self.ckpt_dir = ckpt_dir

    def classify(self, text: str) -> dict:
        ckpt = torch.load(os.path.join(self.ckpt_dir, "encoder_best.pt"), map_location="cpu")
        tok = EducationalTokenizer.load(os.path.join(self.ckpt_dir, "encoder_tokenizer.json"))
        model = EncoderClassifierTransformer(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        max_len = ckpt["config"]["max_len"]
        ids = torch.tensor([tok.pad(tok.encode(text, max_len=max_len), max_len)], dtype=torch.long)
        with torch.no_grad():
            probs = F.softmax(model(ids), dim=-1)[0]
        idx = int(probs.argmax().item())
        classes = ckpt.get("classes", CLASSES_10)
        return {"predicted_class": classes[idx], "confidence": round(float(probs[idx].item()), 4)}

    def generate(self, prompt: str, max_new_tokens: int = 28) -> str:
        ckpt = torch.load(os.path.join(self.ckpt_dir, "decoder_best.pt"), map_location="cpu")
        tok = EducationalTokenizer.load(os.path.join(self.ckpt_dir, "decoder_tokenizer.json"))
        model = DecoderLMTransformer(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        ids = torch.tensor([tok.encode(prompt, max_len=model.max_len, add_eos=False)], dtype=torch.long)
        out = model.generate(ids, max_new_tokens=max_new_tokens, temperature=0.8, top_k=20, top_p=0.9)
        return tok.decode(out[0].tolist())

    def simplify(self, text: str, max_new_tokens: int = 32) -> str:
        ckpt = torch.load(os.path.join(self.ckpt_dir, "seq2seq_best.pt"), map_location="cpu")
        tok = EducationalTokenizer.load(os.path.join(self.ckpt_dir, "seq2seq_tokenizer.json"))
        model = EncoderDecoderSimplifier(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        ids = torch.tensor([tok.pad(tok.encode(text, max_len=model.max_len), model.max_len)], dtype=torch.long)
        out = model.simplify(ids, max_new_tokens=max_new_tokens)
        return tok.decode(out[0].tolist())
