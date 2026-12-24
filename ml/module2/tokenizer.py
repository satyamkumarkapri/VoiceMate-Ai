"""Configurable educational tokenizer for Module 2 custom transformers."""
import json
import re
from collections import Counter
from typing import Dict, List


SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3


class EducationalTokenizer:
    """Word-and-punctuation tokenizer with configurable vocabulary size and JSON persistence."""

    def __init__(self, vocab_size: int = 8000) -> None:
        self.vocab_size = vocab_size
        self.token_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        self.id_to_token: Dict[int, str] = {i: tok for i, tok in enumerate(SPECIAL_TOKENS)}

    @staticmethod
    def tokenize_text(text: str) -> List[str]:
        return re.findall(r"[a-zA-Z0-9]+|[^\w\s]", text.lower())

    def fit(self, texts: List[str]) -> None:
        counts: Counter = Counter()
        for t in texts:
            counts.update(self.tokenize_text(t))
        self.token_to_id = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        for tok, _ in counts.most_common(max(1, self.vocab_size - len(SPECIAL_TOKENS))):
            if tok not in self.token_to_id:
                self.token_to_id[tok] = len(self.token_to_id)
        self.id_to_token = {i: tok for tok, i in self.token_to_id.items()}

    def encode(self, text: str, max_len: int = 128, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        tokens = self.tokenize_text(text)
        ids = [self.token_to_id.get(t, UNK_ID) for t in tokens]
        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]
        if len(ids) > max_len:
            ids = ids[:max_len]
            if add_eos:
                ids[-1] = EOS_ID
        return ids

    def pad(self, ids: List[int], max_len: int) -> List[int]:
        if len(ids) >= max_len:
            return ids[:max_len]
        return ids + [PAD_ID] * (max_len - len(ids))

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        words = []
        for idx in ids:
            tok = self.id_to_token.get(int(idx), "<unk>")
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            words.append(tok)
        text = " ".join(words)
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        return text.strip()

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab_size": self.vocab_size, "token_to_id": self.token_to_id}, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "EducationalTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok = cls(vocab_size=data["vocab_size"])
        tok.token_to_id = {str(k): int(v) for k, v in data["token_to_id"].items()}
        tok.id_to_token = {int(v): str(k) for k, v in tok.token_to_id.items()}
        return tok
