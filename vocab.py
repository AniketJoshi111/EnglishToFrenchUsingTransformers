"""
vocab.py — Simple word-level tokenizer & vocabulary builder
"""

import re
from collections import Counter
from typing import List, Dict, Tuple


# ──────────────────────────────────────────────
# Special tokens
# ──────────────────────────────────────────────
PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]


def tokenize(sentence: str) -> List[str]:
    """Lowercase + split on whitespace/punctuation."""
    sentence = sentence.lower().strip()
    sentence = re.sub(r"([.!?,;:])", r" \1", sentence)
    return sentence.split()


class Vocabulary:
    def __init__(self, min_freq: int = 1):
        self.min_freq = min_freq
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        self._build_specials()

    def _build_specials(self):
        for tok in SPECIAL_TOKENS:
            idx = len(self.word2idx)
            self.word2idx[tok] = idx
            self.idx2word[idx] = tok

    def build(self, sentences: List[str]):
        counter = Counter()
        for s in sentences:
            counter.update(tokenize(s))
        for word, freq in counter.items():
            if freq >= self.min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def encode(self, sentence: str, add_sos=False, add_eos=False) -> List[int]:
        tokens = tokenize(sentence)
        ids = [self.word2idx.get(t, self.word2idx[UNK_TOKEN]) for t in tokens]
        if add_sos:
            ids = [self.word2idx[SOS_TOKEN]] + ids
        if add_eos:
            ids = ids + [self.word2idx[EOS_TOKEN]]
        return ids

    def decode(self, ids: List[int], skip_special=True) -> str:
        skip = set(self.word2idx[t] for t in SPECIAL_TOKENS) if skip_special else set()
        return " ".join(self.idx2word[i] for i in ids if i not in skip)

    @property
    def pad_idx(self): return self.word2idx[PAD_TOKEN]

    @property
    def sos_idx(self): return self.word2idx[SOS_TOKEN]

    @property
    def eos_idx(self): return self.word2idx[EOS_TOKEN]

    def __len__(self): return len(self.word2idx)
