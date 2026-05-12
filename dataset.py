"""
dataset.py — PyTorch Dataset & DataLoader for En→Fr translation
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from vocab import Vocabulary
from typing import List, Tuple


# ──────────────────────────────────────────────
# Small built-in sample pairs (for demo / smoke-test)
# Replace with a real corpus (e.g. Tatoeba / WMT) for production.
# ──────────────────────────────────────────────
SAMPLE_PAIRS: List[Tuple[str, str]] = [
    ("hello", "bonjour"),
    ("good morning", "bonjour"),
    ("good night", "bonne nuit"),
    ("thank you", "merci"),
    ("thank you very much", "merci beaucoup"),
    ("yes", "oui"),
    ("no", "non"),
    ("please", "s'il vous plaît"),
    ("excuse me", "excusez-moi"),
    ("i love you", "je t'aime"),
    ("how are you", "comment allez-vous"),
    ("i am fine", "je vais bien"),
    ("what is your name", "quel est votre nom"),
    ("my name is john", "mon nom est john"),
    ("where is the bathroom", "où est la salle de bain"),
    ("i am hungry", "j'ai faim"),
    ("i am thirsty", "j'ai soif"),
    ("the cat is on the table", "le chat est sur la table"),
    ("the dog is in the garden", "le chien est dans le jardin"),
    ("i speak a little french", "je parle un peu français"),
    ("do you speak english", "parlez-vous anglais"),
    ("i do not understand", "je ne comprends pas"),
    ("can you help me", "pouvez-vous m'aider"),
    ("how much does it cost", "combien ça coûte"),
    ("i would like a coffee", "je voudrais un café"),
    ("the weather is nice today", "il fait beau aujourd'hui"),
    ("i am learning french", "j'apprends le français"),
    ("she is a doctor", "elle est médecin"),
    ("he works at the hospital", "il travaille à l'hôpital"),
    ("we are going to paris", "nous allons à paris"),
    ("i like to read books", "j'aime lire des livres"),
    ("the train is late", "le train est en retard"),
    ("i need a taxi", "j'ai besoin d'un taxi"),
    ("open the window please", "ouvrez la fenêtre s'il vous plaît"),
    ("close the door", "fermez la porte"),
    ("turn left here", "tournez à gauche ici"),
    ("turn right at the corner", "tournez à droite au coin"),
    ("i am from india", "je viens d'inde"),
    ("what time is it", "quelle heure est-il"),
    ("it is three o clock", "il est trois heures"),
    ("see you tomorrow", "à demain"),
    ("have a good day", "bonne journée"),
    ("happy birthday", "joyeux anniversaire"),
    ("merry christmas", "joyeux noël"),
    ("the book is interesting", "le livre est intéressant"),
    ("i like music", "j'aime la musique"),
    ("the food is delicious", "la nourriture est délicieuse"),
    ("i am tired", "je suis fatigué"),
    ("let us go", "allons-y"),
    ("good luck", "bonne chance"),
]


class TranslationDataset(Dataset):
    def __init__(
        self,
        pairs: List[Tuple[str, str]],
        src_vocab: Vocabulary,
        tgt_vocab: Vocabulary,
        max_len: int = 50,
    ):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src_sent, tgt_sent = self.pairs[idx]
        src_ids = self.src_vocab.encode(src_sent, add_eos=True)[: self.max_len]
        tgt_ids = self.tgt_vocab.encode(tgt_sent, add_sos=True, add_eos=True)[: self.max_len]
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)


def collate_fn(batch, src_pad_idx, tgt_pad_idx):
    src_batch, tgt_batch = zip(*batch)
    src_padded = pad_sequence(src_batch, batch_first=True, padding_value=src_pad_idx)
    tgt_padded = pad_sequence(tgt_batch, batch_first=True, padding_value=tgt_pad_idx)
    return src_padded, tgt_padded


def build_vocabs(pairs: List[Tuple[str, str]]) -> Tuple[Vocabulary, Vocabulary]:
    src_vocab = Vocabulary(min_freq=1)
    tgt_vocab = Vocabulary(min_freq=1)
    src_vocab.build([p[0] for p in pairs])
    tgt_vocab.build([p[1] for p in pairs])
    return src_vocab, tgt_vocab


def get_dataloader(pairs, src_vocab, tgt_vocab, batch_size=16, shuffle=True, max_len=50):
    ds = TranslationDataset(pairs, src_vocab, tgt_vocab, max_len)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda b: collate_fn(b, src_vocab.pad_idx, tgt_vocab.pad_idx),
    )
