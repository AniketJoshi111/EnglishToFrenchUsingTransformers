# 🇬🇧 → 🇫🇷 English to French Translation using Transformer (PyTorch from Scratch)

> Mini Project | Deep Learning | Natural Language Processing

---

## 📌 Project Overview

This project implements a **sequence-to-sequence Transformer model** built entirely
from scratch using PyTorch — no HuggingFace, no pre-trained weights.

The model translates **English sentences into French** using the classic
**"Attention Is All You Need"** (Vaswani et al., 2017) architecture.

---

## 🏗️ Architecture

```
Input (English)
    │
    ▼
[Token Embedding] + [Positional Encoding]
    │
    ▼
┌─────────────────────────────┐
│  Encoder (N layers)         │
│  ┌───────────────────────┐  │
│  │ Multi-Head Self-Attn  │  │
│  │ Add & Norm            │  │
│  │ Feed-Forward          │  │
│  │ Add & Norm            │  │
│  └───────────────────────┘  │
└─────────────┬───────────────┘
              │ encoder output
              ▼
┌─────────────────────────────┐
│  Decoder (N layers)         │
│  ┌───────────────────────┐  │
│  │ Masked Self-Attention │  │
│  │ Add & Norm            │  │
│  │ Cross-Attention       │◄─┘
│  │ Add & Norm            │
│  │ Feed-Forward          │
│  │ Add & Norm            │
│  └───────────────────────┘
└─────────────┬───────────────┘
              │
              ▼
     [Linear + Softmax]
              │
              ▼
     Output (French tokens)
```

### Key Components

| Component              | File         | Description                              |
|------------------------|--------------|------------------------------------------|
| Positional Encoding    | `model.py`   | Sine/cosine fixed encodings              |
| Multi-Head Attention   | `model.py`   | Scaled dot-product, h=8 heads            |
| Feed-Forward Network   | `model.py`   | 2-layer MLP with ReLU                    |
| Encoder / Decoder      | `model.py`   | N stacked layers with residual + LayerNorm|
| Vocabulary             | `vocab.py`   | Word-level tokenizer + vocab builder     |
| Dataset                | `dataset.py` | PyTorch Dataset with padding/collation   |
| Training               | `train.py`   | Label smoothing, Adam, LR scheduler      |
| Inference              | `translate.py`| Greedy decoding, interactive CLI        |

---

## ⚙️ Hyperparameters

| Parameter     | Value  |
|---------------|--------|
| d_model       | 256    |
| Heads         | 8      |
| d_ff          | 512    |
| Layers (N)    | 3      |
| Dropout       | 0.1    |
| Optimizer     | Adam   |
| Learning Rate | 3e-4   |
| Label Smooth  | 0.1    |
| Epochs        | 200    |

---

## 📁 File Structure

```
en_fr_transformer/
├── model.py          ← Transformer (Encoder, Decoder, Attention, FFN)
├── vocab.py          ← Tokenizer & Vocabulary class
├── dataset.py        ← Dataset, DataLoader, sample sentence pairs
├── train.py          ← Training loop with checkpointing
├── translate.py      ← Inference & interactive demo
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train.py
```
This trains for 200 epochs on the built-in 50-sentence demo corpus and saves
the best checkpoint to `checkpoints/best_model.pt`.

### 3. Translate
```bash
python translate.py
```
Loads the saved checkpoint and:
- Runs a quick test on 7 known sentences
- Launches an interactive CLI where you type English and get French

---

## 📊 Concepts Demonstrated

- **Self-Attention** — each token attends to all other tokens
- **Masked Self-Attention** — prevents decoder from peeking at future tokens
- **Cross-Attention** — decoder attends to encoder output (the English context)
- **Positional Encoding** — injects position information without recurrence
- **Label Smoothing** — regularization technique for better generalization
- **Greedy Decoding** — simple left-to-right token generation at inference

---

## 📈 Extending to Real Data

To train on a larger corpus (e.g. Tatoeba, WMT14):

1. Load your `(english, french)` sentence pairs into a list of tuples.
2. Replace `SAMPLE_PAIRS` in `dataset.py` with your dataset.
3. Increase `epochs` and `d_model` in `train.py` as needed.
4. Consider adding **beam search** in `translate.py` for better BLEU scores.

---

## 📚 Reference

> Vaswani, A., et al. (2017). **Attention Is All You Need**.
> *Advances in Neural Information Processing Systems (NeurIPS)*.
> https://arxiv.org/abs/1706.03762

---

*Built from scratch with PyTorch — no pre-trained models used.*
