"""
translate.py — Load trained model and translate English → French
"""

import torch
from model import Transformer
from vocab import Vocabulary

def load_model(checkpoint_path: str, device: str = "cpu"):

    # Allow PyTorch to load your custom Vocabulary class
    torch.serialization.add_safe_globals([Vocabulary])

    ckpt = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    cfg = ckpt["config"]
    src_vocab = ckpt["src_vocab"]
    tgt_vocab = ckpt["tgt_vocab"]

    model = Transformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=cfg["d_model"],
        num_heads=cfg["num_heads"],
        d_ff=cfg["d_ff"],
        num_layers=cfg["num_layers"],
        dropout=0.0,   # disable dropout during inference
        max_len=cfg["max_len"],
    ).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    return model, src_vocab, tgt_vocab


def translate_sentence(sentence: str, model, src_vocab, tgt_vocab,
                        device: str = "cpu", max_len: int = 50) -> str:
    src_ids = src_vocab.encode(sentence, add_eos=True)
    src_tensor = torch.tensor([src_ids], dtype=torch.long)

    pred_ids = model.translate(
        src=src_tensor,
        src_pad_idx=src_vocab.pad_idx,
        sos_idx=tgt_vocab.sos_idx,
        eos_idx=tgt_vocab.eos_idx,
        max_len=max_len,
        device=device,
    )
    return tgt_vocab.decode(pred_ids, skip_special=True)


# ──────────────────────────────────────────────
# Interactive demo
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import os

    # checkpoint = "checkpoints/best_model.pt"
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    checkpoint = os.path.join(
    BASE_DIR,
    "checkpoints",
    "best_model.pt")

    
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not os.path.exists(checkpoint):
        print("No checkpoint found. Run train.py first.")
        exit(1)

    print("Loading model …")
    model, src_vocab, tgt_vocab = load_model(checkpoint, device)
    print("Model loaded! Type 'quit' to exit.\n")

    # Quick test on known phrases
    test_sentences = [
        "hello",
        "thank you",
        "good morning",
        "how are you",
        "i love you",
        "the cat is on the table",
        "i am learning french",
    ]

    print("─" * 45)
    print(f"{'English':<25} │ {'French'}")
    print("─" * 45)
    for s in test_sentences:
        fr = translate_sentence(s, model, src_vocab, tgt_vocab, device)
        print(f"{s:<25} │ {fr}")
    print("─" * 45)

    # Interactive loop
    print("\nEnter your own sentences (or 'quit'):")
    while True:
        text = input("English: ").strip()
        if text.lower() in ("quit", "exit", "q"):
            break
        if not text:
            continue
        fr = translate_sentence(text, model, src_vocab, tgt_vocab, device)
        print(f"French : {fr}\n")
