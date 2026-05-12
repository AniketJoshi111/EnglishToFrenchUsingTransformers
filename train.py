"""
train.py — Training loop for En→Fr Transformer
"""

import os
import math
import time
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from model import Transformer
from dataset import SAMPLE_PAIRS, build_vocabs, get_dataloader
from vocab import Vocabulary


# ══════════════════════════════════════════════
#  Hyperparameters — tweak here
# ══════════════════════════════════════════════
CONFIG = dict(
    d_model=256,
    num_heads=8,
    d_ff=512,
    num_layers=3,
    dropout=0.1,
    max_len=256,
    batch_size=16,
    lr=3e-4,
    epochs=200,
    clip_grad=1.0,
    checkpoint_dir=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "checkpoints"
    ),
    device="cuda" if torch.cuda.is_available() else "cpu",
)

# ──────────────────────────────────────────────
# Label-smoothed cross-entropy loss
# ──────────────────────────────────────────────
class LabelSmoothingLoss(nn.Module):
    def __init__(self, vocab_size, pad_idx, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        self.pad_idx = pad_idx
        self.vocab_size = vocab_size

    def forward(self, logits, targets):
        # logits: (B*T, V), targets: (B*T,)
        B_T = targets.size(0)
        with torch.no_grad():
            smooth_val = self.smoothing / (self.vocab_size - 2)
            true_dist = torch.full(
                (B_T, self.vocab_size), smooth_val, device=logits.device
            )
            true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
            true_dist[:, self.pad_idx] = 0
            mask = targets == self.pad_idx
            true_dist[mask] = 0

        log_prob = torch.log_softmax(logits, dim=-1)
        loss = -(true_dist * log_prob).sum(dim=-1)
        non_pad = (~mask).sum()
        return loss.sum() / (non_pad + 1e-8)


# ──────────────────────────────────────────────
# Training one epoch
# ──────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, device, clip,
                src_pad_idx, tgt_pad_idx):
    model.train()
    total_loss, total_tokens = 0.0, 0
    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        tgt_in  = tgt[:, :-1]   # decoder input  (without last token)
        tgt_out = tgt[:, 1:]    # decoder target (without first <sos>)

        optimizer.zero_grad()
        logits = model(src, tgt_in, src_pad_idx=src_pad_idx, tgt_pad_idx=tgt_pad_idx)

        B, T, V = logits.shape
        loss = criterion(logits.reshape(B * T, V), tgt_out.reshape(B * T))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

        non_pad = (tgt_out != tgt_pad_idx).sum().item()
        total_loss += loss.item() * non_pad
        total_tokens += non_pad

    return total_loss / (total_tokens + 1e-8)


# ──────────────────────────────────────────────
# Evaluate (no grad)
# ──────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, criterion, device, src_pad_idx, tgt_pad_idx):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        tgt_in  = tgt[:, :-1]
        tgt_out = tgt[:, 1:]
        logits = model(src, tgt_in, src_pad_idx=src_pad_idx, tgt_pad_idx=tgt_pad_idx)
        B, T, V = logits.shape
        loss = criterion(logits.reshape(B * T, V), tgt_out.reshape(B * T))
        non_pad = (tgt_out != tgt_pad_idx).sum().item()
        total_loss += loss.item() * non_pad
        total_tokens += non_pad
    return total_loss / (total_tokens + 1e-8)


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    cfg = CONFIG
    device = cfg["device"]
    print(f"Training on: {device.upper()}")

    # Build vocabularies
    src_vocab, tgt_vocab = build_vocabs(SAMPLE_PAIRS)
    print(f"Source vocab size: {len(src_vocab)}")
    print(f"Target vocab size: {len(tgt_vocab)}")

    # Padding indices (FIX)
    src_pad_idx = src_vocab.pad_idx
    tgt_pad_idx = tgt_vocab.pad_idx

    # Dataloaders (80/20 split for demo)
    split = int(0.8 * len(SAMPLE_PAIRS))
    train_pairs = SAMPLE_PAIRS[:split]
    val_pairs = SAMPLE_PAIRS[split:]

    train_loader = get_dataloader(
        train_pairs,
        src_vocab,
        tgt_vocab,
        batch_size=cfg["batch_size"],
        shuffle=True
    )

    val_loader = get_dataloader(
        val_pairs,
        src_vocab,
        tgt_vocab,
        batch_size=cfg["batch_size"],
        shuffle=False
    )

    # Model
    model = Transformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=cfg["d_model"],
        num_heads=cfg["num_heads"],
        d_ff=cfg["d_ff"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        max_len=cfg["max_len"],
    ).to(device)

    total_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    print(f"Model parameters: {total_params:,}")

    # Loss, optimizer, scheduler
    criterion = LabelSmoothingLoss(
        len(tgt_vocab),
        tgt_pad_idx,
        smoothing=0.1
    )

    optimizer = Adam(
        model.parameters(),
        lr=cfg["lr"],
        betas=(0.9, 0.98),
        eps=1e-9
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=10,
        factor=0.5
    )

    os.makedirs(cfg["checkpoint_dir"], exist_ok=True)
    best_val_loss = float("inf")

    print(f"\n{'Epoch':>6}  {'Train Loss':>11}  {'Val Loss':>9}  {'PPL':>8}  {'Time':>6}")
    print("-" * 55)

    # Training loop
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            cfg["clip_grad"],
            src_pad_idx,
            tgt_pad_idx
        )

        val_loss = evaluate(
            model,
            val_loader,
            criterion,
            device,
            src_pad_idx,
            tgt_pad_idx
        )

        scheduler.step(val_loss)
        elapsed = time.time() - t0

        ppl = math.exp(min(val_loss, 20))

        print(
            f"{epoch:>6}  "
            f"{train_loss:>11.4f}  "
            f"{val_loss:>9.4f}  "
            f"{ppl:>8.2f}  "
            f"{elapsed:>5.1f}s"
        )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "src_vocab": src_vocab,
                "tgt_vocab": tgt_vocab,
                "config": cfg,
            }, os.path.join(cfg["checkpoint_dir"], "best_model.pt"))

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoint saved to: {cfg['checkpoint_dir']}/best_model.pt")

if __name__ == "__main__":
    main()