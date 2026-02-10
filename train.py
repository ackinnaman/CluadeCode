"""
Training script for the transformer language model.

Usage:
    python train.py --data data.txt
    python train.py --data data.txt --n_embd 256 --n_layer 6 --epochs 20

Reads a plain-text file, builds a character-level vocabulary, and trains a
decoder-only transformer to predict the next character.
"""

import argparse
import os
import time

import torch
from torch.utils.data import Dataset, DataLoader

from model import TransformerLM
from tokenizer import CharTokenizer


class TextDataset(Dataset):
    """Sliding-window dataset over a sequence of token IDs."""

    def __init__(self, token_ids: list[int], block_size: int):
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self) -> int:
        return max(0, len(self.data) - self.block_size)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx : idx + self.block_size + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(args: argparse.Namespace) -> None:
    device = get_device()
    print(f"Using device: {device}")

    # Load and tokenize text
    with open(args.data, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"Training data: {len(text)} characters")

    tokenizer = CharTokenizer().fit(text)
    token_ids = tokenizer.encode(text)

    print(f"Vocabulary size: {tokenizer.vocab_size}")

    # Train/val split (90/10)
    split = int(0.9 * len(token_ids))
    train_ds = TextDataset(token_ids[:split], args.block_size)
    val_ds = TextDataset(token_ids[split:], args.block_size)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    # Build model
    model = TransformerLM(
        vocab_size=tokenizer.vocab_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        block_size=args.block_size,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        # --- Training ---
        model.train()
        total_loss = 0.0
        n_batches = 0
        t0 = time.time()

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_train = total_loss / max(n_batches, 1)
        elapsed = time.time() - t0

        # --- Validation ---
        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                _, loss = model(x, y)
                val_loss += loss.item()
                val_batches += 1

        avg_val = val_loss / max(val_batches, 1)

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"train loss {avg_train:.4f} | "
            f"val loss {avg_val:.4f} | "
            f"{elapsed:.1f}s"
        )

        # Save best checkpoint
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "tokenizer_chars": list(tokenizer.char_to_id.keys()),
                    "config": {
                        "vocab_size": tokenizer.vocab_size,
                        "n_embd": args.n_embd,
                        "n_head": args.n_head,
                        "n_layer": args.n_layer,
                        "block_size": args.block_size,
                    },
                },
                args.out,
            )
            print(f"  -> Saved best checkpoint to {args.out}")

    print(f"\nTraining complete. Best validation loss: {best_val_loss:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Train a small transformer LLM")
    parser.add_argument("--data", type=str, required=True, help="Path to training text file")
    parser.add_argument("--out", type=str, default="checkpoint.pt", help="Output checkpoint path")
    parser.add_argument("--n_embd", type=int, default=128, help="Embedding dimension")
    parser.add_argument("--n_head", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--n_layer", type=int, default=4, help="Number of transformer blocks")
    parser.add_argument("--block_size", type=int, default=256, help="Context window size")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate")
    args = parser.parse_args()

    if not os.path.isfile(args.data):
        parser.error(f"Data file not found: {args.data}")

    train(args)


if __name__ == "__main__":
    main()
