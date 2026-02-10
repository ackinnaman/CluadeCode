# Mini LLM

A from-scratch implementation of a decoder-only transformer language model (GPT-style) in PyTorch.

## Architecture

- **Tokenizer** -- Character-level encoding/decoding
- **Model** -- Decoder-only transformer with causal self-attention, GELU feed-forward layers, residual connections, layer normalization, and weight tying
- **Training** -- AdamW optimizer, gradient clipping, train/val split, best-checkpoint saving

## Files

| File | Description |
|---|---|
| `model.py` | Transformer model: attention, feed-forward, blocks, generation |
| `tokenizer.py` | Character-level tokenizer |
| `train.py` | Training loop with validation and checkpointing |
| `generate.py` | Load a checkpoint and generate text |

## Quick Start

### Install dependencies

```bash
pip install -r requirements.txt
```

### Prepare training data

Place any plain-text file (e.g., a book from Project Gutenberg) as your training corpus:

```bash
# Example: download Shakespeare
curl -o data.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

### Train

```bash
python train.py --data data.txt
```

Configurable hyperparameters:

| Flag | Default | Description |
|---|---|---|
| `--n_embd` | 128 | Embedding dimension |
| `--n_head` | 4 | Number of attention heads |
| `--n_layer` | 4 | Number of transformer blocks |
| `--block_size` | 256 | Context window (max sequence length) |
| `--batch_size` | 64 | Training batch size |
| `--epochs` | 10 | Number of training epochs |
| `--lr` | 3e-4 | Learning rate |
| `--dropout` | 0.1 | Dropout probability |
| `--out` | checkpoint.pt | Output checkpoint path |

### Generate text

```bash
python generate.py --checkpoint checkpoint.pt --prompt "To be or not" --length 500
```

Options:
- `--temperature` (default 0.8) -- Lower values = more deterministic output
- `--top_k` -- Restrict sampling to the top-k most likely tokens

## How It Works

1. **Tokenization**: Text is split into individual characters, each mapped to an integer ID.
2. **Embedding**: Token IDs and positional indices are converted to dense vectors and summed.
3. **Transformer blocks**: Each block applies causal multi-head self-attention (tokens can only attend to past positions) followed by a feed-forward network, both with residual connections and layer normalization.
4. **Output**: A linear head projects the final hidden state to vocabulary-sized logits. During training, cross-entropy loss is computed against the next character. During generation, logits are sampled autoregressively.
