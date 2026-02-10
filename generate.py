"""
Text generation script. Loads a trained checkpoint and generates text.

Usage:
    python generate.py --checkpoint checkpoint.pt --prompt "Hello"
    python generate.py --checkpoint checkpoint.pt --prompt "Once upon" --length 500 --temperature 0.8
"""

import argparse

import torch

from model import TransformerLM
from tokenizer import CharTokenizer


def load_model(
    checkpoint_path: str, device: torch.device
) -> tuple[TransformerLM, CharTokenizer]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    chars = checkpoint["tokenizer_chars"]

    tokenizer = CharTokenizer()
    tokenizer.char_to_id = {ch: i for i, ch in enumerate(chars)}
    tokenizer.id_to_char = {i: ch for i, ch in enumerate(chars)}
    tokenizer.vocab_size = len(chars)

    model = TransformerLM(**config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description="Generate text from a trained LLM")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--prompt", type=str, default="\n", help="Starting text prompt")
    parser.add_argument("--length", type=int, default=500, help="Number of characters to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=None, help="Top-k sampling (optional)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model(args.checkpoint, device)

    # Encode the prompt
    prompt_ids = tokenizer.encode(args.prompt)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    # Generate
    output_ids = model.generate(
        idx,
        max_new_tokens=args.length,
        temperature=args.temperature,
        top_k=args.top_k,
    )

    generated_text = tokenizer.decode(output_ids[0].tolist())
    print(generated_text)


if __name__ == "__main__":
    main()
