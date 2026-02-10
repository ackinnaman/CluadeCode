"""
Character-level tokenizer for the LLM.

Maps individual characters to integer token IDs and back. Simple but effective
for demonstrating language modeling without requiring a large vocabulary.
"""


class CharTokenizer:
    """Encodes and decodes text at the character level."""

    def __init__(self):
        self.char_to_id = {}
        self.id_to_char = {}
        self.vocab_size = 0

    def fit(self, text: str) -> "CharTokenizer":
        """Build vocabulary from a text corpus."""
        chars = sorted(set(text))
        self.char_to_id = {ch: i for i, ch in enumerate(chars)}
        self.id_to_char = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)
        return self

    def encode(self, text: str) -> list[int]:
        """Convert text to a list of token IDs."""
        return [self.char_to_id[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        """Convert a list of token IDs back to text."""
        return "".join(self.id_to_char[i] for i in ids)
