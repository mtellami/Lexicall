"""Read the SDK vocabulary for byte-level grammar checks."""

import json
from pathlib import Path


def byte_alphabet() -> dict[int, str]:
    """Return the reversible GPT byte-to-Unicode alphabet."""
    values = list(range(33, 127))
    values += list(range(161, 173)) + list(range(174, 256))
    characters = list(values)
    extra = 0
    for byte in range(256):
        if byte not in values:
            values.append(byte)
            characters.append(256 + extra)
            extra += 1
    return dict(zip(values, map(chr, characters)))


def load_vocab(path: str) -> dict[int, bytes]:
    """Map ordinary Qwen token IDs to bytes, including partial UTF-8."""
    with Path(path).open(encoding="utf-8") as handle:
        vocab = json.load(handle)
    byte_for_char = {char: byte for byte, char in byte_alphabet().items()}
    return {
        token_id: bytes(byte_for_char[char] for char in token)
        for token, token_id in vocab.items()
    }
