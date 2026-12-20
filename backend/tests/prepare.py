"""Download the public tokenizer files the tests need (about 5 MB, free, once).

    uv run python -m backend.tests.prepare

Tests cannot reach the network, so this runs before them.
"""
from __future__ import annotations

import os
from pathlib import Path

TOKENIZERS = Path.home() / ".cache" / "yegi-tests" / "tiktoken"
ENCODINGS = ("cl100k_base", "o200k_base")


def main() -> None:
    os.environ["TIKTOKEN_CACHE_DIR"] = str(TOKENIZERS)
    import tiktoken

    for name in ENCODINGS:
        tiktoken.get_encoding(name)
    print(f"tokenizer files are in {TOKENIZERS}")


if __name__ == "__main__":
    main()
