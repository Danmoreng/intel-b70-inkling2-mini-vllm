#!/usr/bin/env python3
"""Rank tokens in tracked code for DSpark's optional vocabulary projection."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import subprocess

from tokenizers import Tokenizer


SOURCE_SUFFIXES = frozenset((".c", ".cc", ".cpp", ".h", ".hpp", ".js", ".py", ".rs", ".sh", ".ts", ".tsx", ".zig"))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/exl3"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("repositories", type=Path, nargs="+")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    config = json.loads((args.checkpoint / "config.json").read_text())
    vocab = config["text_config"]["unpadded_vocab_size"]
    config = json.loads((args.checkpoint / "tokenizer_config.json").read_text())
    specials = [int(i) for i, token in config["added_tokens_decoder"].items()
                if token["special"] and int(i) < vocab]
    counts = Counter()

    def count(batch):
        for encoded in tokenizer.encode_batch(batch, add_special_tokens=False):
            counts.update(encoded.ids)

    for repo in args.repositories:
        names = subprocess.check_output(["git", "-C", str(repo), "ls-files", "-z"]).decode().split("\0")
        batch = []
        for name in names:
            file = repo / name
            if (file.suffix not in SOURCE_SUFFIXES or file.is_symlink() or not file.is_file()
                    or file.stat().st_size > 150_000):
                continue
            batch.append(file.read_text(encoding="utf-8", errors="replace"))
            if len(batch) == 32:
                count(batch)
                batch.clear()
        count(batch)
    if not counts:
        raise ValueError("No code tokens found in the selected repositories")
    profile = dict(vocab=vocab, specials=specials, ranked=[i for i, _ in counts.most_common() if i < vocab])
    args.output.write_text(json.dumps(profile) + "\n")


if __name__ == "__main__":
    main()
