"""Learning the merges, and a fast encoder for packing.

Learning merges over gigabytes of text in pure Python would take days, so this step uses the
`tokenizers` library (Rust). It is used as a tool: what comes out is written in our own file
format (`bpe.py`), and our own encoder is the definition of what the ids mean. `fast()` builds a
Rust encoder from one of our files for packing large pools; `agree()` checks it against ours.

  python -m primetok train --text a.txt b.txt --vocab 131072 --out prime-131k.json
  python -m primetok check --tokenizer prime-131k.json --text held_out.txt
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .bpe import Tokenizer, byte_text, pieces
from .specials import FIRST_NORMAL_ID, NAMES, text_of

SIZES = {"64k": 65536, "128k": 131072, "200k": 196608}     # the three sizes rung P compares


def documents(paths):
    """Documents from text files: one document per file, or one per line of a ``.jsonl`` file
    under the key ``text``."""
    for p in map(Path, paths):
        if p.suffix == ".jsonl":
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)["text"]
        else:
            yield p.read_text(encoding="utf-8")


def _pre():
    from tokenizers import pre_tokenizers
    return pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)])


def learn(texts, vocab_size: int, *, name: str = "", trained_on: dict | None = None,
          min_frequency: int = 2) -> Tokenizer:
    """Learn merges from an iterable of documents and return a Tokenizer of ``vocab_size`` ids,
    reserved ids included. Fewer ids come back if the text is too small to supply the merges."""
    from tokenizers import Tokenizer as Rust, models, trainers
    if vocab_size <= FIRST_NORMAL_ID + 256:
        raise ValueError("vocab_size leaves no room for merges")
    began = time.time()
    rust = Rust(models.BPE(unk_token=None))
    rust.pre_tokenizer = _pre()
    rust.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=min_frequency, show_progress=False,
        special_tokens=[text_of(n) for n in NAMES], initial_alphabet=byte_text()))
    model = json.loads(rust.to_str())["model"]
    shown = {c: b for b, c in enumerate(byte_text())}
    ids = model["vocab"]
    by_id = sorted(ids, key=ids.get)
    if [ids[t] for t in by_id] != list(range(len(by_id))) or by_id[:FIRST_NORMAL_ID] != \
            [text_of(n) for n in NAMES]:
        raise ValueError("the trainer did not keep the reserved ids in place")
    tokens = [bytes(shown[c] for c in t) for t in by_id[FIRST_NORMAL_ID:]]
    merges = []
    for m in model["merges"]:
        a, b = m.split(" ") if isinstance(m, str) else m
        merges.append((ids[a], ids[b], ids[a + b]))
    return Tokenizer(tokens, merges, name=name, trained_on=dict(
        trained_on or {}, vocab_size_asked=vocab_size, min_frequency=min_frequency,
        learner=f"tokenizers {_version()}", seconds=round(time.time() - began, 1)))


def _version() -> str:
    import tokenizers
    return tokenizers.__version__


def fast(tok: Tokenizer):
    """A Rust encoder built from our file. Reserved names sit in its table only to hold their
    ids; they are not registered as special, so text that spells one stays text."""
    from tokenizers import Tokenizer as Rust, models
    shown = byte_text()
    text = [text_of(n) for n in NAMES] + ["".join(shown[b] for b in t) for t in tok.tokens]
    vocab = {t: i for i, t in enumerate(text)}
    rust = Rust(models.BPE(vocab=vocab, merges=[(text[a], text[b]) for a, b, _ in tok.merges],
                           unk_token=None))
    rust.pre_tokenizer = _pre()
    return rust


def fast_encode(rust, text: str) -> list[int]:
    return rust.encode(text, add_special_tokens=False).ids


def fast_encode_batch(rust, texts: list[str]) -> list[list[int]]:
    """Multi-core Rayon-parallel Rust batch encoding (bit-exact with fast_encode)."""
    return [enc.ids for enc in rust.encode_batch(texts, add_special_tokens=False)]


def agree(tok: Tokenizer, texts) -> dict:
    """Encode every document with our encoder and the Rust one and compare. Also checks the round
    trip and that no reserved id came out."""
    rust = fast(tok)
    docs = differ = broken = reserved = tokens = nbytes = 0
    first = None
    for text in texts:
        ours, theirs = tok.encode(text), fast_encode(rust, text)
        docs, tokens, nbytes = docs + 1, tokens + len(ours), nbytes + len(text.encode("utf-8"))
        if ours != theirs:
            differ += 1
            if first is None:
                k = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b),
                         min(len(ours), len(theirs)))
                first = dict(document=docs - 1, at_token=k, ours=tok.decode(ours[k:k + 4]),
                             theirs=tok.decode(theirs[k:k + 4]))
        broken += tok.decode(ours) != text
        reserved += any(i < FIRST_NORMAL_ID for i in ours)
    return dict(documents=docs, tokens=tokens, bytes=nbytes,
                bytes_per_token=round(nbytes / max(tokens, 1), 4), encoders_differ=differ,
                round_trip_failed=broken, reserved_ids_emitted=reserved, first_difference=first)


def use(tok: Tokenizer, texts) -> dict:
    """How the vocabulary is used on some text: bytes per token and how many ids ever appear."""
    rust, seen, tokens, nbytes = fast(tok), set(), 0, 0
    for text in texts:
        ids = fast_encode(rust, text)
        seen.update(ids)
        tokens, nbytes = tokens + len(ids), nbytes + len(text.encode("utf-8"))
    normal = tok.vocab_size - FIRST_NORMAL_ID
    return dict(tokens=tokens, bytes=nbytes, bytes_per_token=round(nbytes / max(tokens, 1), 4),
                normal_ids=normal, normal_ids_seen=len(seen), normal_ids_never_seen=normal - len(seen))


__all__ = ["SIZES", "documents", "learn", "fast", "fast_encode", "agree", "use", "pieces"]
