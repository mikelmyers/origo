"""Prime's tokenizer: byte-level BPE, no text normalisation, each digit its own token.

This file is the definition. It holds the file format and a plain encoder and decoder written
here, with no outside library. The encoder is slow (pure Python) and is the reference: any faster
encoder, including the Rust one that `train.py` can export to, has to give the same ids.

How text becomes ids:

1. The text is cut into pieces. Every digit is a piece on its own. Between digits the cut follows
   the GPT-2 rule: an optional leading space joins the word or the run of punctuation after it,
   and runs of whitespace are kept as they are. Nothing is changed or dropped.
2. Each piece is turned into its UTF-8 bytes. Each byte has an id.
3. Inside a piece, pairs of neighbouring ids are merged in the order the merges were learned,
   until no learned pair is left.

Decoding joins the bytes of the ids and reads them as UTF-8, so a round trip gives the text back
exactly. Reserved tokens (`specials.py`) have ids below the first normal id and no text ever
encodes to them.

The file is JSON: the reserved names, the bytes of every normal token as hex, and the merges as
(left id, right id, merged id). The tokenizer's identity is the SHA-256 of that file.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path

from .specials import FIRST_NORMAL_ID, NAMES, text_of

FORMAT = "primetok/1"
PIECES = "digits-individual+bytelevel-gpt2"
# Unicode White_Space, the meaning of \s in the rule above
_SPACE = frozenset("\t\n\x0b\x0c\r \x85\xa0        "
                   "        　")
_CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")


def _kind(ch: str) -> str:
    """L letter, N number, S whitespace, O anything else."""
    if ch in _SPACE:
        return "S"
    c = unicodedata.category(ch)[0]
    return c if c in "LN" else "O"


def pieces(text: str) -> list[str]:
    """Cut text into the pieces that merges may not cross. Joining them gives the text back."""
    out: list[str] = []
    kinds = [_kind(ch) for ch in text]
    n, i = len(text), 0
    while i < n:
        if kinds[i] == "N":                           # every digit alone
            out.append(text[i])
            i += 1
            continue
        end = i
        while end < n and kinds[end] != "N":          # a stretch with no digit in it
            end += 1
        while i < end:
            j = _one(text, kinds, i, end)
            out.append(text[i:j])
            i = j
    return out


def _run(kinds: list[str], i: int, end: int, kind: str) -> int:
    while i < end and kinds[i] == kind:
        i += 1
    return i


def _one(text: str, kinds: list[str], i: int, end: int) -> int:
    """Where the piece starting at i stops, inside a stretch that ends at ``end``."""
    if text[i] == "'":
        for c in _CONTRACTIONS:
            if text.startswith(c, i, end):
                return i + len(c)
    start = i + 1 if text[i] == " " and i + 1 < end else i     # an optional leading space
    if kinds[start] in "LO":
        return _run(kinds, start, end, kinds[start])
    stop = _run(kinds, i, end, "S")                   # a run of whitespace
    if stop == end or stop - i == 1:
        return stop
    return stop - 1                                   # leave the last one to join what follows


def byte_text() -> list[str]:
    """The character GPT-2's byte-level scheme prints each byte as. Used only to read and write
    tokenizer files of that scheme; nothing in encoding depends on it."""
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    shown, extra = {b: chr(b) for b in keep}, 0
    for b in range(256):
        if b not in shown:
            shown[b] = chr(256 + extra)
            extra += 1
    return [shown[b] for b in range(256)]


class Tokenizer:
    def __init__(self, tokens: list[bytes], merges: list[tuple[int, int, int]], *,
                 name: str = "", trained_on: dict | None = None):
        """``tokens[i]`` is the bytes of id ``FIRST_NORMAL_ID + i``. ``merges`` are (left id,
        right id, merged id) in the order they were learned."""
        self.tokens, self.merges = list(tokens), [tuple(m) for m in merges]
        self.name, self.trained_on = name, dict(trained_on or {})
        self.vocab_size = FIRST_NORMAL_ID + len(self.tokens)
        self._rank = {(a, b): (r, c) for r, (a, b, c) in reversed(list(enumerate(self.merges)))}
        single = {t: FIRST_NORMAL_ID + i for i, t in enumerate(self.tokens) if len(t) == 1}
        if len(single) != 256:
            raise ValueError("every one of the 256 bytes needs an id of its own")
        self._byte = [single[bytes([b])] for b in range(256)]
        for a, b, c in self.merges:
            if not all(FIRST_NORMAL_ID <= x < self.vocab_size for x in (a, b, c)):
                raise ValueError("a merge names an id outside the normal range")
            if self.token_bytes(a) + self.token_bytes(b) != self.token_bytes(c):
                raise ValueError("a merge's result is not its two halves joined")
        self._cache: dict[str, tuple[int, ...]] = {}

    # ---------------------------------------------------------------- encoding and decoding
    def token_bytes(self, i: int) -> bytes:
        return self.tokens[i - FIRST_NORMAL_ID] if i >= FIRST_NORMAL_ID else b""

    def _piece(self, piece: str) -> tuple[int, ...]:
        got = self._cache.get(piece)
        if got is not None:
            return got
        ids = [self._byte[b] for b in piece.encode("utf-8")]
        while len(ids) > 1:
            best = min((self._rank.get(p, (1 << 62, 0)) + (k,)
                        for k, p in enumerate(zip(ids, ids[1:]))), key=lambda t: t[0])
            if best[0] == 1 << 62:
                break
            pair, new, merged, k = (ids[best[2]], ids[best[2] + 1]), best[1], [], 0
            while k < len(ids):                       # merge every copy of that pair, left to right
                if k + 1 < len(ids) and (ids[k], ids[k + 1]) == pair:
                    merged.append(new)
                    k += 2
                else:
                    merged.append(ids[k])
                    k += 1
            ids = merged
        got = tuple(ids)
        if len(self._cache) < 1_000_000:
            self._cache[piece] = got
        return got

    def encode(self, text: str) -> list[int]:
        """Text to normal ids. Never returns a reserved id, whatever the text contains."""
        out: list[int] = []
        for p in pieces(text):
            out.extend(self._piece(p))
        return out

    def decode_bytes(self, ids) -> bytes:
        return b"".join(text_of(NAMES[i]).encode() if i < FIRST_NORMAL_ID else self.token_bytes(i)
                        for i in ids)

    def decode(self, ids) -> str:
        """Ids to text. Reserved ids are shown by name; bytes that are not whole UTF-8 (possible
        only for ids cut mid-character) are shown as U+FFFD."""
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def byte_lengths(self) -> list[int]:
        """UTF-8 bytes each id stands for (0 for reserved ids). For bits per byte."""
        return [0] * FIRST_NORMAL_ID + [len(t) for t in self.tokens]

    # ---------------------------------------------------------------- the file
    def to_json(self) -> str:
        return json.dumps(dict(format=FORMAT, name=self.name, pieces=PIECES, specials=list(NAMES),
                               first_normal_id=FIRST_NORMAL_ID, vocab_size=self.vocab_size,
                               trained_on=self.trained_on, tokens=[t.hex() for t in self.tokens],
                               merges=[list(m) for m in self.merges]),
                          sort_keys=True, separators=(",", ":"))

    def save(self, path) -> str:
        """Write the file and return its SHA-256, which is the tokenizer's identity."""
        data = self.to_json().encode("utf-8")
        Path(path).write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    @classmethod
    def load(cls, path) -> "Tokenizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("format") != FORMAT or d.get("pieces") != PIECES:
            raise ValueError(f"{path} is not a {FORMAT} file with pieces rule {PIECES}")
        if d["specials"] != list(NAMES) or d["first_normal_id"] != FIRST_NORMAL_ID:
            raise ValueError(f"{path} was made with a different reserved-token table")
        return cls([bytes.fromhex(t) for t in d["tokens"]], [tuple(m) for m in d["merges"]],
                   name=d.get("name", ""), trained_on=d.get("trained_on"))


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
