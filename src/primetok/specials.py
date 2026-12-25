"""The reserved tokens. Their ids are fixed here, before any tokenizer is trained.

A token that is not reserved before training cannot be added afterwards without retraining, so
every group `MODEL_SPEC.md` section 4 names is here, with spare ids after them. Ids 0 to 3 keep
the Gen 5 contract and 4 to 7 keep Prime v1's conversation ids, so old packs and old formats read
the same way.

No text ever encodes to one of these ids. The encoder only produces normal ids; whoever builds a
pack or a prompt places a reserved token by its id. A document that contains the characters
``<|doc_end|>`` therefore stays ordinary text.
"""
from __future__ import annotations

NAMED = (
    # documents (Gen 5 contract, ids 0-3)
    "unk", "pad", "doc_start", "doc_end",
    # conversation (Prime v1, ids 4-7)
    "system", "user", "assistant", "turn_end",
    # thinking
    "think_start", "think_end",
    # tools
    "tool_call_start", "tool_call_end", "tool_result_start", "tool_result_end",
    # chain of command: who is speaking between Prime, forks and people
    "order", "report", "source",
    # evidence
    "record_start", "record_end", "cite",
    # images and maps; "patch" marks a seat that an image or map patch vector is written into
    "image_start", "image_end", "row_break", "patch",
    # sensors; "reading" marks a seat that a sensor window vector is written into
    "sensor_start", "sensor_end", "channel_sep", "reading",
)
N_SPECIALS = 1280                     # named tokens, then spares: 1,252 unassigned ids
SPARE = tuple(f"spare_{i:04d}" for i in range(N_SPECIALS - len(NAMED)))
NAMES = NAMED + SPARE
ID = {name: i for i, name in enumerate(NAMES)}
FIRST_NORMAL_ID = N_SPECIALS


def text_of(name: str) -> str:
    """How a reserved token is written when shown to a person, for example ``<|doc_end|>``."""
    return f"<|{name}|>"


assert len(NAMES) == N_SPECIALS == len(set(NAMES))
assert [ID[n] for n in ("unk", "pad", "doc_start", "doc_end", "system", "user", "assistant",
                        "turn_end")] == list(range(8))
