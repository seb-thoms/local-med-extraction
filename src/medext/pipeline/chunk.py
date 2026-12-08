# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Splits long notes into overlapping, sentence-aware chunks that keep their character
#               offsets.
# Output: None (library code, imported by other modules).
# Pipeline stage: 2. Chunk.
# ==================================================================================================
"""Sentence-aware chunking with overlap and character offsets (SPEC.md §6 step 1).

A note that fits in `max_chars` is one chunk (CASI snippets almost always are). Longer notes are packed from whole
sentences; consecutive chunks share whole sentences totalling at most `overlap_chars`, so a medication mentioned at
a chunk border is seen in full by at least one chunk. A single sentence longer than `max_chars` is cut at the last
whitespace that fits (or hard-cut if there is none). `chunk.text == note[chunk.start:chunk.end]` always holds, and
the chunks together cover the whole note.

Sentence boundaries are a heuristic (period/question/exclamation mark followed by whitespace, or a newline). Clinical
abbreviations such as "p.o. Continue" can split early; that only moves a chunk border, never loses text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_BOUNDARY = re.compile(r"[.!?][\"')\]]*\s+|\n+")


@dataclass(frozen=True)
class Chunk:
    index: int
    start: int
    end: int
    text: str


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """Contiguous (start, end) spans that tile `text` exactly; trailing whitespace stays with its sentence."""
    spans, start = [], 0
    for m in _BOUNDARY.finditer(text):
        if m.end() > start:
            spans.append((start, m.end()))
            start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def _hard_split(text: str, start: int, end: int, max_chars: int) -> list[tuple[int, int]]:
    pieces, pos = [], start
    while end - pos > max_chars:
        space = text.rfind(" ", pos + 1, pos + max_chars)
        cut = space + 1 if space > pos else pos + max_chars
        pieces.append((pos, cut))
        pos = cut
    pieces.append((pos, end))
    return pieces


def chunk_note(text: str, max_chars: int = 3000, overlap_chars: int = 300) -> list[Chunk]:
    if max_chars < 1 or not 0 <= overlap_chars < max_chars:
        raise ValueError(f"need max_chars >= 1 and 0 <= overlap_chars < max_chars, got {max_chars}, {overlap_chars}")
    if len(text) <= max_chars:
        return [Chunk(0, 0, len(text), text)]

    spans: list[tuple[int, int]] = []
    for s, e in _sentence_spans(text):
        spans.extend(_hard_split(text, s, e, max_chars) if e - s > max_chars else [(s, e)])

    chunks: list[Chunk] = []
    i, n = 0, len(spans)
    while True:
        j = i
        while j < n and spans[j][1] - spans[i][0] <= max_chars:
            j += 1  # j > i: every span is at most max_chars long
        start, end = spans[i][0], spans[j - 1][1]
        chunks.append(Chunk(len(chunks), start, end, text[start:end]))
        if j == n:
            return chunks
        # Next chunk starts k <= j: repeat whole sentences up to overlap_chars, but always leave room for span j,
        # so every chunk adds new text and the loop terminates.
        k = j
        while (
            k > i + 1
            and spans[j - 1][1] - spans[k - 1][0] <= overlap_chars
            and spans[j][1] - spans[k - 1][0] <= max_chars
        ):
            k -= 1
        i = k
