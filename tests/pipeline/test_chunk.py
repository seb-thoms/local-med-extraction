# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for note chunking.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
import re

import pytest

from medext.pipeline.chunk import Chunk, chunk_note

SENTENCES = [f"Sentence number {i} mentions drug{i} 10 mg daily." for i in range(40)]
LONG = " ".join(SENTENCES)


def _check_invariants(text, chunks, max_chars, overlap):
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].start == 0 and chunks[-1].end == len(text)
    for c in chunks:
        assert c.text == text[c.start:c.end]
        assert 0 < len(c.text) <= max_chars
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.start > prev.start and nxt.end > prev.end          # progress
        assert nxt.start <= prev.end                                   # no gap
        assert prev.end - nxt.start <= overlap                         # bounded overlap


def test_short_note_is_one_chunk_with_offsets():
    assert chunk_note("Take aspirin daily.", 3000, 300) == [Chunk(0, 0, 19, "Take aspirin daily.")]


def test_empty_note_is_one_empty_chunk():
    assert chunk_note("", 100, 10) == [Chunk(0, 0, 0, "")]


def test_exactly_max_chars_is_one_chunk():
    text = "a" * 100
    assert len(chunk_note(text, 100, 10)) == 1
    assert len(chunk_note(text + "b", 100, 10)) > 1


@pytest.mark.parametrize("max_chars, overlap", [(200, 60), (200, 0), (150, 100), (500, 499), (90, 45)])
def test_invariants_on_a_long_note(max_chars, overlap):
    chunks = chunk_note(LONG, max_chars, overlap)
    assert len(chunks) > 1
    _check_invariants(LONG, chunks, max_chars, overlap)


def test_zero_overlap_chunks_are_contiguous():
    chunks = chunk_note(LONG, 200, 0)
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.start == prev.end


def test_every_sentence_is_whole_in_some_chunk():
    chunks = chunk_note(LONG, 200, 60)
    for m in re.finditer(r"Sentence number \d+ mentions drug\d+ 10 mg daily\.", LONG):
        assert any(c.start <= m.start() and m.end() <= c.end for c in chunks), m.group()


def test_overlap_repeats_whole_sentences():
    chunks = chunk_note(LONG, 200, 100)
    shared = LONG[chunks[1].start:chunks[0].end]
    assert shared and shared.strip().startswith("Sentence number")  # starts at a sentence start


def test_newlines_are_boundaries():
    text = "\n".join(f"line {i} with some filler words to make it longer" for i in range(30))
    chunks = chunk_note(text, 200, 0)
    _check_invariants(text, chunks, 200, 0)
    assert all(c.text.endswith("\n") for c in chunks[:-1])


def test_one_long_sentence_is_cut_at_whitespace():
    text = " ".join(f"word{i}" for i in range(200))  # no sentence end
    chunks = chunk_note(text, 120, 0)
    _check_invariants(text, chunks, 120, 0)
    assert all(c.text.endswith(" ") for c in chunks[:-1])  # cut after a space, never inside a word


def test_text_without_any_whitespace_is_hard_cut():
    text = "x" * 1000
    chunks = chunk_note(text, 300, 0)
    _check_invariants(text, chunks, 300, 0)
    assert len(chunks) == 4


@pytest.mark.parametrize("max_chars, overlap", [(0, 0), (100, 100), (100, 150), (100, -1)])
def test_bad_parameters_rejected(max_chars, overlap):
    with pytest.raises(ValueError):
        chunk_note("text", max_chars, overlap)
