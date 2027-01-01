import pytest
from src.chunker import (
    Chunk,
    fixed_size_chunks,
    chunk_whitespace,
    count_words,
    count_sentences,
    count_paragraphs,
    count_lines,
)


def test_fixed_size_chunks_basic():
    text = "abcdefghij"
    chunks = list(fixed_size_chunks(text, size=4, overlap=1))
    assert len(chunks) == 3
    assert chunks[0] == Chunk(text="abcd", start=0, end=4)
    assert chunks[1] == Chunk(text="defg", start=3, end=7)
    assert chunks[2] == Chunk(text="ghij", start=6, end=10)


def test_fixed_size_chunks_empty():
    assert list(fixed_size_chunks("")) == []


def test_fixed_size_chunks_invalid_args():
    with pytest.raises(ValueError):
        list(fixed_size_chunks("hello", size=0))
    with pytest.raises(ValueError):
        list(fixed_size_chunks("hello", size=5, overlap=5))


def test_chunk_whitespace():
    text = "hello   world\n\tpytest"
    chunks = chunk_whitespace(text)
    assert len(chunks) == 3
    assert [c.text for c in chunks] == ["hello", "world", "pytest"]
    assert chunks[0].start == 0
    assert chunks[0].end == 5


def test_count_utils():
    text = "Hello world. This is a test.\n\nSecond paragraph."
    assert count_words(text) == 8
    assert count_sentences(text) == 3
    assert count_paragraphs(text) == 2
    assert count_lines(text) == 3


def test_count_utils_empty():
    assert count_words("") == 0
    assert count_sentences("") == 0
    assert count_paragraphs("") == 0
    assert count_lines("") == 0
