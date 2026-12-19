from typing import List, Generator, Dict, Any, Optional
from dataclasses import dataclass
import re


@dataclass
class Chunk:
    text: str
    start: int
    end: int


def fixed_size_chunks(text: str, size: int = 512, overlap: int = 128) -> Generator[Chunk, None, None]:
    """
    Yield fixed-size chunks from text with specified character overlap.
    """
    if not text:
        return
    if size <= 0:
        raise ValueError("Chunk size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("Overlap must be non-negative and less than size")

    step = size - overlap
    text_len = len(text)
    start = 0

    while start < text_len:
        end = min(start + size, text_len)
        yield Chunk(text=text[start:end], start=start, end=end)
        if end == text_len:
            break
        start += step


def chunk_whitespace(text: str) -> List[Chunk]:
    """
    Split text into chunks by whitespace blocks.
    """
    if not text:
        return []
    chunks = []
    for match in re.finditer(r'\S+', text):
        chunks.append(Chunk(text=match.group(0), start=match.start(), end=match.end()))
    return chunks


def count_words(text: str) -> int:
    """
    Count words in text by whitespace splitting.
    """
    if not text:
        return 0
    return len(text.strip().split())


def count_sentences(text: str) -> int:
    """
    Count approximate sentences using basic sentence-ending punctuation.
    """
    if not text:
        return 0
    sentences = re.split(r'[.!?]+', text.strip())
    return len([s for s in sentences if s.strip()])


def count_paragraphs(text: str) -> int:
    """
    Count paragraphs separated by blank lines.
    """
    if not text:
        return 0
    paragraphs = re.split(r'\n\s*\n', text.strip())
    return len([p for p in paragraphs if p.strip()])


def count_lines(text: str) -> int:
    """
    Count line breaks in text.
    """
    if not text:
        return 0
    return len(text.splitlines())


def count_tokens(text: str) -> int:
    """
    Approximate token count by word splitting.
    """
    return count_words(text)


def chunk_stats(chunks: List[Chunk]) -> Dict[str, Any]:
    """
    Summarize chunk statistics.
    """
    if not chunks:
        return {
            "num_chunks": 0,
            "avg_chunk_size_chars": 0.0,
            "min_chunk_size_chars": 0,
            "max_chunk_size_chars": 0,
            "avg_chunk_size_words": 0.0,
            "min_chunk_size_words": 0,
            "max_chunk_size_words": 0,
        }

    char_sizes = [len(c.text) for c in chunks]
    word_sizes = [count_words(c.text) for c in chunks]

    return {
        "num_chunks": len(chunks),
        "avg_chunk_size_chars": sum(char_sizes) / len(chunks),
        "min_chunk_size_chars": min(char_sizes),
        "max_chunk_size_chars": max(char_sizes),
        "avg_chunk_size_words": sum(word_sizes) / len(chunks),
        "min_chunk_size_words": min(word_sizes),
        "max_chunk_size_words": max(word_sizes),
    }


def batch_count_tokens(texts: List[str]) -> List[int]:
    """
    Count approximate tokens for each text in a batch.
    """
    return [count_tokens(t) if t is not None else 0 for t in texts]


def batch_count_sentences(texts: List[str]) -> List[int]:
    """
    Count the number of sentences in each string in a batch.
    Args:
        texts (list of str): List of input strings.
    Returns:
        list of int: Number of sentences for each string.
    Example:
        >>> batch_count_sentences(["This is one. This is two!", "No punctuation", "Question?"])
        [2, 1, 1]
    """
    return [count_sentences(t) if t is not None else 0 for t in texts]


def batch_count_uppercase(texts: List[str]) -> List[int]:
    """
    Count the number of uppercase letters in each string in a batch.
    Args:
        texts (list of str): List of input strings.
    Returns:
        list of int: Number of uppercase letters for each string.
    Example:
        >>> batch_count_uppercase(['abcDEF', 'ALLUP', 'mixedCase', '', None])
        [3, 5, 1, 0, 0]
    """
    from src.utils import count_uppercase
    return [count_uppercase(t) if t is not None else 0 for t in texts]


def batch_count_lowercase(texts: List[str]) -> List[int]:
    """
    Count the number of lowercase letters in each string in a batch.
    Args:
        texts (list of str): List of input strings.
    Returns:
        list of int: Number of lowercase letters for each string.
    Example:
        >>> batch_count_lowercase(['abcDEF', 'ALLUP', 'mixedCase', '', None])
        [3, 0, 5, 0, 0]
    """
    from src.utils import count_lowercase
    return [count_lowercase(t) if t is not None else 0 for t in texts]


def batch_count_whitespace(texts: List[str]) -> List[int]:
    """
    Count the number of whitespace characters in each string in a batch.
    Args:
        texts (list of str): List of input strings.
    Returns:
        list of int: Number of whitespace characters for each string.
    Example:
        >>> batch_count_whitespace(["a b", "\t\n ", "None", "", None])
        [1, 3, 0, 0, 0]
    """
    from src.utils import count_whitespace
    return [count_whitespace(t) if t is not None else 0 for t in texts]


def batch_count_punctuation(texts: List[str]) -> List[int]:
    """
    Count the number of punctuation characters in each string in a batch.
    Args:
        texts (list of str): List of input strings.
    Returns:
        list of int: Number of punctuation characters for each string.
    Example:
        >>> batch_count_punctuation(["Hello, world!", "No punct", "Wait..."])
        [2, 0, 3]
    """
    from src.utils import count_punctuation
    return [count_punctuation(t) if t is not None else 0 for t in texts]


def batch_count_digits(texts: List[str]) -> List[int]:
    """
    Count the number of digit characters in each string in a batch.
    Args:
        texts (list of str): List of input strings.
    Returns:
        list of int: Number of digit characters for each string.
    Example:
        >>> batch_count_digits(["abc123DEF4", "no digits", "99"])
        [4, 0, 2]
    """
    from src.utils import count_digits
    return [count_digits(t) if t is not None else 0 for t in texts]
