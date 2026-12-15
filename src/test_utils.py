import pytest
from src.utils import (
    flatten,
    normalize_text,
    batch_is_empty,
    batch_count_substring,
    batch_count_lowercase,
    batch_count_uppercase,
    batch_count_digits,
    batch_count_whitespace,
    batch_count_newlines,
    batch_strip,
)


def test_flatten_basic():
    assert flatten([[1, 2], [3], 4]) == [1, 2, 3, 4]
    assert flatten([[], 1, 2]) == [1, 2]
    assert flatten([1, 2, 3]) == [1, 2, 3]
    assert flatten([["a", "b"], ["c"], "d"]) == ["a", "b", "c", "d"]

def test_flatten_nested_lists():
    assert flatten([[1, [2, 3]], [4], 5]) == [1, [2, 3], 4, 5]
    assert flatten([[[], []], [1], 2]) == [1, 2]

def test_normalize_text_basic():
    assert normalize_text("  HeLLo   WoRLd  ") == "hello world"
    assert normalize_text("\tTabs\nNewlines\t  ") == "tabs newlines"
    assert normalize_text("Word   Word") == "word word"
    assert normalize_text("") == ""

def test_batch_is_empty():
    batch = ["", "   ", "hello", None, "\n"]
    expected = [True, True, False, True, True]
    assert batch_is_empty(batch) == expected

def test_batch_count_substring():
    texts = ["banana", "bandana", "an", "", None]
    result = batch_count_substring(texts, "an")
    assert result == [2, 2, 1, 0, 0]


def test_batch_count_lowercase():
    texts = ["abcDEF", "ALLUP", "mixedCase", "", None]
    expected = [3, 0, 5, 0, 0]
    assert batch_count_lowercase(texts) == expected


def test_batch_count_uppercase():
    texts = ["abcDEF", "ALLUP", "mixedCase", "", None]
    expected = [3, 5, 1, 0, 0]
    assert batch_count_uppercase(texts) == expected


def test_batch_count_digits():
    texts = ["abc123DEF4", "no digits", "99", "", None]
    expected = [4, 0, 2, 0, 0]
    assert batch_count_digits(texts) == expected


def test_batch_count_whitespace():
    texts = ["a b", "\t\n ", "None", "", None]
    expected = [1, 3, 0, 0, 0]
    assert batch_count_whitespace(texts) == expected


def test_batch_count_newlines():
    texts = ["a\nb", "no newlines", "\n\n", "", None]
    expected = [1, 0, 2, 0, 0]
    assert batch_count_newlines(texts) == expected


def test_batch_strip():
    texts = ["  leading", "trailing  ", " both ", "no_whitespace", "\t tabbed\n"]
    expected = ["leading", "trailing", "both", "no_whitespace", "tabbed"]
    assert batch_strip(texts) == expected
