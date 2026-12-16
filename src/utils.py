"""
General utility functions for text processing and batch operations.
"""
import string


def flatten(container):
    """
    Flatten a nested list or iterable of depth 1 or 2 into a flat list.
    """
    flat = []
    for item in container:
        if isinstance(item, list):
            flat.extend(item)
        else:
            flat.append(item)
    return flat


def normalize_text(text):
    """
    Normalize text by converting to lowercase and collapsing whitespace.
    """
    if not text:
        return ""
    return " ".join(text.split())


def batch_is_empty(texts):
    """
    Check if strings in a batch are empty or contain only whitespace.
    """
    return [not bool(t and t.strip()) if t is not None else True for t in texts]


def batch_strip(texts):
    """
    Strip leading/trailing whitespace from each string in a batch.
    """
    return [t.strip() if t is not None else "" for t in texts]


def count_substring(text, substring):
    """
    Count the number of times a substring appears in a text string.
    Args:
        text (str): Input string
        substring (str): Substring to count
    Returns:
        int: Number of occurrences
    Example:
        >>> count_substring('banana', 'an')
        2
    """
    if not text or not substring:
        return 0
    return str(text).count(substring)


def batch_count_substring(texts, substring):
    """
    Count occurrences of a substring for each text in a batch.
    Args:
        texts (list of str): List of input strings.
        substring (str): Substring to count.
    Returns:
        list of int: Number of occurrences for each text.
    Example:
        >>> batch_count_substring(['banana', 'bandana', 'an'], 'an')
        [2, 2, 1]
    """
    return [count_substring(t, substring) if t is not None else 0 for t in texts]


def count_lowercase(text):
    """
    Count the number of lowercase letters in a string.
    Args:
        text (str): Input string
    Returns:
        int: Number of lowercase letters
    Example:
        >>> count_lowercase('abcDEF')
        3
    """
    if not text:
        return 0
    return sum(1 for c in text if c.islower())


def batch_count_lowercase(texts):
    """
    Count the number of lowercase letters in each string in a batch.
    Args:
        texts (list of str): List of input strings.
    Returns:
        list of int: Number of lowercase letters for each string.
    Example:
        >>> batch_count_lowercase(['abcDEF', 'ALLUP', 'mixedCase'])
        [3, 0, 5]
    """
    return [count_lowercase(t) if t is not None else 0 for t in texts]


def count_uppercase(text):
    """
    Count the number of uppercase letters in a string.
    Args:
        text (str): Input string
    Returns:
        int: Number of uppercase letters
    Example:
        >>> count_uppercase('abcDEF')
        3
    """
    if not text:
        return 0
    return sum(1 for c in text if c.isupper())


def batch_count_uppercase(texts):
    """
    Count the number of uppercase letters in each string in a batch.
    Args:
        texts (list of str): List of input strings.
    Returns:
        list of int: Number of uppercase letters for each string.
    Example:
        >>> batch_count_uppercase(['abcDEF', 'ALLUP', 'mixedCase'])
        [3, 5, 1]
    """
    return [count_uppercase(t) if t is not None else 0 for t in texts]


def count_digits(text):
    """
    Count the number of numeric digits in a string.
    Args:
        text (str): Input string
    Returns:
        int: Number of numeric digits (0-9)
    Example:
        >>> count_digits('abc123DEF4')
        4
    """
    if not text:
        return 0
    return sum(1 for c in str(text) if c.isdigit())


def batch_count_digits(texts):
    """
    Count the number of numeric digits in each string in a batch.
    Args:
        texts (list of str): List of input strings.
    Returns:
        list of int: Number of digits for each string.
    Example:
        >>> batch_count_digits(['abc123DEF4', 'no digits', '99'])
        [4, 0, 2]
    """
    return [count_digits(t) if t is not None else 0 for t in texts]


def count_punctuation(text):
    """
    Count the number of punctuation characters in a string.
    Args:
        text (str): Input string
    Returns:
        int: Number of punctuation characters
    Example:
        >>> count_punctuation('Hello, world!')
        2
    """
    if not text:
        return 0
    return sum(1 for c in str(text) if c in string.punctuation)


def batch_count_punctuation(texts):
    """
    Count the number of punctuation characters in each string in a batch.
    Args:
        texts (list of str): List of input strings.
    Returns:
        list of int: Number of punctuation characters for each string.
    Example:
        >>> batch_count_punctuation(['Hello, world!', 'No punct', None])
        [2, 0, 0]
    """
    return [count_punctuation(t) if t is not None else 0 for t in texts]


def count_whitespace(text):
    """
    Count the number of whitespace characters in a string.
    Args:
        text (str): Input string
    Returns:
        int: Number of whitespace characters (spaces, tabs, newlines, etc)
    Example:
        >>> count_whitespace('a b\tc\n')
        3
    """
    if not text:
        return 0
    return sum(1 for c in text if c.isspace())


def batch_count_whitespace(texts):
    """
    Count the number of whitespace characters in each string in a batch.
    Args:
        texts (list of str): List of input strings.
    Returns:
        list of int: Number of whitespace characters for each string.
    Example:
        >>> batch_count_whitespace(['a b', '\t\n ', 'None'])
        [1, 3, 0]
    """
    whitespace_counts = []
    for text in texts:
        if text is not None:
            count = count_whitespace(text)
        else:
            count = 0
        whitespace_counts.append(count)
    return whitespace_counts


def count_newlines(text):
    """
    Count the number of newline ("\n") characters in a string.
    Args:
        text (str): Input string
    Returns:
        int: Number of newlines
    Example:
        >>> count_newlines('a\nb\nc')
        2
    """
    if not text:
        return 0
    return text.count('\n')


def batch_count_newlines(texts):
    """
    Count the number of newline ("\n") characters in each string in a batch.
    Args:
        texts (list of str): List of input strings.
    Returns:
        list of int: Number of newlines for each string.
    Example:
        >>> batch_count_newlines(['a\nb', 'no newlines', '\n\n'])
        [1, 0, 2]
    """
    return [count_newlines(t) if t is not None else 0 for t in texts]
