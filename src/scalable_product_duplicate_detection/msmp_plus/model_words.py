"""
Model words: words that mix digits with letters or punctuation, e.g. "720p", "60hz", "un46es6580", "19.1lbs".
"""

import re

# MSMP+ Sect. 3.2 (taken from MSM): at least two of the types alphanumeric, numeric and special character
MODEL_WORD = re.compile(r"[a-zA-Z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-zA-Z0-9]*")

# Only digits, with an optional decimal part: "1080" and "41.7", not "32inch"
NUMERIC_WORD = re.compile(r"[0-9]+(\.[0-9]+)?")

# MSMP+ Sect. 3.2 for values: a decimal number, optionally followed by letters: "20.8lbs" and "20.8"
VALUE_MODEL_WORD = re.compile(r"^\d+(\.\d+)?[a-zA-Z]+$|^\d+(\.\d+)?$")


def model_words(text: str) -> set[str]:
    """Every match of MODEL_WORD in the words of text."""
    words = set()
    for token in _tokens(text):
        for match in MODEL_WORD.finditer(token):
            words.add(match.group(0))

    return words


def numeric_words(text: str) -> set[str]:
    """Every word of text that is a number as a whole."""
    words = set()
    for token in _tokens(text):
        if NUMERIC_WORD.fullmatch(token):
            words.add(token)

    return words


def decimal_words(text: str) -> set[str]:
    """Every whitespace-separated word of text that matches VALUE_MODEL_WORD, with its letters deleted (MSMP+
    Sect. 3.2): "20.8lbs" and "20.8" both give "20.8"."""
    words = set()
    for word in text.split():
        if VALUE_MODEL_WORD.match(word):
            words.add(re.sub(r"[a-zA-Z]+$", "", word))

    return words


def _tokens(text: str) -> list[str]:
    """The words of text with brackets, quotes and sentence punctuation stripped from both ends:
    "(16.9lbs." becomes "16.9lbs" and "60," becomes "60"."""
    # HSM matches "16.9lbs" in "(16.9lbs. without)"; "%", "$" and "°" stay, as they belong to the word
    edge_characters = "()[]{}\"',.;:!?"

    tokens = []
    for word in text.split():
        token = word.strip(edge_characters)
        if token:
            tokens.append(token)

    return tokens
