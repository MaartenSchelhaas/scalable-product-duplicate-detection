"""
The Title Model Words Method: the title similarity of two
products that MSM uses as titleSim.
"""

import math

from rapidfuzz.distance import Levenshtein

from scalable_product_duplicate_detection.msmp_plus.model_words import model_words

# Normalised Levenshtein distance below which two non-numeric parts count as approximately the same (MSM Sect. 2)
APPROXIMATELY_SAME = 0.5

# Weight of the title cosine against avgLvSim (Vandic's beta) and of avgLvSimMW against the result (Vandic's delta),
# fixed at Vandic's optimum (Sect. 5.1); MSM does not mention them
COSINE_WEIGHT = 0.10
MODEL_WORD_WEIGHT = 0.40

# Vandic replaces these words and characters in a title with a space before comparing
NOISE_WORDS = {"and", "or"}
NOISE_CHARACTERS = ("&", "/", "-")


def title_similarity(first_title: str, second_title: str, alpha: float) -> float:
    """titleSim of MSM: TMWM (Vandic Algorithm 1) returning a similarity instead of a yes or no (MSM Sect. 3.2).

    Args:
        first_title (str): Title of one product
        second_title (str): Title of the other product
        alpha (float): Cosine similarity of the titles above which they count as the same product

    Returns:
        float: 1 if the cosine exceeds alpha; else title_similarity_below_alpha
    """
    cosine = title_cosine(first_title, second_title)
    if cosine > alpha:
        return 1.0

    return title_similarity_below_alpha(first_title, second_title, cosine)


def title_cosine(first_title: str, second_title: str) -> float:
    """Cosine similarity of the cleaned title words (Vandic Algorithm 1, line 2)."""
    return _cosine(_title_words(first_title), _title_words(second_title))


def title_similarity_below_alpha(first_title: str, second_title: str, cosine: float) -> float:
    """TMWM from line 5 on, for titles whose cosine does not exceed alpha.

    Args:
        first_title (str): Title of one product
        second_title (str): Title of the other product
        cosine (float): title_cosine of the two titles

    Returns:
        float: -1 if two model words have approximately the same non-numeric part but different numbers; else the
        final similarity
    """
    first_words = _title_words(first_title)
    second_words = _title_words(second_title)

    # Lines 5 and 6; from the uncleaned title, as Vandic's Table 1 keeps "BD-P1600" whole
    first_model_words = model_words(first_title)
    second_model_words = model_words(second_title)

    conflict = False
    match = False
    for first in sorted(first_model_words):
        for second in sorted(second_model_words):
            approximately_same, numbers_equal = _compare_model_words(first, second)

            if approximately_same and not numbers_equal:
                conflict = True
            if approximately_same and numbers_equal:
                match = True

    # Lines 7 to 9: e.g. "32inch" and "40inch", different products
    if conflict:
        return -1.0

    similarity = COSINE_WEIGHT * cosine + (1 - COSINE_WEIGHT) * _avg_lv_sim(first_words, second_words)

    if match:
        model_word_similarity = _avg_lv_sim_mw(first_model_words, second_model_words)
        similarity = MODEL_WORD_WEIGHT * model_word_similarity + (1 - MODEL_WORD_WEIGHT) * similarity

    return similarity


def _title_words(title: str) -> set[str]:
    """The words of a title after Vandic's cleaning: "&", "/" and "-" become spaces, "and" and "or" are dropped."""
    for character in NOISE_CHARACTERS:
        title = title.replace(character, " ")

    words = set()
    for word in title.split():
        if word not in NOISE_WORDS:
            words.add(word)

    return words


def _cosine(first_words: set[str], second_words: set[str]) -> float:
    """Cosine similarity of two word sets (Vandic Eq. 2)."""
    if not first_words or not second_words:
        return 0.0

    shared_words = len(first_words & second_words)
    first_length = math.sqrt(len(first_words))
    second_length = math.sqrt(len(second_words))

    cosine = shared_words / (first_length * second_length)
    return cosine


def _avg_lv_sim(first_words: set[str], second_words: set[str]) -> float:
    """avgLvSim (Vandic Eq. 3): the mean of 1 - normalized Levenshtein distance over all word pairs, weighted by pair
    length."""
    pairs = []
    for first in sorted(first_words):
        for second in sorted(second_words):
            pairs.append((first, second))

    return _length_weighted_similarity(pairs)


def _avg_lv_sim_mw(first_model_words: set[str], second_model_words: set[str]) -> float:
    """avgLvSimMW (Vandic Eq. 4): as _avg_lv_sim, over the model word pairs with approximately the same non-numeric
    part and equal numbers only."""
    pairs = []
    for first in sorted(first_model_words):
        for second in sorted(second_model_words):
            approximately_same, numbers_equal = _compare_model_words(first, second)

            if approximately_same and numbers_equal:
                pairs.append((first, second))

    return _length_weighted_similarity(pairs)


def _length_weighted_similarity(pairs: list[tuple[str, str]]) -> float:
    """Sum of (1 - normalized Levenshtein distance (Vandic Eq. 1)) * (length of both words) over the pairs, divided by
    the summed lengths. 0 without pairs."""
    weighted_sum = 0.0
    total_length = 0

    for first, second in pairs:
        length = len(first) + len(second)
        weighted_sum += (1 - Levenshtein.normalized_distance(first, second)) * length
        total_length += length

    if total_length == 0:
        return 0.0

    return weighted_sum / total_length


def _compare_model_words(first: str, second: str) -> tuple[bool, bool]:
    """Whether the non-numeric parts of two model words are approximately the same, by their normalized Levenshtein
    distance (Vandic Eq. 1), and whether the numeric parts are equal.

    """
    first_numeric, first_non_numeric = _split_model_word(first)
    second_numeric, second_non_numeric = _split_model_word(second)

    approximately_same = Levenshtein.normalized_distance(first_non_numeric, second_non_numeric) < APPROXIMATELY_SAME
    numbers_equal = first_numeric == second_numeric
    return approximately_same, numbers_equal


def _split_model_word(word: str) -> tuple[str, str]:
    """The digits of word and its other characters, each in their original order."""
    numeric = ""
    non_numeric = ""

    for character in word:
        if character.isdigit():
            numeric += character
        else:
            non_numeric += character

    return numeric, non_numeric
