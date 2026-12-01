"""
The distance of the Multi-component Similarity Method (MSM, van Bezu et al. 2015, Algorithm 1) between two products.
"""

import re
from collections import Counter
from functools import lru_cache

from scalable_product_duplicate_detection.data import PreparedProduct
from scalable_product_duplicate_detection.msmp_plus.model_words import model_words, numeric_words
from scalable_product_duplicate_detection.msmp_plus.tmwm import title_similarity

# Length of a q-gram
Q = 3

# Marks the start and end of a string
PADDING = "\x00"


def msm_distance(
    first: PreparedProduct,
    second: PreparedProduct,
    alpha: float,
    gamma: float,
    mu: float,
) -> float:
    """1 - hSim of two products.

    The same-shop and different-brand rule is applied by the clustering

    Args:
        first (PreparedProduct): One product
        second (PreparedProduct): The other product, from another shop
        alpha (float): Title cosine above which TMWM counts the titles as the same product
        gamma (float): Key similarity above which two keys count as the same attribute
        mu (float): Weight of the title similarity

    Returns:
        float: The distance; it can leave [0, 1] when one key matches several keys, as m then exceeds minFeatures
    """
    avg_sim, mw_perc, match_share = key_components(first.features, second.features, gamma)
    title_sim = title_similarity(first.title, second.title, alpha)
    return 1 - hybrid_similarity(title_sim, avg_sim, mw_perc, match_share, mu)


def key_components(
    first_features: dict[str, str],
    second_features: dict[str, str],
    gamma: float,
) -> tuple[float, float, float]:
    """avgSim, mwPerc and m / minFeatures of two products: everything of hSim except the title.

    Args:
        first_features (dict[str, str]): Attribute keys and values of one product
        second_features (dict[str, str]): Attribute keys and values of the other product
        gamma (float): Key similarity above which two keys count as the same attribute

    Returns:
        tuple[float, float, float]: avgSim, mwPerc and m / minFeatures
    """
    avg_sim, matches, unmatched_values_first, unmatched_values_second = _match_keys(
        first_features, second_features, gamma
    )

    first_model_words = _value_model_words(unmatched_values_first)
    second_model_words = _value_model_words(unmatched_values_second)
    mw_perc = _matching_model_words(first_model_words, second_model_words)

    match_share = _match_share(matches, first_features, second_features)
    return avg_sim, mw_perc, match_share


def _match_share(matches: int, first_features: dict[str, str], second_features: dict[str, str]) -> float:
    """m / minFeatures; 0 if a product has no attributes, as it then has no matches either."""
    min_features = min(len(first_features), len(second_features))
    if min_features == 0:
        return 0.0

    return matches / min_features


def hybrid_similarity(title_sim: float, avg_sim: float, mw_perc: float, match_share: float, mu: float) -> float:
    """hSim: the weighted sum of the attribute parts and the title similarity, without the title if it is -1.

    Args:
        title_sim (float): titleSim from TMWM, -1 if TMWM rejects the titles
        avg_sim (float): avgSim from key_components
        mw_perc (float): mwPerc from key_components
        match_share (float): m / minFeatures from key_components
        mu (float): Weight of the title similarity

    Returns:
        float: hSim
    """
    if title_sim == -1:
        theta1 = match_share
        theta2 = 1 - theta1
        h_sim = theta1 * avg_sim + theta2 * mw_perc
    else:
        theta1 = (1 - mu) * match_share
        theta2 = 1 - mu - theta1
        h_sim = theta1 * avg_sim + theta2 * mw_perc + mu * title_sim

    return h_sim


# Keys and values recur in many products, so every pair of strings is compared once
@lru_cache(maxsize=None)
def _qgram_similarity(first: str, second: str) -> float:
    """q-gram similarity of two strings (calcSim in MSM Algorithm 1).
    Args:
        first (str): One string, e.g. an attribute key
        second (str): The other string

    Returns:
        float: Similarity in [0, 1]; 1 for equal strings
    """
    first_qgrams = _qgrams(first)
    second_qgrams = _qgrams(second)

    # For every q-gram, how much more often it occurs in one string than in the other
    distance = 0
    for qgram in set(first_qgrams) | set(second_qgrams):
        distance += abs(first_qgrams[qgram] - second_qgrams[qgram])

    total = first_qgrams.total() + second_qgrams.total()
    similarity = (total - distance) / total
    return similarity


def _match_keys(
    first_features: dict[str, str],
    second_features: dict[str, str],
    gamma: float,
) -> tuple[float, int, list[str], list[str]]:
    """Compare every attribute key of one product with every key of the other.

    Two keys match if their q-gram similarity exceeds gamma; their values are then compared as well, weighted by the
    key similarity. Keys and values are cleaned for the comparison

    Args:
        first_features (dict[str, str]): Attribute keys and values of one product
        second_features (dict[str, str]): Attribute keys and values of the other product
        gamma (float): Key similarity above which two keys count as the same attribute

    Returns:
        tuple[float, int, list[str], list[str]]: avgSim, the mean value similarity of the matching keys weighted by
        their key similarity (0 without matches); m, the number of matching key pairs (one key can match several keys
        of the other product); and the values of the unmatched keys of both products, to find model words in
    """
    first_cleaned = _cleaned_features(first_features)
    second_cleaned = _cleaned_features(second_features)

    weighted_sum = 0.0  # sim
    total_weight = 0.0  # w
    matches = 0  # m
    unmatched_first = set(first_features)  # nmk_i
    unmatched_second = set(second_features)  # nmk_j

    for first_key, (first_key_cleaned, first_value_cleaned) in first_cleaned.items():
        for second_key, (second_key_cleaned, second_value_cleaned) in second_cleaned.items():
            key_sim = _qgram_similarity(first_key_cleaned, second_key_cleaned)

            # No break after a match, so a key can match several keys
            if key_sim > gamma:
                value_sim = _qgram_similarity(first_value_cleaned, second_value_cleaned)
                weighted_sum += key_sim * value_sim
                total_weight += key_sim
                matches += 1
                unmatched_first.discard(first_key)
                unmatched_second.discard(second_key)

    avg_sim = 0.0
    if total_weight > 0:
        avg_sim = weighted_sum / total_weight

    unmatched_values_first = []
    for key, value in first_features.items():
        if key in unmatched_first:
            unmatched_values_first.append(value)

    unmatched_values_second = []
    for key, value in second_features.items():
        if key in unmatched_second:
            unmatched_values_second.append(value)

    return avg_sim, matches, unmatched_values_first, unmatched_values_second


def _value_model_words(values: list[str]) -> set[str]:
    """Model words in attribute values (exMW in MSM Algorithm 1): the title model words plus plain numbers such as
    "1080", as HSM defines them for values.

    Args:
        values (list[str]): Values of the attributes whose key matched no key of the other product

    Returns:
        set[str]: Model words and numeric words found in any of the values
    """
    words = set()
    for value in values:
        words |= model_words(value)
        words |= numeric_words(value)

    return words


def _matching_model_words(first: set[str], second: set[str]) -> float:
    """Number of model words both products have, divided by the number of model words of the two together
    (mw in MSM Algorithm 1).

    Args:
        first (set[str]): Model words of one product, from _value_model_words
        second (set[str]): Model words of the other product

    Returns:
        float: Share of all model words that both products have; 0 if neither product has model words
    """
    all_words = first | second
    if not all_words:
        return 0.0

    shared_words = first & second
    share = len(shared_words) / len(all_words)
    return share


def _cleaned_features(features: dict[str, str]) -> dict[str, tuple[str, str]]:
    """Per key the cleaned key and cleaned value, cleaned once instead of in every comparison."""
    cleaned = {}
    for key, value in features.items():
        cleaned[key] = (_clean_for_qgrams(key), _clean_for_qgrams(value))

    return cleaned


def _clean_for_qgrams(text: str) -> str:
    """Remove commas, slashes and white space, as MSM does before comparing. Lowercase is done beforehand."""
    return re.sub(r"[,/\s]", "", text)


def _qgrams(text: str) -> Counter[str]:
    """Every q-gram of text padded with Q - 1 dummy characters at both ends, with how often it occurs."""
    padded = PADDING * (Q - 1) + text + PADDING * (Q - 1)

    qgrams: Counter[str] = Counter()
    for start in range(len(padded) - Q + 1):
        qgrams[padded[start : start + Q]] += 1

    return qgrams
