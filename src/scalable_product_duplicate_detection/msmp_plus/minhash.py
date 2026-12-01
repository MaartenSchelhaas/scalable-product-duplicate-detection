"""
The MSMP+ signatures (Hartveld et al. 2018, Sect. 3.2 and 3.3): binary model word vectors, minhashed into the
signature matrix for the LSH in lsh.py.
"""

import math

import numpy as np

from scalable_product_duplicate_detection.data import PreparedProduct
from scalable_product_duplicate_detection.msmp_plus.model_words import decimal_words, model_words


def binary_vectors(products: list[PreparedProduct]) -> np.ndarray:
    """Binary vector of every product (MSMP+ Algorithm 1).

    MW holds the model words of every title and the decimal words of every value. The bit of word w is 1 if w is a
    model word of the title, a title word in MW that is a model word of one of the values, or a decimal word of one
    of the values.

    Args:
        products (list[PreparedProduct]): All products, in load_products order

    Returns:
        np.ndarray: Boolean matrix (number of words in MW, number of products), row k belongs to the k-th word of MW
        in sorted order and column i to products[i]
    """
    title_vocabulary = set()
    value_vocabulary = set()
    for product in products:
        title_vocabulary |= model_words(product.title)
        for value in product.features.values():
            value_vocabulary |= decimal_words(value)

    row_of_word = {}
    for row, word in enumerate(sorted(title_vocabulary | value_vocabulary)):
        row_of_word[word] = row

    binary = np.zeros((len(row_of_word), len(products)), dtype=bool)
    for column, product in enumerate(products):
        words = model_words(product.title)
        for value in product.features.values():
            words |= model_words(value) & title_vocabulary
            words |= decimal_words(value)

        for word in words:
            binary[row_of_word[word], column] = True

    return binary


def minhash_signatures(binary: np.ndarray, n_hashes: int, seed: int) -> np.ndarray:
    """Minhash signature of every product, with h(x) = (a + bx) mod p as random permutation of the rows (MSMP+ Eq. 1).

    p is the smallest prime above the number of rows, so with b between 1 and p - 1 every h gives each row its own
    position.

    Args:
        binary (np.ndarray): Boolean matrix (rows, products) from binary_vectors
        n_hashes (int): Number of hash functions, the length of each signature
        seed (int): Seed of a and b

    Returns:
        np.ndarray: Integer signature matrix (n_hashes, number of products); entry (k, i) is the smallest h_k over
        the rows where products[i] has a 1
    """
    n_rows, n_products = binary.shape
    prime = _next_prime(n_rows)

    rng = np.random.default_rng(seed)
    a = rng.integers(0, prime, size=n_hashes)
    b = rng.integers(1, prime, size=n_hashes)

    # Entry (k, x) is h_k(x), the position of row x in permutation k
    rows = np.arange(n_rows)
    hashes = (a[:, None] + b[:, None] * rows[None, :]) % prime

    signature_matrix = np.empty((n_hashes, n_products), dtype=np.int64)
    for column in range(n_products):
        ones = np.flatnonzero(binary[:, column])
        if ones.size == 0:
            raise ValueError(f"product {column} has no model words, so it has no minhash")

        signature_matrix[:, column] = hashes[:, ones].min(axis=1)

    return signature_matrix


def _next_prime(number: int) -> int:
    """The smallest prime larger than number."""
    candidate = number + 1
    while True:
        is_prime = candidate >= 2
        for divisor in range(2, math.isqrt(candidate) + 1):
            if candidate % divisor == 0:
                is_prime = False
                break

        if is_prime:
            return candidate

        candidate += 1
