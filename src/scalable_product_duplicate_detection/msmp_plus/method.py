"""
The MSMP+ similarity method (Hartveld et al. 2018): minhash signatures of model word vectors for the LSH, and the
MSM distance (van Bezu et al. 2015) between the candidates.
"""

from dataclasses import dataclass

from scalable_product_duplicate_detection.bootstrap import Split
from scalable_product_duplicate_detection.data import PreparedProduct
from scalable_product_duplicate_detection.msmp_plus.minhash import binary_vectors, minhash_signatures
from scalable_product_duplicate_detection.msmp_plus.msm import hybrid_similarity, key_components
from scalable_product_duplicate_detection.msmp_plus.tmwm import title_cosine, title_similarity_below_alpha
from scalable_product_duplicate_detection.similarity_method import SimilarityMethod


@dataclass(frozen=True)
class TitleParts:
    """The title parts of the MSM distance of one pair; they do not depend on alpha, gamma or mu."""

    # Cosine similarity of the cleaned title words
    cosine: float
    # TMWM from line 5 on, the titleSim when the cosine does not exceed alpha
    below_alpha: float


@dataclass(frozen=True)
class KeyParts:
    """The attribute parts of the MSM distance of one pair for one gamma; they do not depend on alpha or mu."""

    avg_sim: float
    mw_perc: float
    # m / minFeatures
    match_share: float


class MsmpPlusMethod(SimilarityMethod):
    """MSMP+ with alpha, gamma and mu tuned on the training part.

    The parts of the distance that do not depend on alpha and mu are stored per pair the first time the pair is
    compared, so every further setting of the grid only combines them.
    """

    def __init__(
        self,
        products: list[PreparedProduct],
        epsilons: list[float],
        alphas: list[float],
        gammas: list[float],
        mus: list[float],
        seed: int,
    ) -> None:
        """
        Args:
            products (list[PreparedProduct]): All products, in load_products order
            epsilons (list[float]): Epsilon grid that tuning searches
            alphas (list[float]): Grid of alpha, the title cosine above which TMWM counts the titles as the same product
            gammas (list[float]): Grid of gamma, the key similarity above which two keys count as the same attribute
            mus (list[float]): Grid of mu, the weight of the title similarity
            seed (int): Seed of this bootstrap, for the minhash functions
        """
        super().__init__(products, epsilons)
        self.alphas = alphas
        self.gammas = gammas
        self.mus = mus
        self.seed = seed

        # Store the similarity parts of pairs, so every setting of the grid reuses them
        self._title_parts: dict[tuple[int, int], TitleParts] = {}
        self._key_parts: dict[tuple[int, int, float], KeyParts] = {}

    def fit(self, split: Split) -> None:
        """Binary model word vectors of every product, minhashed into signatures of half their length."""
        binary = binary_vectors(self.products)
        n_hashes = binary.shape[0] // 2
        self.signature_matrix = minhash_signatures(binary, n_hashes, self.seed)

        self.tuning_indices = split.train

    def distance(self, i: int, j: int) -> float:
        """1 - hSim of products[i] and products[j] under the current alpha, gamma and mu."""
        first, second = min(i, j), max(i, j)
        alpha = self.parameters["alpha"]
        gamma = self.parameters["gamma"]
        mu = self.parameters["mu"]

        title_parts = self._title_parts_of(first, second)

        title_sim = title_parts.below_alpha
        if title_parts.cosine > alpha:
            title_sim = 1.0

        key_parts = self._key_parts_of(first, second, gamma)
        h_sim = hybrid_similarity(title_sim, key_parts.avg_sim, key_parts.mw_perc, key_parts.match_share, mu)
        distance = 1 - h_sim
        return distance

    def parameter_grid(self) -> list[dict]:
        """Every combination of alpha, gamma and mu."""
        grid = []
        for alpha in self.alphas:
            for gamma in self.gammas:
                for mu in self.mus:
                    grid.append({"alpha": alpha, "gamma": gamma, "mu": mu})

        return grid

    def _title_parts_of(self, first: int, second: int) -> TitleParts:
        """The title cosine and TMWM from line 5 on of a pair, computed on the first call."""
        pair = (first, second)
        if pair not in self._title_parts:
            first_title = self.products[first].title
            second_title = self.products[second].title
            cosine = title_cosine(first_title, second_title)
            below_alpha = title_similarity_below_alpha(first_title, second_title, cosine)
            self._title_parts[pair] = TitleParts(cosine, below_alpha)

        return self._title_parts[pair]

    def _key_parts_of(self, first: int, second: int, gamma: float) -> KeyParts:
        """avgSim, mwPerc and m / minFeatures of a pair for gamma, computed on the first call."""
        key = (first, second, gamma)
        if key not in self._key_parts:
            avg_sim, mw_perc, match_share = key_components(
                self.products[first].features, self.products[second].features, gamma
            )
            self._key_parts[key] = KeyParts(avg_sim, mw_perc, match_share)

        return self._key_parts[key]
