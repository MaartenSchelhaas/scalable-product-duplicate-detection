"""
Find duplicate TVs in the test part of every bootstrap, with the fine-tuned embedding model, the off-the-shelf
embedding model (all comparisons only) and MSMP+

clean all products (once)
for each run of RUNS and each linkage of LINKAGES:
    for each bootstrap:
        fit: represent all products and hash them to signatures
        for each r of that run:
            tune: LSH on the tuning products, the setting and epsilon with the best F1 there
            find_duplicates: LSH on the test products, cluster them with that setting and epsilon
            one row with the LSH and clustering scores of the test part

Writes one file per run and linkage to config.PREDICTIONS_DIR, e.g. msmp_plus_average_scores.csv, with one row per
bootstrap and r.
"""

import itertools
import time

import pandas as pd

from scalable_product_duplicate_detection import config
from scalable_product_duplicate_detection.bootstrap import load_split
from scalable_product_duplicate_detection.data import PreparedProduct, load_products, prepare
from scalable_product_duplicate_detection.embedding.method import EmbeddingMethod
from scalable_product_duplicate_detection.msmp_plus.method import MsmpPlusMethod
from scalable_product_duplicate_detection.seeds import make_seeds
from scalable_product_duplicate_detection.similarity_method import SimilarityMethod

BOOTSTRAPS = range(1, config.N_BOOTSTRAPS + 1)

# Similarity methods to run: any of "fine_tuned", "off_the_shelf" and "msmp_plus"
RUNS = ["fine_tuned", "off_the_shelf", "msmp_plus"]

# Linkages to run: "average", "single" or both
LINKAGES = ["single", "average"]

R_VALUES_OF_RUN = {
    "fine_tuned": config.R_VALUES,
    # Only all comparisons (r = 1), as a reference for the fine-tuned model
    "off_the_shelf": [1],
    "msmp_plus": config.MSMP_PLUS_R_VALUES,
}


def main() -> None:
    start = time.perf_counter()
    products = prepare(load_products(config.DATA_PATH), config.BRANDS_PATH)
    seeds = make_seeds(config.MASTER_SEED, config.N_BOOTSTRAPS)
    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    # Every combination of run and linkage, each with its own scores file
    for run, linkage in itertools.product(RUNS, LINKAGES):
        scores_path = config.PREDICTIONS_DIR / f"{run}_{linkage}_scores.csv"
        rows = []

        for number in BOOTSTRAPS:
            split = load_split(config.SPLITS_DIR, number)
            similarity_method = _similarity_method(run, products, number, seeds[number - 1])

            print(f"{_elapsed(start)} {run}, {linkage}, bootstrap {number} of {config.N_BOOTSTRAPS}: fit", flush=True)
            similarity_method.fit(split)
            print(f"{_elapsed(start)}     fit done", flush=True)

            for rows_per_band in R_VALUES_OF_RUN[run]:
                row = {"bootstrap": number, "run": run, "linkage": linkage}
                row.update(similarity_method.tune_and_test(split.test, rows_per_band, linkage))
                rows.append(row)

                print(f"{_elapsed(start)}     r = {rows_per_band:2d}: fraction {row['fraction_of_comparisons']:.4f}, "
                      f"PC {row['pair_completeness']:.3f}, F1 {row['f1']:.3f}", flush=True)

            # Rewritten after every bootstrap, so a crash keeps the bootstraps already done
            pd.DataFrame(rows).to_csv(scores_path, index=False)


def _elapsed(start: float) -> str:
    """Minutes since start, as a fixed-width prefix for the progress lines."""
    minutes = (time.perf_counter() - start) / 60
    return f"[{minutes:6.1f} min]"


def _similarity_method(run: str, products: list[PreparedProduct], number: int, seed: int) -> SimilarityMethod:
    """The similarity method of a run for one bootstrap, with the settings of config.

    The fine-tuned run loads the saved model of the bootstrap, or fine-tunes it first if it is missing. The
    off-the-shelf run loads the base model and tunes on all of the training part.
    """
    if run == "fine_tuned":
        similarity_method = EmbeddingMethod(
            products,
            config.EPSILONS,
            base_model_dir=config.BASE_MODEL_DIR,
            model_dir=config.MODELS_DIR / f"bootstrap_{number}",
            fine_tuned=True,
            max_tokens=config.MAX_TOKENS,
            n_bits=config.N_BITS,
            seed=seed,
            epochs=config.FINETUNE_EPOCHS,
            groups_per_batch=config.GROUPS_PER_BATCH,
            batch_size=config.BATCH_SIZE,
            learning_rate=config.LEARNING_RATE,
            warmup_fraction=config.WARMUP_FRACTION,
            temperature=config.TEMPERATURE,
            retrain=False,
        )
    elif run == "off_the_shelf":
        similarity_method = EmbeddingMethod(
            products,
            config.EPSILONS,
            base_model_dir=config.BASE_MODEL_DIR,
            model_dir=config.BASE_MODEL_DIR,
            fine_tuned=False,
            max_tokens=config.MAX_TOKENS,
            n_bits=config.N_BITS,
            seed=seed,
            epochs=config.FINETUNE_EPOCHS,
            groups_per_batch=config.GROUPS_PER_BATCH,
            batch_size=config.BATCH_SIZE,
            learning_rate=config.LEARNING_RATE,
            warmup_fraction=config.WARMUP_FRACTION,
            temperature=config.TEMPERATURE,
            retrain=False,
        )
    else:
        similarity_method = MsmpPlusMethod(
            products,
            config.EPSILONS,
            alphas=config.MSMP_PLUS_ALPHAS,
            gammas=config.MSMP_PLUS_GAMMAS,
            mus=config.MSMP_PLUS_MUS,
            seed=seed,
        )

    return similarity_method


if __name__ == "__main__":
    main()
