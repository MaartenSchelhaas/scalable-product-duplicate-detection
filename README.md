# scalable-product-duplicate-detection

Find the product descriptions from different web shops that describe the same TV, without comparing every pair.
Each product's title and attributes are embedded with a sentence embedding model (bge-small-en-v1.5), fine-tuned with a
supervised contrastive loss on known duplicates. Random-hyperplane LSH on these embeddings proposes candidate pairs,
and hierarchical clustering of the candidates gives the duplicates.

As a benchmark, MSMP+ (Hartveld et al. 2018) is reimplemented: model words, minhash LSH and the MSM similarity.
Averaged over 5 bootstraps, the fine-tuned embeddings with average linkage reach an F1 of 0.56 with all comparisons,
0.55 at 6% and still 0.55 at 0.2% of the comparisons. Our MSMP+ reimplementation with single linkage reaches 0.33 at
92% and 0.31 at 3% of the comparisons.

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```
uv sync
```

installs all dependencies. Run it with `--extra xpu` instead if your device has an Intel (XPU) graphics card, as the
creator of this repo has:

```
uv sync --extra xpu
```

## Run

Run the scripts in order, e.g. `uv run python scripts/1_make_splits.py`:

| Script                   | Does                                                                              | Writes                                           |
| ------------------------ | --------------------------------------------------------------------------------- | ------------------------------------------------ |
| `0_download_model.py`  | Downloads the base embedding model                                                | `models/bge-small-en-v1.5/`                    |
| `1_make_splits.py`     | Draws the bootstraps; the out-of-bag products are the test part                   | `results/splits/`                              |
| `2_finetune.py`        | Fine-tunes the model on every bootstrap (about 2 hours for all 5 on a laptop GPU) | `models/bootstrap_<n>/`, `results/finetune/` |
| `3_find_duplicates.py` | LSH, tuning and clustering per method and linkage over a range of r                | `results/predictions/`                         |
| `4_evaluation.py`      | Mean scores over the bootstraps and the figure                                    | `results/tables/`, `results/figures/`        |

Settings live in `src/scalable_product_duplicate_detection/config.py`. What to run is set at the top of the scripts:
`RUNS` and `LINKAGES` in script 3, and the curves of the figure in `CURVES` and `REFERENCE_LINES` in script 4.

## Structure

```
src/scalable_product_duplicate_detection/
    data.py                 loading, cleaning, brand extraction, serialization
    bootstrap.py            bootstrap and fine-tune/validation splits
    lsh.py                  banding of a signature matrix into candidate pairs
    clustering.py           hierarchical clustering with the MSM merge rule
    evaluation.py           pair quality, pair completeness, F1* and F1
    similarity_method.py    base class: fit, tune on the training part, test
    embedding/              fine-tuning, embedding and random-hyperplane signatures
    msmp_plus/              model words, minhash signatures, TMWM and MSM
scripts/                    0 to 4 above
```

## Adding a similarity method

Both methods are subclasses of `SimilarityMethod` in `similarity_method.py`, which does the LSH banding, the tuning on
the training part and the clustering of the test part the same way for every method. A new method implements three
methods:

- `fit(split)`: learn from the training part if needed, then set `signature_matrix` (one column per product) and
  `tuning_indices`
- `distance(i, j)`: the distance between two products
- `parameter_grid()`: the settings to tune besides epsilon, `[{}]` if there are none

Then add it to `RUNS`, `R_VALUES_OF_RUN` and `_similarity_method` in script 3.
