"""
Config file for dataclasses
"""

from pathlib import Path

# config.py sits in src/scalable_product_duplicate_detection/, two folders below the repo root
REPO_PATH = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_PATH / "data" / "TVs-all-merged.json"
BRANDS_PATH = REPO_PATH / "data" / "brands.csv"
SPLITS_DIR = REPO_PATH / "results" / "splits"
FINETUNE_LOG_DIR = REPO_PATH / "results" / "finetune"
PREDICTIONS_DIR = REPO_PATH / "results" / "predictions"
TABLES_DIR = REPO_PATH / "results" / "tables"
FIGURES_DIR = REPO_PATH / "results" / "figures"
MODELS_DIR = REPO_PATH / "models"
BASE_MODEL_DIR = MODELS_DIR / "bge-small-en-v1.5"

MASTER_SEED = 2026
N_BOOTSTRAPS = 5
FINETUNE_FRACTION = 0.8

# Hugging Face name, only used by scripts/0_download_model.py; all other code loads BASE_MODEL_DIR
MODEL_NAME = "BAAI/bge-small-en-v1.5"
MAX_TOKENS = 512

# Fine-tuning
FINETUNE_EPOCHS = 20
GROUPS_PER_BATCH = 10
BATCH_SIZE = 48
LEARNING_RATE = 2e-5
WARMUP_FRACTION = 0.1
TEMPERATURE = 0.07

# LSH: r is the only knob, b = N_BITS // r
N_BITS = 256
R_VALUES = list(range(1, 41))

# MSMP+: about 2000 minhashes; from r = 12 on fewer than 0.03% of the pairs are candidates
MSMP_PLUS_R_VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20]

# MSMP+ grid, tuned per r on the training part
MSMP_PLUS_ALPHAS = [0.6, 0.7, 0.8, 0.9]
MSMP_PLUS_GAMMAS = [0.6, 0.7, 0.8, 0.9]
MSMP_PLUS_MUS = [0.3, 0.5, 0.7, 0.9]

# Clustering
EPSILONS = [step / 100 for step in range(101)]