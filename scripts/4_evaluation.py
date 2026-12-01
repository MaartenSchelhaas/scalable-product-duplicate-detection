"""
Show the results of script 3 for LINKAGE: the mean over the bootstraps per run and r, the F1 of every run near a few
fractions of comparisons, and one figure of pair quality, pair completeness, F1* and F1 against the fraction of
comparisons for the fine-tuned run and our MSMP+ reproduction, with published F1 as reference points

Reads the scores file of every run of LABEL_OF_RUN with LINKAGE from config.PREDICTIONS_DIR. Writes the tables
mean_per_r_{LINKAGE}.csv and f1_at_fractions_{LINKAGE}.csv to config.TABLES_DIR, and the figure to config.FIGURES_DIR.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scalable_product_duplicate_detection import config

# Linkage of the results to show, one that script 3 ran: "average" or "single"
LINKAGE = "average"

TITLE_OF_METRIC = {
    "pair_quality": "Pair quality",
    "pair_completeness": "Pair completeness",
    "f1_star": "F1*",
    "f1": "F1",
}

# The runs of the figure, with their labels
LABEL_OF_RUN = {
    "fine_tuned": "fine-tuned embeddings",
    "msmp_plus": "MSMP+, reproduction",
}

# Published F1 drawn as reference points: (label, fraction of comparisons, F1, marker)
PUBLISHED_F1 = [
    ("MSM, van Bezu et al.", 1.0, 0.475, "s"),
    ("MSM, as reported by Hartveld et al.", 1.0, 0.525, "D"),
    ("MSMP+, Hartveld et al.", 0.05, 0.49, "^"),
]

# Font size of the legend below the figure
LEGEND_FONT_SIZE = 11

# Fractions of comparisons for the table; per run the r with the closest mean fraction is reported
TABLE_FRACTIONS = [1.0, 0.05, 0.005]


def main() -> None:
    scores_of_runs = []
    for run in LABEL_OF_RUN:
        scores_of_runs.append(pd.read_csv(config.PREDICTIONS_DIR / f"{run}_{LINKAGE}_scores.csv"))
    scores = pd.concat(scores_of_runs, ignore_index=True)

    # The fraction is averaged too, so every r becomes one point of the mean curve
    columns = ["b", "t", "fraction_of_comparisons", "pair_quality", "pair_completeness", "f1_star", "epsilon",
               "precision", "recall", "f1"]
    grouped = scores.groupby(["run", "r"])
    mean_per_r = grouped[columns].mean().reset_index()
    mean_per_r["f1_sd"] = grouped["f1"].std().to_numpy()

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    mean_per_r_path = config.TABLES_DIR / f"mean_per_r_{LINKAGE}.csv"
    mean_per_r.to_csv(mean_per_r_path, index=False)

    f1_at_fractions = _f1_at_fractions(mean_per_r)
    f1_at_fractions_path = config.TABLES_DIR / f"f1_at_fractions_{LINKAGE}.csv"
    f1_at_fractions.to_csv(f1_at_fractions_path, index=False)

    figure, axes = plt.subplots(1, 4, figsize=(16, 4))

    for axis, (metric, title) in zip(axes, TITLE_OF_METRIC.items()):
        for run, label in LABEL_OF_RUN.items():
            curve = mean_per_r[mean_per_r["run"] == run]
            axis.plot(curve["fraction_of_comparisons"], curve[metric], marker=".", label=label)

        axis.set_xscale("log")
        axis.set_xlabel("fraction of comparisons")
        axis.set_title(title)

    f1_axis = axes[-1]
    for label, fraction, f1, marker in PUBLISHED_F1:
        f1_axis.scatter(fraction, f1, marker=marker, color="black", zorder=3, label=f"{label}, published")
    # One legend in a row below all panels, as it is too wide for a corner of one panel
    handles, labels = f1_axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=LEGEND_FONT_SIZE, frameon=False,
                  columnspacing=1.2, handlelength=1.5)

    # Leave room at the bottom for the legend
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure_path = config.FIGURES_DIR / f"metrics_vs_fraction_{LINKAGE}_log.png"
    figure.savefig(figure_path, dpi=200)
    plt.close(figure)

    print(f1_at_fractions.round(3).to_string(index=False))
    print(f"tables: {mean_per_r_path}, {f1_at_fractions_path}")
    print(f"figure: {figure_path}")


def _f1_at_fractions(mean_per_r: pd.DataFrame) -> pd.DataFrame:
    """Per run and fraction of TABLE_FRACTIONS the row of the r whose mean fraction is closest."""
    rows = []
    for run in mean_per_r["run"].unique():
        curve = mean_per_r[mean_per_r["run"] == run]
        fractions = curve["fraction_of_comparisons"].to_numpy()

        for target in TABLE_FRACTIONS:
            # Position, not label, of the closest r within curve
            position = int(np.abs(fractions - target).argmin())
            row = curve.iloc[position]
            rows.append({
                "run": run,
                "target_fraction": target,
                "r": row["r"],
                "fraction_of_comparisons": row["fraction_of_comparisons"],
                "f1": row["f1"],
                "f1_sd": row["f1_sd"],
            })

    f1_at_fractions = pd.DataFrame(rows)
    return f1_at_fractions


if __name__ == "__main__":
    main()
