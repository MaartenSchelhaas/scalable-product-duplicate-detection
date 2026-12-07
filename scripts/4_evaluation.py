"""
Show the results of script 3: the mean over the bootstraps per run, linkage and r, the F1 of every curve near a few
fractions of comparisons, and one figure of pair quality, pair completeness, F1* and F1 against the fraction of
comparisons, with the off-the-shelf model and published F1 as references

Reads the scores file of every (run, linkage) of CURVES and REFERENCE_LINES from config.PREDICTIONS_DIR. Writes the
tables mean_per_r.csv and f1_at_fractions.csv to config.TABLES_DIR, and the figure to config.FIGURES_DIR.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scalable_product_duplicate_detection import config

TITLE_OF_METRIC = {
    "pair_quality": "Pair quality",
    "pair_completeness": "Pair completeness",
    "f1_star": "F1*",
    "f1": "F1",
}

# Curves of the figure: (run, linkage, label, color). The LSH does not depend on the linkage, so the first three
# panels draw only the first curve of each run
CURVES = [
    ("fine_tuned", "average", "fine-tuned, average linkage", "C0"),
    ("fine_tuned", "single", "fine-tuned, single linkage", "C2"),
    ("msmp_plus", "single", "MSMP+ (ours), single linkage", "C1"),
]

# F1 with all comparisons, drawn as a dashed line in the F1 panel: (run, linkage, label, color)
REFERENCE_LINES = [
    ("off_the_shelf", "average", "off-the-shelf, average linkage, all comparisons", "C0"),
]

# Published F1 drawn as reference points: (label, fraction of comparisons, F1, marker)
PUBLISHED_F1 = [
    ("MSMP+, Hartveld et al.", 0.05, 0.49, "^"),
    ("MSM, van Bezu et al.", 1.0, 0.475, "s"),
    ("MSM, as reported by Hartveld et al.", 1.0, 0.525, "D"),
]

# Published pair completeness drawn as reference points: (fraction of comparisons, pair completeness, marker). The
# marker matches the same method in PUBLISHED_F1, so it shares its legend entry
PUBLISHED_PC = [
    (0.10, 0.80, "^"),
]

# Size of the 2 by 2 figure in inches; the report scales it to the text width, so a smaller width gives larger text
FIGURE_SIZE = (8, 5.6)

# Font size of the legend below the figure
LEGEND_FONT_SIZE = 11

# Fractions of comparisons for the table; per curve the r with the closest mean fraction is reported
TABLE_FRACTIONS = [1.0, 0.05, 0.005]


def main() -> None:
    scores_of_files = []
    for run, linkage, _, _ in CURVES + REFERENCE_LINES:
        scores_of_files.append(pd.read_csv(config.PREDICTIONS_DIR / f"{run}_{linkage}_scores.csv"))
    scores = pd.concat(scores_of_files, ignore_index=True)

    # The fraction is averaged too, so every r becomes one point of the mean curve
    columns = ["b", "t", "fraction_of_comparisons", "pair_quality", "pair_completeness", "f1_star", "epsilon",
               "precision", "recall", "f1"]
    grouped = scores.groupby(["run", "linkage", "r"])
    mean_per_r = grouped[columns].mean().reset_index()
    mean_per_r["f1_sd"] = grouped["f1"].std().to_numpy()

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    mean_per_r_path = config.TABLES_DIR / "mean_per_r.csv"
    mean_per_r.to_csv(mean_per_r_path, index=False)

    f1_at_fractions = _f1_at_fractions(mean_per_r)
    f1_at_fractions_path = config.TABLES_DIR / "f1_at_fractions.csv"
    f1_at_fractions.to_csv(f1_at_fractions_path, index=False)

    # Shared x axes, so only the bottom row shows its tick labels
    figure, axes = plt.subplots(2, 2, figsize=FIGURE_SIZE, sharex=True)

    for position, (axis, (metric, title)) in enumerate(zip(axes.flat, TITLE_OF_METRIC.items())):
        runs_drawn = []
        for run, linkage, label, color in CURVES:
            if metric != "f1" and run in runs_drawn:
                continue
            runs_drawn.append(run)

            curve = _curve(mean_per_r, run, linkage)
            axis.plot(curve["fraction_of_comparisons"], curve[metric], marker=".", color=color, label=label)

        axis.set_xscale("log")
        axis.set_title(title)

        # Bottom row
        if position >= 2:
            axis.set_xlabel("fraction of comparisons")

    # Top right panel, as in the order of TITLE_OF_METRIC
    pair_completeness_axis = axes[0, 1]
    for fraction, pair_completeness, marker in PUBLISHED_PC:
        pair_completeness_axis.scatter(fraction, pair_completeness, marker=marker, color="black", zorder=3)

    # The legend lists the entries in drawing order, column by column, so this order puts related entries together
    f1_axis = axes[1, 1]
    for label, fraction, f1, marker in PUBLISHED_F1:
        f1_axis.scatter(fraction, f1, marker=marker, color="black", zorder=3, label=f"{label}, published")

    for run, linkage, label, color in REFERENCE_LINES:
        f1 = _curve(mean_per_r, run, linkage)["f1"].iloc[0]
        f1_axis.axhline(f1, linestyle="--", color=color, label=label)

    # One legend below all panels, as it is too wide for a corner of one panel
    handles, labels = f1_axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, fontsize=LEGEND_FONT_SIZE, frameon=False,
                  columnspacing=1.2, handlelength=1.5)

    # Leave room at the bottom for the four rows of the legend
    figure.tight_layout(rect=(0, 0.2, 1, 1))
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure_path = config.FIGURES_DIR / "metrics_vs_fraction_log.png"
    figure.savefig(figure_path, dpi=200)
    plt.close(figure)

    print(f1_at_fractions.round(3).to_string(index=False))
    print(f"tables: {mean_per_r_path}, {f1_at_fractions_path}")
    print(f"figure: {figure_path}")


def _curve(mean_per_r: pd.DataFrame, run: str, linkage: str) -> pd.DataFrame:
    """The rows of mean_per_r of one run and linkage, one per r."""
    curve = mean_per_r[(mean_per_r["run"] == run) & (mean_per_r["linkage"] == linkage)]
    return curve


def _f1_at_fractions(mean_per_r: pd.DataFrame) -> pd.DataFrame:
    """Per curve of CURVES and fraction of TABLE_FRACTIONS the row of the r whose mean fraction is closest."""
    rows = []
    for run, linkage, _, _ in CURVES:
        curve = _curve(mean_per_r, run, linkage)
        fractions = curve["fraction_of_comparisons"].to_numpy()

        for target in TABLE_FRACTIONS:
            # Position, not label, of the closest r within curve
            position = int(np.abs(fractions - target).argmin())
            row = curve.iloc[position]
            rows.append({
                "run": run,
                "linkage": linkage,
                "target_fraction": target,
                "r": row["r"],
                "fraction_of_comparisons": row["fraction_of_comparisons"],
                "pair_completeness": row["pair_completeness"],
                "f1": row["f1"],
                "f1_sd": row["f1_sd"],
            })

    f1_at_fractions = pd.DataFrame(rows)
    return f1_at_fractions


if __name__ == "__main__":
    main()
