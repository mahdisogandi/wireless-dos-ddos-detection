import pandas as pd

from src.config.settings import RESULT_DIR

from src.analysis.slowloris import SLOWLORIS_FEATURES

from src.analysis.statistical_tests import (
    compare_independent_groups,
)


INPUT_PATH = RESULT_DIR / "slowloris_comparison_samples.csv"

OUTPUT_PATH = RESULT_DIR / "slowloris_statistical_tests.csv"

CORRECT_GROUP = "Slowloris - Correct"
MISSED_GROUP = "Slowloris - Predicted DDoS"


def main():
    print("Loading comparison samples...")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Comparison samples not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    correct = df[
        df["comparison_group"] == CORRECT_GROUP
    ]

    missed = df[
        df["comparison_group"] == MISSED_GROUP
    ]

    print("Correct Slowloris samples:", len(correct))
    print("Misclassified Slowloris samples:", len(missed))

    if correct.empty or missed.empty:
        raise ValueError("One of the comparison groups is empty.")

    results_df = compare_independent_groups(
        first_group=correct,
        second_group=missed,
        features=SLOWLORIS_FEATURES,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\n" + "=" * 70)
    print("STATISTICAL COMPARISON: SLOWLORIS GROUPS")
    print("=" * 70)

    print(
        results_df[
            [
                "feature",
                "correct_median",
                "missed_median",
                "median_difference",
                "p_value",
                "adjusted_p_value",
                "cliffs_delta",
                "effect_size",
                "significant_at_0.05",
            ]
        ].to_string(
            index=False,
            formatters={
                "p_value": lambda value: f"{value:.6g}",
                "adjusted_p_value": lambda value: f"{value:.6g}",
                "cliffs_delta": lambda value: f"{value:.4f}",
            },
        )
    )

    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
