import matplotlib.pyplot as plt

def save_feature_importance_plot(
    importance_df,
    experiment_name,
    output_dir,
):
    """
    Save a horizontal bar plot of permutation feature importance.
    """

    figure, axis = plt.subplots(figsize=(10, 7))

    axis.barh(
        importance_df["feature"],
        importance_df["importance_mean"],
        xerr=importance_df["importance_std"],
        color="steelblue",
        capsize=3,
    )

    axis.set_xlabel("Mean Decrease in Macro F1")
    axis.set_ylabel("Features")
    axis.set_title(
        f"Permutation Feature Importance - {experiment_name}"
    )

    axis.invert_yaxis()
    figure.tight_layout()

    figure_path = (
        output_dir
        / f"{experiment_name}_feature_importance.png"
    )

    figure.savefig(figure_path, dpi=150)
    plt.close(figure)

    return figure_path