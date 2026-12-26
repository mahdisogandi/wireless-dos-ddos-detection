import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay


def save_confusion_matrix(
    y_test,
    predictions,
    classes,
    display_labels,
    model_name,
    experiment_name,
    output_dir,
):
    """
    Generate and save a confusion matrix.
    """

    display = ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=classes,
        display_labels=display_labels,
        cmap="Blues",
        xticks_rotation=30,
    )

    display.ax_.set_title(
        f"{model_name} - {experiment_name}"
    )

    display.figure_.tight_layout()

    filename = (
        f"{experiment_name}_"
        f"{model_name.lower().replace(' ', '_')}.png"
    )

    figure_path = output_dir / filename

    display.figure_.savefig(
        figure_path,
        dpi=150,
    )

    plt.close(display.figure_)

    return figure_path
