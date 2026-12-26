from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)


def calculate_metrics(y_true, predictions):
    """
    Calculate classification evaluation metrics.
    """

    return {
        "accuracy": accuracy_score(
            y_true,
            predictions,
        ),

        "precision_macro": precision_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0,
        ),

        "recall_macro": recall_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0,
        ),

        "f1_macro": f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0,
        ),

        "f1_weighted": f1_score(
            y_true,
            predictions,
            average="weighted",
            zero_division=0,
        ),
    }


def evaluate_classifier(
    model,
    X_test,
    y_test,
    classes,
    display_labels,
):
    predictions = model.predict(X_test)

    metrics = calculate_metrics(
        y_test,
        predictions,
    )

    report = classification_report(
        y_test,
        predictions,
        labels=classes,
        target_names=display_labels,
        zero_division=0,
    )

    return metrics, report, predictions