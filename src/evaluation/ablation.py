from src.models.model_factory import create_models
from src.evaluation.metrics import calculate_metrics


def evaluate_feature_set(
    X_train,
    y_train,
    X_test,
    y_test,
    features,
):
    """
    Train and evaluate a Random Forest model
    using a selected feature set.
    """

    model = create_models()["Random Forest"]

    model.fit(
        X_train[features],
        y_train,
    )

    predictions = model.predict(
        X_test[features]
    )

    metrics = calculate_metrics(
        y_test,
        predictions,
    )

    return {
        "accuracy": metrics["accuracy"],
        "precision_macro": metrics["precision_macro"],
        "recall_macro": metrics["recall_macro"],
        "f1_macro": metrics["f1_macro"],
    }