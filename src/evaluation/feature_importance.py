import pandas as pd

from sklearn.inspection import permutation_importance


def calculate_permutation_importance(
    model,
    X_test,
    y_test,
    features,
    n_repeats=5,
    random_state=42,
    scoring="f1_macro",
):
    """
    Calculate permutation importance for model features.
    """

    missing_features = [
        feature
        for feature in features
        if feature not in X_test.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    result = permutation_importance(
        estimator=model,
        X=X_test[features],
        y=y_test,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring=scoring,
        n_jobs=-1,
    )

    importance_df = pd.DataFrame({
        "feature": features,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })

    return importance_df.sort_values(
        "importance_mean",
        ascending=False,
    ).reset_index(drop=True)