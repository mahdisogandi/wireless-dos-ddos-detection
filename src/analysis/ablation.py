import pandas as pd
from sklearn.metrics import f1_score

SLOWLORIS_LABEL = "DoS_Slowloris"
DOS_LABEL = "DoS"
DDOS_LABEL = "DDoS"
OTHER_ATTACK_LABEL = "Other Attack"
BENIGN_LABEL = "Benign"


def evaluate_slowloris_predictions(
    predictions,
    experiment_name,
    feature_count,
):
    """
    Calculate overall and Slowloris-specific metrics
    from out-of-fold predictions.
    """

    required_columns = [
        "actual",
        "predicted",
        "attack_subcategory",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in predictions.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing prediction columns: {missing_columns}"
        )

    y_true = predictions["actual"]
    y_pred = predictions["predicted"]

    # Overall accuracy.
    accuracy = (y_true == y_pred).mean()

    # Four-class macro F1.
    labels = [
        BENIGN_LABEL,
        DOS_LABEL,
        DDOS_LABEL,
        OTHER_ATTACK_LABEL,
    ]


    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    # DoS recall.
    dos_mask = y_true == DOS_LABEL
    dos_total = int(dos_mask.sum())

    if dos_total == 0:
        raise ValueError("No DoS samples found in predictions.")

    dos_correct = int(
        (y_pred[dos_mask] == DOS_LABEL).sum()
    )

    dos_recall = dos_correct / dos_total

    # Slowloris-specific evaluation.
    slowloris_mask = (
        predictions["attack_subcategory"]
        == SLOWLORIS_LABEL
    )

    slowloris_total = int(slowloris_mask.sum())

    if slowloris_total == 0:
        raise ValueError("No Slowloris samples found.")

    slowloris_predictions = y_pred[slowloris_mask]

    slowloris_correct = int(
        (slowloris_predictions == DOS_LABEL).sum()
    )

    slowloris_recall = (
        slowloris_correct / slowloris_total
    )

    return {
        "experiment": experiment_name,
        "feature_count": feature_count,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "dos_recall": dos_recall,
        "slowloris_total": slowloris_total,
        "slowloris_correct": slowloris_correct,
        "slowloris_recall": slowloris_recall,
        "slowloris_to_ddos": int(
            (slowloris_predictions == DDOS_LABEL).sum()
        ),
        "slowloris_to_other": int(
            (slowloris_predictions == OTHER_ATTACK_LABEL).sum()
        ),
        "slowloris_to_benign": int(
            (slowloris_predictions == BENIGN_LABEL).sum()
        ),
    }

def evaluate_slowloris_by_fold(
    predictions,
    experiment_name,
    feature_count,
):
    """
    Calculate Slowloris metrics independently for each fold.
    """

    if "fold" not in predictions.columns:
        raise ValueError(
            "Missing required column: fold"
        )

    fold_results = []

    for fold_number, fold_predictions in predictions.groupby(
        "fold",
        sort=True,
    ):
        result = evaluate_slowloris_predictions(
            predictions=fold_predictions,
            experiment_name=experiment_name,
            feature_count=feature_count,
        )

        result["fold"] = int(fold_number)

        fold_results.append(result)

    return pd.DataFrame(fold_results)