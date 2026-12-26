import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from src.config.settings import (
    RANDOM_STATE,
    N_SPLITS,
)

from src.evaluation.metrics import calculate_metrics


class CrossValidator:
    """
    Reusable grouped stratified cross-validation engine.
    """

    def __init__(
        self,
        n_splits=N_SPLITS,
        random_state=RANDOM_STATE,
    ):
        self.n_splits = n_splits
        self.random_state = random_state

    def create_model(self):
        return RandomForestClassifier(
            n_estimators=150,
            random_state=self.random_state,
            class_weight="balanced_subsample",
            n_jobs=-1,
        )

    def validate(
        self,
        dataframe,
        target_column,
        features,
        task_name,
        feature_name,
    ):
        """
        Run cross-validation and return fold-level metrics.
        """

        fold_results, _ = self._run(
            dataframe=dataframe,
            target_column=target_column,
            features=features,
            task_name=task_name,
            feature_name=feature_name,
            collect_predictions=False,
        )

        return fold_results

    def validate_with_predictions(
        self,
        dataframe,
        target_column,
        features,
        task_name,
        feature_name,
    ):
        """
        Run cross-validation and return fold metrics
        together with one out-of-fold prediction per row.
        """

        return self._run(
            dataframe=dataframe,
            target_column=target_column,
            features=features,
            task_name=task_name,
            feature_name=feature_name,
            collect_predictions=True,
        )

    def _run(
        self,
        dataframe,
        target_column,
        features,
        task_name,
        feature_name,
        collect_predictions,
    ):
        required_columns = features + [
            target_column,
            "timestamp",
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        X = dataframe[features]
        y = dataframe[target_column]
        groups = dataframe["timestamp"]

        splitter = StratifiedGroupKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state,
        )

        fold_results = []
        fold_predictions = []

        for fold, (train_idx, valid_idx) in enumerate(
            splitter.split(X, y, groups=groups),
            start=1,
        ):
            X_train = X.iloc[train_idx]
            X_valid = X.iloc[valid_idx]

            y_train = y.iloc[train_idx]
            y_valid = y.iloc[valid_idx]

            self._validate_groups(
                groups.iloc[train_idx],
                groups.iloc[valid_idx],
                fold,
            )

            model = self.create_model()
            model.fit(X_train, y_train)

            predictions = model.predict(X_valid)

            metrics = calculate_metrics(
                y_valid,
                predictions,
            )

            fold_results.append({
                "task": task_name,
                "feature_set": feature_name,
                "fold": fold,
                "train_samples": len(train_idx),
                "valid_samples": len(valid_idx),
                **metrics,
            })

            if collect_predictions:
                fold_predictions.append(
                    pd.DataFrame({
                        "row_index": valid_idx,
                        "fold": fold,
                        "task": task_name,
                        "feature_set": feature_name,
                        "actual": y_valid.to_numpy(),
                        "predicted": predictions,
                    })
                )

            print(
                f"Fold {fold}/{self.n_splits} completed | "
                f"Train: {len(train_idx)} | "
                f"Validation: {len(valid_idx)} | "
                f"Accuracy: {metrics['accuracy']:.4f} | "
                f"Macro F1: {metrics['f1_macro']:.4f}"
            )

        if not collect_predictions:
            return fold_results, None

        predictions_df = pd.concat(
            fold_predictions,
            ignore_index=True,
        )

        self._validate_predictions(
            predictions_df,
            len(dataframe),
        )

        return fold_results, predictions_df

    @staticmethod
    def _validate_groups(train_groups, valid_groups, fold):
        overlap = set(train_groups).intersection(
            set(valid_groups)
        )

        if overlap:
            raise ValueError(
                f"Timestamp leakage detected in fold {fold}!"
            )

    @staticmethod
    def _validate_predictions(predictions, expected_rows):
        if len(predictions) != expected_rows:
            raise ValueError(
                f"Expected {expected_rows} predictions, "
                f"but received {len(predictions)}."
            )

        if predictions["row_index"].duplicated().any():
            raise ValueError(
                "A dataset row was evaluated more than once."
            )

        actual_indices = set(predictions["row_index"])
        expected_indices = set(range(expected_rows))

        if actual_indices != expected_indices:
            raise ValueError(
                "Some dataset rows were not evaluated."
            )