import pandas as pd
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV,
)
from catboost import CatBoostClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    make_scorer,
    recall_score,
)
import numpy as np
from Model_feature import MODEL_PARAMS, FEATURES_IMPORTANCE, THRESHOLD
from typing import Optional
import os
import joblib
import json
from datetime import datetime


class PathogenTest:
    def __init__(self, model_path: str = "pathogen_catboost.joblib"):
        self.model: CatBoostClassifier | None = None
        self.model_path = model_path
        # Si le modèle existe → on charge
        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)

    def preprocessing(self, data: pd.DataFrame) -> pd.DataFrame:
        """Preprocess the dataset by encoding categorical and numerical features."""
        # Make a copy to avoid modifying the original
        data = data.copy()

        # Global replacements for binary features
        global_mappings = {
            "negative": 0,
            "positive": 1,
            "absent": 0,
            "normal": 0,
            "not_detected": 0,
            "detected": 1,
            "<1000": 999,
            "not_done": np.nan,
            "altered_coloring": 1,
        }
        data = data.replace(global_mappings)

        # Column-specific mappings (only if columns exist)
        if "Urine - Crystals" in data.columns:
            data["Urine - Crystals"] = data["Urine - Crystals"].map(
                {
                    "Ausentes": 0,
                    "Urato Amorfo --+": 1,
                    "Oxalato de Cálcio -++": 2,
                    "Urato Amorfo +++": 3,
                }
            )

        if "Urine - Aspect" in data.columns:
            data["Urine - Aspect"] = data["Urine - Aspect"].replace(
                {"clear": 0, "lightly_cloudy": 1, "cloudy": 2}
            )

        if "Urine - Hemoglobin" in data.columns:
            data["Urine - Hemoglobin"] = data["Urine - Hemoglobin"].replace(
                {"present": 1}
            )

        if "Urine - Color" in data.columns:
            data["Urine - Color"] = data["Urine - Color"].replace(
                {"yellow": 0, "light_yellow": 2, "citrus_yellow": 3}
            )

        if "Urine - pH" in data.columns:
            data["Urine - pH"] = data["Urine - pH"].replace({"Não Realizado": np.nan})

        # Filter out rows with excessive missing values for negative cases
        data = data[
            ~((data.isna().sum(axis=1) > 90) & (data["Pathogen_Test_Result"] == 0))
        ]
        return data

    def fit_model(self, data_processed: pd.DataFrame):
        """Train the CatBoost model and save it."""
        # Check if all required features are present
        missing_features = set(FEATURES_IMPORTANCE) - set(data_processed.columns)
        if missing_features:
            raise ValueError(f"Missing features: {missing_features}")

        X = data_processed[FEATURES_IMPORTANCE]
        y = data_processed["Pathogen_Test_Result"]

        # Handle missing values
        X = X.fillna(X.mean())

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        self.model = CatBoostClassifier(**MODEL_PARAMS)
        self.model.fit(X_train, y_train)
        y_prob = self.model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob > THRESHOLD).astype(int)
        joblib.dump(self.model, self.model_path)
        return y_pred, y_test

    def evaluate_model(self, y_test, y_pred, output_path: str = None):
        """
        Evaluate the model and save results to a documented JSON file with timestamp.

        Args:
            y_test: True labels
            y_pred: Predicted labels
            output_path: Path to save the evaluation results. If None, generates filename with timestamp

        Returns:
            tuple: (report dict, confusion matrix, results filepath)
        """
        # Generate metrics
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)

        # Generate filename with timestamp if not provided
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"model_evaluation_{timestamp}.json"

        # Create comprehensive evaluation results
        evaluation_results = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "model_path": self.model_path,
                "threshold": THRESHOLD,
            },
            "confusion_matrix": {
                "matrix": cm.tolist(),
                "description": "[[TN, FP], [FN, TP]] format",
                "true_negatives": int(cm[0, 0]),
                "false_positives": int(cm[0, 1]),
                "false_negatives": int(cm[1, 0]),
                "true_positives": int(cm[1, 1]),
            },
            "classification_report": report,
            "summary_metrics": {
                "accuracy": report.get("accuracy", 0),
                "macro_avg_precision": report["macro avg"]["precision"],
                "macro_avg_recall": report["macro avg"]["recall"],
                "macro_avg_f1_score": report["macro avg"]["f1-score"],
                "weighted_avg_precision": report["weighted avg"]["precision"],
                "weighted_avg_recall": report["weighted avg"]["recall"],
                "weighted_avg_f1_score": report["weighted avg"]["f1-score"],
            },
        }

        # Save to JSON file
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(evaluation_results, f, indent=2, ensure_ascii=False)

        print(f"✓ Evaluation results saved to: {output_path}")

        return report, cm, output_path

    def predict(self, X_new: pd.DataFrame):
        """Make predictions on new data."""
        if self.model is None:
            raise ValueError("Model is not loaded or trained.")

        X_new_processed = self.preprocessing(X_new)

        # Check if all required features are present
        missing_features = set(FEATURES_IMPORTANCE) - set(X_new_processed.columns)
        if missing_features:
            raise ValueError(f"Missing features: {missing_features}")

        # Handle missing values
        X_pred = X_new_processed[FEATURES_IMPORTANCE].fillna(
            X_new_processed[FEATURES_IMPORTANCE].mean()
        )

        predictions = self.model.predict_proba(X_pred)[:, 1]
        y_pred = (predictions > THRESHOLD).astype(int)
        y_real = (
            X_new_processed["Pathogen_Test_Result"]
            if "Pathogen_Test_Result" in X_new_processed.columns
            else None
        )
        return y_pred, y_real
