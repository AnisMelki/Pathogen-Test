#!/usr/bin/env python
"""
Train CatBoost model for Pathogen Test prediction

This script:
1. Loads training data from Excel
2. Preprocesses the data
3. Trains the CatBoost model
4. Evaluates model performance
5. Saves evaluation results with timestamp
"""

import pandas as pd
import sys
import os
from datetime import datetime
from PathogenTest import PathogenTest


def main():
    """Main training pipeline"""
    try:
        print("=" * 70)
        print("PATHOGEN TEST MODEL TRAINING PIPELINE")
        print("=" * 70)

        # Step 1: Load data
        print("\n[Step 1] Loading training data...")
        data_path = "../data/raw/Training_data.xlsx"

        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Training data not found at {data_path}")

        df = pd.read_excel(data_path)
        print(f"✓ Data loaded successfully")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {df.shape[1]}")

        # Step 2: Initialize PathogenTest and preprocess
        print("\n[Step 2] Preprocessing data...")
        pt = PathogenTest()
        data_processed = pt.preprocessing(df)
        print(f"✓ Preprocessing completed")
        print(f"  Processed shape: {data_processed.shape}")
    

        # Step 3: Train model
        print("\n[Step 3] Training CatBoost model...")
        y_pred, y_test = pt.fit_model(data_processed)
        print(f"✓ Model trained and saved successfully")
        print(f"  Test set size: {len(y_test)}")
        print(f"  Predictions made: {len(y_pred)}")

        # Step 4: Evaluate model
        print("\n[Step 4] Evaluating model...")
        report, cm, filepath = pt.evaluate_model(y_test, y_pred)
        print(f"✓ Evaluation completed")

        # Step 5: Display results
        print("\n" + "=" * 70)
        print("CLASSIFICATION REPORT")
        print("=" * 70)

        # Format report nicely
        accuracy = report.get("accuracy", 0)
        print(f"\nAccuracy: {accuracy:.4f}")

        print("\nClass 0 (Negative):")
        if "0" in report:
            print(f"  Precision: {report['0']['precision']:.4f}")
            print(f"  Recall: {report['0']['recall']:.4f}")
            print(f"  F1-Score: {report['0']['f1-score']:.4f}")

        print("\nClass 1 (Positive):")
        if "1" in report:
            print(f"  Precision: {report['1']['precision']:.4f}")
            print(f"  Recall: {report['1']['recall']:.4f}")
            print(f"  F1-Score: {report['1']['f1-score']:.4f}")

        print("\n" + "=" * 70)
        print("CONFUSION MATRIX")
        print("=" * 70)
        print("\n[[TN  FP]")
        print(" [FN  TP]]")
        print(f"\n{cm}")

        print("\n" + "=" * 70)
        print("RESULTS SUMMARY")
        print("=" * 70)
        print(f"Model saved to: {pt.model_path}")
        print(f"Evaluation results saved to: {filepath}")
        print(f"Timestamp: {datetime.now().isoformat()}")
        print("=" * 70)

        return 0

    except FileNotFoundError as e:
        print(f"\n✗ Error: {e}")
        return 1
    except ValueError as e:
        print(f"\n✗ Validation Error: {e}")
        return 1
    except Exception as e:
        print(f"\n✗ Unexpected Error: {e}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
