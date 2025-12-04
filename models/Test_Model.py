#!/usr/bin/env python
"""
Test Model Prediction Pipeline

This script:
1. Loads test data from Excel
2. Makes predictions using the trained PathogenTest model
3. Generates evaluation metrics if ground truth is available
4. Saves results to files
"""

import json
import os
import sys
from datetime import datetime

import pandas as pd

from PathogenTest import PathogenTest


def main():
    """Main prediction pipeline"""
    try:
        print("=" * 70)
        print("PATHOGEN TEST MODEL PREDICTION PIPELINE")
        print("=" * 70)

        # Step 1: Load test data
        print("\n[Step 1] Loading test data...")
        test_path = "../data/raw/Test.xlsx"

        if not os.path.exists(test_path):
            raise FileNotFoundError(f"Test data not found at {test_path}")

        df = pd.read_excel(test_path)
        print("[OK] Test data loaded successfully")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {df.shape[1]}")

        # Step 2: Load model and make predictions
        print("\n[Step 2] Loading model and making predictions...")
        pt = PathogenTest()

        if pt.model is None:
            raise ValueError("Model not found. Please train the model first using Train_model.py")

        y_pred, y_real = pt.predict(df)
        pd.DataFrame(y_pred).to_csv("predictions.csv", index=False)
        print("[OK] Predictions completed")
        print(f"  Predictions generated: {len(y_pred)}")
        print(
            f"  Prediction distribution: {sum(y_pred)} positive, {len(y_pred) - sum(y_pred)} negative"
        )

        # Step 3: Generate evaluation results
        print("\n[Step 3] Generating results...")

        results = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "test_file": test_path,
                "model_path": pt.model_path,
                "samples_tested": len(y_pred),
            },
            "predictions": {
                "total": len(y_pred),
                "positive_count": int(sum(y_pred)),
                "negative_count": int(len(y_pred) - sum(y_pred)),
                "predictions_array": y_pred.tolist() if hasattr(y_pred, "tolist") else list(y_pred),
            },
        }

        # Add evaluation metrics if ground truth exists
        if y_real is not None:
            print("\n[Step 4] Evaluating with ground truth...")
            report, cm, json_path = pt.evaluate_model(y_real, y_pred, "test_eval.json")
            results["evaluation"] = {
                "ground_truth_available": True,
                "report_path": json_path,
                "confusion_matrix": cm.tolist() if hasattr(cm, "tolist") else list(cm),
            }
            print(f"[OK] Evaluation completed and saved to {json_path}")
        else:
            results["evaluation"] = {
                "ground_truth_available": False,
                "note": "Ground truth labels not available in test data",
            }
            print("[INFO] Ground truth not available in test data")

        # Step 5: Save results to output file
        print("\n[Step 5] Saving results...")
        with open("result_output.json", "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        # Also save human-readable summary
        with open("result_output.txt", "w") as f:
            f.write("=" * 70 + "\n")
            f.write("PATHOGEN TEST PREDICTION RESULTS\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Timestamp: {results['metadata']['timestamp']}\n")
            f.write(f"Test File: {results['metadata']['test_file']}\n")
            f.write(f"Model Path: {results['metadata']['model_path']}\n\n")
            f.write("PREDICTIONS SUMMARY\n")
            f.write("-" * 70 + "\n")
            f.write(f"Total Samples: {results['predictions']['total']}\n")
            f.write(f"Positive Predictions: {results['predictions']['positive_count']}\n")
            f.write(f"Negative Predictions: {results['predictions']['negative_count']}\n\n")

            if results["evaluation"]["ground_truth_available"]:
                f.write("EVALUATION AVAILABLE\n")
                f.write("-" * 70 + "\n")
                f.write(f"See {results['evaluation']['report_path']} for detailed metrics\n")
            else:
                f.write("EVALUATION STATUS\n")
                f.write("-" * 70 + "\n")
                f.write("Ground truth not available\n")

            f.write("\n" + "=" * 70 + "\n")

        print("[OK] Results saved to: result_output.json")
        print("[OK] Summary saved to: result_output.txt")

        print("\n" + "=" * 70)
        print("PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 70)

        return 0

    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        return 1
    except ValueError as e:
        print(f"\n[ERROR] Validation Error: {e}")
        return 1
    except Exception as e:
        print(f"\n[ERROR] Unexpected Error: {e}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
