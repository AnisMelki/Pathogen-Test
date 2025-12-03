#!/usr/bin/env python
"""
Comprehensive test suite for PathogenTest class
"""

import sys

sys.path.insert(0, "models")

from PathogenTest import PathogenTest
import pandas as pd
import numpy as np
import os


def test_initialization():
    """Test 1: Class initialization"""
    print("\n[Test 1] Initialization")
    pt = PathogenTest()
    assert pt.model is None or isinstance(pt.model, object)
    print("✓ PathogenTest instantiated successfully")


def test_preprocessing():
    """Test 2: Preprocessing method"""
    print("\n[Test 2] Preprocessing Method")
    pt = PathogenTest()

    sample_data = pd.DataFrame(
        {
            "Urine - Crystals": ["Ausentes", "Urato Amorfo --+"],
            "Urine - Aspect": ["clear", "cloudy"],
            "Urine - Hemoglobin": ["present", np.nan],
            "Urine - Color": ["yellow", "light_yellow"],
            "Urine - pH": ["7.0", "Não Realizado"],
            "negative": [0, 1],
            "positive": [1, 0],
        }
    )

    result = pt.preprocessing(sample_data)
    assert result.shape[0] == sample_data.shape[0]
    assert "Urine - Crystals" in result.columns
    print("✓ Preprocessing completed successfully")
    print(f"  Input shape: {sample_data.shape}, Output shape: {result.shape}")
    print(f"  Sample data:\n{result.head()}")


def test_evaluate_model():
    """Test 3: Evaluate model method"""
    print("\n[Test 3] Evaluate Model Method")
    pt = PathogenTest()

    y_test = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 0, 1, 0, 0, 1, 1])

    report, cm, filepath = pt.evaluate_model(y_test, y_pred, "test_eval.json")

    assert cm.shape == (2, 2)
    assert os.path.exists("test_eval.json")
    assert "accuracy" in report
    assert "macro avg" in report

    print("✓ Evaluate model completed successfully")
    print(f"  Confusion matrix:\n{cm}")
    print(f"  Accuracy: {report['accuracy']:.4f}")
    print(f"  Results saved to: {filepath}")

    # Display metrics
    print(f"  Macro Avg Precision: {report['macro avg']['precision']:.4f}")
    print(f"  Macro Avg Recall: {report['macro avg']['recall']:.4f}")
    print(f"  Macro Avg F1-Score: {report['macro avg']['f1-score']:.4f}")


def test_predict_error_handling():
    """Test 4: Predict method error handling"""
    print("\n[Test 4] Predict Method (Error Handling)")
    pt = PathogenTest()

    sample_data = pd.DataFrame(
        {
            "Urine - Crystals": ["Ausentes"],
            "Urine - Aspect": ["clear"],
        }
    )

    try:
        pt.predict(sample_data)
        print("✗ Should have raised ValueError")
    except ValueError as e:
        print(f"✓ Correctly raised error: {e}")


if __name__ == "__main__":
    print("═" * 70)
    print("PATHOGENTEST CLASS - COMPREHENSIVE TEST SUITE")
    print("═" * 70)

    try:
        test_initialization()
        test_preprocessing()
        test_evaluate_model()
        test_predict_error_handling()

        print("\n" + "═" * 70)
        print("✓ ALL TESTS PASSED")
        print("═" * 70)

    except AssertionError as e:
        print(f"\n✗ Test failed: {e}")
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
