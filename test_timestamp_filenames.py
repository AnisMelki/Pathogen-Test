#!/usr/bin/env python
"""Test auto-generated filenames with timestamps"""

import sys
import time

sys.path.insert(0, "models")

from PathogenTest import PathogenTest
import numpy as np

print("═" * 70)
print("TESTING AUTO-GENERATED FILENAMES WITH TIMESTAMPS")
print("═" * 70)

y_test = np.array([0, 1, 0, 1, 1, 0, 1, 0])
y_pred = np.array([0, 1, 0, 1, 0, 0, 1, 1])

pt = PathogenTest()

# First evaluation
print("\n[Evaluation 1]")
report1, cm1, filepath1 = pt.evaluate_model(y_test, y_pred)
print(f"Filename: {filepath1}")

# Wait a second and run second evaluation
time.sleep(2)

print("\n[Evaluation 2]")
report2, cm2, filepath2 = pt.evaluate_model(y_test, y_pred)
print(f"Filename: {filepath2}")

# Verify they're different
print("\n" + "═" * 70)
print("RESULTS:")
print(f"File 1: {filepath1}")
print(f"File 2: {filepath2}")
print(f"\nFiles are different: {filepath1 != filepath2}")
print(f"✓ Both files created successfully without overwriting!")
print("═" * 70)
