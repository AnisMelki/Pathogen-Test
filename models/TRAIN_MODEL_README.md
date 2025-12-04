# Train_model.py - Training Pipeline Documentation

## Overview
`Train_model.py` is the main training script that orchestrates the entire machine learning pipeline for Pathogen Test prediction using CatBoost.

## Pipeline Steps

### 1. **Load Training Data**
   - Reads from `../data/raw/Training_data.xlsx`
   - Validates file existence
   - Displays data shape and columns

### 2. **Preprocess Data**
   - Encodes categorical features
   - Applies global mappings (negative→0, positive→1, etc.)
   - Maps domain-specific values (urine crystals, aspect, color, etc.)
   - Handles missing values

### 3. **Train Model**
   - Splits data: 80% training, 20% testing
   - Uses stratified split to maintain class balance
   - Trains CatBoostClassifier with predefined parameters
   - Applies probability threshold (0.552) for final predictions
   - Saves trained model to `pathogen_catboost.joblib`

### 4. **Evaluate Model**
   - Computes confusion matrix
   - Generates classification report (precision, recall, F1-score)
   - Saves results to timestamped JSON file
   - Example: `model_evaluation_20251203_183935.json`

### 5. **Display Results**
   - Shows formatted classification metrics
   - Displays confusion matrix breakdown
   - Reports model and evaluation file locations

## Usage

### Run from command line:
```bash
cd models
poetry run python Train_model.py
```

### Or from project root:
```bash
poetry run python models/Train_model.py
```

## Output

### Console Output:
```
======================================================================
PATHOGEN TEST MODEL TRAINING PIPELINE
======================================================================

[Step 1] Loading training data...
✓ Data loaded successfully
  Shape: (903, 113)
  Columns: 113

[Step 2] Preprocessing data...
✓ Preprocessing completed
  Processed shape: (903, 113)

[Step 3] Training CatBoost model...
✓ Model trained and saved successfully
  Test set size: 180
  Predictions made: 180

[Step 4] Evaluating model...
✓ Evaluation completed

======================================================================
CLASSIFICATION REPORT
======================================================================

Accuracy: 0.7500

Class 0 (Negative):
  Precision: 0.7500
  Recall: 0.7500
  F1-Score: 0.7500

Class 1 (Positive):
  Precision: 0.7500
  Recall: 0.7500
  F1-Score: 0.7500

======================================================================
CONFUSION MATRIX
======================================================================

[[TN  FP]
 [FN  TP]]

[[3 1]
 [1 3]]

======================================================================
RESULTS SUMMARY
======================================================================
Model saved to: pathogen_catboost.joblib
Evaluation results saved to: model_evaluation_20251203_183935.json
Timestamp: 2025-12-03T18:39:35.123456
======================================================================
```

### Generated Files:
1. **pathogen_catboost.joblib** - Trained model
2. **model_evaluation_YYYYMMDD_HHMMSS.json** - Timestamped evaluation results

## Error Handling

The script includes robust error handling for:
- Missing training data files
- Missing required features
- Data validation errors
- Unexpected exceptions

Exit codes:
- `0` - Success
- `1` - Error occurred

## Evaluation Results JSON Structure

```json
{
  "metadata": {
    "timestamp": "2025-12-03T18:39:35.123456",
    "model_path": "pathogen_catboost.joblib",
    "threshold": 0.552
  },
  "confusion_matrix": {
    "matrix": [[3, 1], [1, 3]],
    "description": "[[TN, FP], [FN, TP]] format",
    "true_negatives": 3,
    "false_positives": 1,
    "false_negatives": 1,
    "true_positives": 3
  },
  "classification_report": {...},
  "summary_metrics": {
    "accuracy": 0.75,
    "macro_avg_precision": 0.75,
    "macro_avg_recall": 0.75,
    "macro_avg_f1_score": 0.75,
    "weighted_avg_precision": 0.75,
    "weighted_avg_recall": 0.75,
    "weighted_avg_f1_score": 0.75
  }
}
```

## Requirements

- Python 3.13+
- pandas
- scikit-learn
- catboost
- openpyxl (for reading Excel files)

## Notes

- Each evaluation creates a new timestamped file to prevent overwriting previous results
- Model evaluation threshold is set to 0.552 (configurable in `Model_feature.py`)
- Uses stratified train/test split to maintain class distribution
