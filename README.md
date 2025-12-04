# PathogenTest - CatBoost Classification Model

A comprehensive machine learning pipeline for pathogen test prediction using CatBoost gradient boosting classifier.

## 📋 Overview

**PathogenTest** is a production-ready ML pipeline designed to predict pathogen test results based on patient laboratory data. The project implements:

- ✅ CatBoost-based classification model (Python 3.13)
- ✅ Complete data preprocessing pipeline with categorical encoding
- ✅ Train/test/predict workflow with comprehensive evaluation
- ✅ Timestamped evaluation reports (JSON format)
- ✅ Pre-commit hooks for code quality (Black, isort, Flake8)
- ✅ Poetry dependency management
- ✅ Full error handling and logging

## 🚀 Quick Start

### 1. Environment Setup

```bash
cd c:\Users\Administrator\PathogenTest
& "C:\Users\Administrator\AppData\Local\pypoetry\Cache\virtualenvs\pathogentest-w3-JOFoe-py3.13\Scripts\Activate.ps1"
```

### 2. Train Model

```bash
cd models
poetry run python Train_model.py
```

### 3. Make Predictions

```bash
poetry run python Test_Model.py
```

## 📊 Project Structure

```
PathogenTest/
├── models/
│   ├── PathogenTest.py              # Main ML class
│   ├── Model_feature.py             # Configuration
│   ├── Train_model.py               # Training pipeline
│   ├── Test_Model.py                # Prediction pipeline
│   └── pathogen_catboost.joblib     # Trained model
│
├── data/
│   ├── raw/
│   │   ├── Training_data.xlsx
│   │   └── Test.xlsx
│
├── .pre-commit-config.yaml          # Code quality hooks
├── pyproject.toml                   # Poetry dependencies
└── README.md                        # This file
```

## 🔧 Configuration

### Model Parameters (Model_feature.py)

- **Learning rate:** 0.03
- **Tree depth:** 4
- **Iterations:** 300
- **Threshold:** 0.552
- **Features:** 32 selected features

## 📈 Performance

**Training (4515 samples):**
- Accuracy: 52.49%
- Class 0: Precision 95.94%, Recall 49.39%
- Class 1: Precision 14.88%, Recall 80.90%

**Test (1129 samples):**
- 22 Positive predictions (1.95%)
- 1,107 Negative predictions (98.05%)

## 🛠️ Code Quality

Pre-commit hooks automatically enforce:
- **Black** - Code formatting
- **isort** - Import organization
- **Flake8** - Code linting
- **Trailing whitespace** - Cleanup
- **YAML validation** - Config checking

## 📦 Dependencies

**Core:**
- Python 3.13
- CatBoost 1.2.8
- pandas 2.3.3
- scikit-learn 1.7.2

**Development:**
- pre-commit 4.5.0
- black 23.12.0
- isort 5.13.2
- flake8 6.1.0

## ⚙️ Installation

```bash
poetry install
poetry add catboost openpyxl pandas scikit-learn imbalanced-learn
poetry add --group dev pre-commit black isort flake8
```

## 🧪 Testing

```bash
poetry run python -m py_compile models/PathogenTest.py models/Train_model.py
poetry run pre-commit run --all-files
```

## 🚨 Troubleshooting

- **CatBoost error:** Use Python 3.13 (configured in pyproject.toml)
- **Pre-commit failures:** Run `poetry run pre-commit run --all-files`
- **Missing data:** Ensure files exist at data/raw/

## 📚 Resources

- [CatBoost Documentation](https://catboost.ai/)
- [scikit-learn Guide](https://scikit-learn.org/)
- [Pre-commit Framework](https://pre-commit.com/)

## 📄 License

See LICENSE file.

Project Organization
------------

    ├── LICENSE
    ├── Makefile           <- Makefile with commands like `make data` or `make train`
    ├── README.md          <- The top-level README for developers using this project.
    ├── data
    │   ├── external       <- Data from third party sources.
    │   ├── interim        <- Intermediate data that has been transformed.
    │   ├── processed      <- The final, canonical data sets for modeling.
    │   └── raw            <- The original, immutable data dump.
    │
    ├── docs               <- A default Sphinx project; see sphinx-doc.org for details
    │
    ├── models             <- Trained and serialized models, model predictions, or model summaries
    │
    ├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
    │                         the creator's initials, and a short `-` delimited description, e.g.
    │                         `1.0-jqp-initial-data-exploration`.
    │
    ├── references         <- Data dictionaries, manuals, and all other explanatory materials.
    │
    ├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
    │   └── figures        <- Generated graphics and figures to be used in reporting
    │
    ├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
    │                         generated with `pip freeze > requirements.txt`
    │
    ├── setup.py           <- makes project pip installable (pip install -e .) so src can be imported
    ├── src                <- Source code for use in this project.
    │   ├── __init__.py    <- Makes src a Python module
    │   │
    │   ├── data           <- Scripts to download or generate data
    │   │   └── make_dataset.py
    │   │
    │   ├── features       <- Scripts to turn raw data into features for modeling
    │   │   └── build_features.py
    │   │
    │   ├── models         <- Scripts to train models and then use trained models to make
    │   │   │                 predictions
    │   │   ├── predict_model.py
    │   │   └── train_model.py
    │   │
    │   └── visualization  <- Scripts to create exploratory and results oriented visualizations
    │       └── visualize.py
    │
    └── tox.ini            <- tox file with settings for running tox; see tox.readthedocs.io


--------

<p><small>Project based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>. #cookiecutterdatascience</small></p>
