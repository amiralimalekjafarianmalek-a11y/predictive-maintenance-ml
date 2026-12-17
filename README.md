# Industrial Predictive Maintenance

An end-to-end machine learning portfolio project for identifying machine failure from operating conditions. Built with Python, scikit-learn and Streamlit.

## Problem and dataset

The [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i) contains 10,000 synthetic industrial observations. The target is `Machine failure`. Inputs: product type, air temperature, process temperature, rotational speed, torque and tool wear. IDs and individual failure labels (TWF, HDF, PWF, OSF, RNF) are excluded to avoid target leakage.

This is binary classification of failure conditions, not forecasting failure at a specified future time. The data are synthetic and the model is not validated for safety-critical use.

## Quick start

Use Python 3.11 or 3.12. From the repository directory:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.eda
python -m src.train
python -m streamlit run app.py
```

The dataset is downloaded automatically from UCI. If the download fails, download ai4i2020.csv from the dataset page, place it in data/, and rerun. Alternatively use `python -m src.train --csv /path/to/ai4i2020.csv`.

## Methodology

- Stratified 60/20/20 train/validation/test split; fixed random seed.
- Median/mode imputation, numerical scaling and one-hot encoding inside a pipeline fitted within each CV fold.
- Dummy baseline, logistic regression, random forest and histogram gradient boosting.
- Five-fold stratified grid search; select by mean average precision (AP), rather than accuracy on imbalanced data.
- Choose the alert threshold by maximizing validation F1. The held-out test is used only for evaluation and post-hoc interpretation.
- Report AP, ROC-AUC, precision, recall, F1, confusion matrix and permutation feature importance. F1 is an illustrative tradeoff; real operations require cost-based thresholds and independent validation.

## Results and verification

### AI4I results (reported local execution)

The local run reported 10,000 rows, 3.39% positive labels, and a stratified split of 6,000 training / 2,000 validation / 2,000 test rows. Histogram Gradient Boosting won model selection (31 maximum leaf nodes). The validation-selected alert threshold was 0.649617.

| Held-out test metric | Value |
|---|---:|
| Accuracy | 98.60% |
| ROC-AUC | 97.16% |
| Average precision | 83.68% |
| Precision | 79.41% |
| Recall | 79.41% |
| F1 | 79.41% |

Confusion matrix: TN=1918, FP=14, FN=14, TP=54. Cross-validation average precision: dummy 3.38%, logistic 45.12%, random forest 72.95%, gradient boosting 75.37%.

These results were supplied from the local run; they have not been independently reproduced in the authoring environment. A dashboard smoke test returned a 99.4% score for labeled failure UDI 51. This is not an independent test-set result. The revised UI has single-row prediction, validated batch CSV inference with downloadable results, and evaluation cards. Existing model artifacts can be reused without retraining.

An independent synthetic fixture verifies the training workflow offline:

```bash
python -m src.train --demo
python -m pytest -q
```

Demo outputs describe only that fixture, not AI4I. The two unit tests passed in the authoring environment. The revised Streamlit interface has not been browser-tested there. Model scores are not calibrated probabilities. Random splits may overestimate real-world performance where machine observations are correlated over time; future work should use time- or machine-grouped validation with real sensor history.

## Project layout

```text
src/data.py        Dataset download, schema, offline fixture
src/eda.py         Exploratory data analysis
src/train.py       Cross-validation, thresholding, evaluation
app.py             Streamlit inference dashboard
tests/             Leakage/schema and inference tests
.github/workflows/ CI tests on pushes and pull requests
```

Generated data, model binaries, figures and virtual environments are excluded from Git. Run training locally to generate artifacts/model.joblib and evaluation outputs. The online dashboard requires those generated artifacts or a separate training step; it is not deployed yet.

## Data attribution

Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C. Dataset licensed CC BY 4.0; dataset is downloaded separately. Project code: MIT.
