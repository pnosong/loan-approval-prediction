# Loan Approval Prediction & Credit-Risk Analysis

**MSc in Artificial Intelligence, TU Dublin: Data Analytics (2025)**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![SHAP](https://img.shields.io/badge/SHAP-explainability-FF0051)
![uv](https://img.shields.io/badge/uv-package%20manager-DE5FE9)

This project predicts loan approval decisions on **50,000 synthetic loan applications** (US & Canada) and explains what drives them. It answers three research questions:

1. **Predictive modelling:** which model maximises ROC-AUC?
2. **Feature importance:** what are the key drivers of approval?
3. **Business policy:** how do approval rates differ across product types and loan intents?

## Workflow

```mermaid
flowchart LR
    A[(Kaggle: Realistic Loan<br/>Approval Dataset)] --> B[01 Data exploration<br/>distributions · correlations]
    B --> C[02 Data preparation<br/>outliers · encoding · scaling · split]
    C --> D[03 Modelling<br/>LogReg · RF · XGBoost · LightGBM]
    D --> E[SHAP explainability<br/>global + local]
    D --> F[04 Business analysis<br/>risk profiles · product & intent]
```

## Results

| Model | ROC-AUC | F1 | Precision | Recall | Accuracy |
|---|---|---|---|---|---|
| **LightGBM** | **0.982** | 0.931 | 0.920 | 0.942 | 0.923 |
| XGBoost | 0.982 | 0.931 | 0.920 | 0.943 | 0.923 |
| Random Forest | 0.972 | 0.916 | 0.908 | 0.924 | 0.907 |
| Logistic Regression | 0.926 | 0.858 | 0.846 | 0.871 | 0.841 |

| Model comparison | SHAP summary |
|---|---|
| ![ROC](outputs/figures/03_roc_curves.png) | ![SHAP](outputs/figures/03_shap_summary_plot.png) |

## Project structure

```
notebooks/
  01_data_exploration.ipynb
  02_data_preparation.ipynb
  03_modeling.ipynb
  04_business_analysis.ipynb
  main.ipynb                 end-to-end version
outputs/figures/             saved charts
data/raw, data/processed     (empty: dataset not included)
pyproject.toml, uv.lock      reproducible environment
```

## How to run

```bash
uv sync                                   # install dependencies
# Download the dataset from Kaggle into data/raw/:
# https://www.kaggle.com/datasets/parthpatel2130/realistic-loan-approval-dataset-us-and-canada
uv run jupyter lab                        # run notebooks 01 → 04
```
