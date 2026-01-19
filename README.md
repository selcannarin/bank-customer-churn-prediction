# Bank Customer Churn Prediction

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![ML](https://img.shields.io/badge/Machine%20Learning-End--to--End-orange.svg)]()

An end-to-end machine learning pipeline for **customer churn prediction** in banking/telecom domains.  
The project focuses on **robust model comparison, optimization, interpretability, and decision-oriented evaluation** rather than single-model accuracy.

---

## Overview
Customer churn prediction is a critical business problem requiring both strong predictive performance and reliable decision-making.  
This project implements a **production-oriented ML pipeline** including:

- Multi-model benchmarking  
- Imbalance-aware learning strategies  
- Hyperparameter optimization  
- Ensemble learning  
- Explainability and calibration analysis  
- Business-driven threshold optimization  

---

## Key Methodology
- **Models**: LightGBM, XGBoost, CatBoost, Random Forest, Gradient Boosting, Logistic Regression  
- **Imbalance Handling**: SMOTE, Borderline-SMOTE, SMOTEENN, ROS, RUS, Class Weights  
- **Optimization**: Optuna (50 trials)  
- **Evaluation**: Stratified 5-fold CV, ROC-AUC, F1, Precision, Recall  
- **Interpretability**: SHAP, permutation importance  
- **Decision Analysis**: Probability calibration and cost-sensitive threshold selection  

---

## Dataset
- **Source**: Bank Customer Churn Dataset  
- **Size**: 10,002 customers  
- **Target**: `Exited` (binary churn indicator)  
- **Class imbalance**: 20.4% churn rate  

---

## Project Structure
```text
customer-churn/
├── data/
│ └── churn.csv
├── main.py
├── requirements.txt
└── outputs/
```

---

## Running the Pipeline
```bash
python main.py
```

---

## Pipeline Overview
The pipeline is designed as a fully automated and evaluation-driven workflow and includes:

- Data preprocessing and feature encoding  
- Class imbalance handling experiments  
- Hyperparameter optimization  
- Stratified cross-validation  
- Model explainability analysis  
- Threshold selection and probability calibration  
- Ensemble model training  
- Statistical comparison of competing models  

---

## Results

### Model Performance (Test Set)

| Model | ROC-AUC | F1 |
|------|--------|----|
| **Stacking Ensemble** | **0.8690** | 0.603 |
| Tuned LightGBM | 0.8684 | 0.600 |
| Random Forest | 0.8670 | 0.585 |
| CatBoost | 0.8646 | **0.604** |

---

### Threshold Optimization

| Strategy | Threshold | Precision | Recall | F1 |
|--------|----------|-----------|--------|----|
| Default | 0.50 | 0.772 | 0.490 | 0.600 |
| **Max F1** | **0.33** | 0.620 | 0.654 | **0.637** |
| Cost-Sensitive | 0.19 | 0.487 | 0.797 | 0.604 |

---

### Calibration Quality
- **Brier Score**: 0.1006  
- **Expected Calibration Error (ECE)**: 0.0153  

The model demonstrates **strong probability calibration**, making predictions suitable for decision-oriented use cases.

---

## Business Insights
Analysis reveals that higher churn risk is associated with:

- Age above 45  
- Low product diversity (1 or 4 products)  
- Inactive membership  
- High account balance  
- Geography-specific behavioral patterns  

These findings support **targeted retention strategies**, enabling more efficient intervention compared to uniform customer treatment.

---

## Notes
This project was developed as part of **graduate-level coursework** with an emphasis on:

- Model robustness and generalization  
- Statistical validity of comparisons  
- Model interpretability  
- Business-aligned threshold selection  

The objective was not only to predict churn, but to **enable reliable and actionable decision-making**.

