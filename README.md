# Financial Risk Classifier

A machine learning project that predicts whether a loan applicant is likely to **default**, comparing two models and explaining which factors drive risk.

**Kaggle notebook:** _add your public notebook link here_

## Problem
Lenders need to identify risky applicants while still approving good ones. Defaults are the minority outcome (about 22% of loans here), so accuracy alone is misleading. This project focuses on **recall** (share of real defaults caught), **precision** (share of flagged applicants who really default) and **ROC-AUC** (how well the model ranks risky applicants above safe ones).

## Data
[Credit Risk Dataset](https://www.kaggle.com/) on Kaggle: 32,581 loan records with applicant age, income, home ownership, employment length, loan purpose, loan grade, loan amount, interest rate and a default flag (`loan_status`).

- Missing values: `loan_int_rate` (3,116 rows) and `person_emp_length` (895 rows), filled with the median
- Cleaned by removing duplicates and impossible ages, leaving roughly 32,400 rows
- Test set: 6,483 loans (1,418 defaults)

## Approach
1. Explore the data (missing values, class balance)
2. Clean errors (impossible ages, duplicates)
3. Split into 80% training / 20% testing, keeping the default rate equal in both
4. Preprocess inside a scikit-learn Pipeline (median imputation, scaling, one-hot encoding) to avoid data leakage
5. Train and compare **Logistic Regression** and **Random Forest**, with class weighting to handle imbalance
6. Evaluate with ROC-AUC, precision, recall and a confusion matrix
7. Explain results with feature importance

## Results

| Model | Accuracy | ROC-AUC | Default recall | Default precision |
|---|---|---|---|---|
| Logistic Regression | 81% | 0.869 | 77% | 55% |
| **Random Forest** | **92%** | **0.926** | 75% | **89%** |

**Random Forest performed best overall.** Logistic Regression caught slightly more defaults (77% vs 75%) but wrongly flagged many more good customers (precision 55% vs 89%). Which model is better in practice depends on the relative cost of a missed default versus a rejected good applicant.

### What drives default risk
Top features by Random Forest importance:

| Feature | Importance |
|---|---|
| Loan amount as a share of income | 22.5% |
| Applicant income | 15.9% |
| Loan interest rate | 12.8% |
| Loan grade D | 6.7% |
| Loan amount | 6.6% |

In short, **how large the loan is relative to income** is the strongest signal, followed by income itself and the interest rate. Feature importance shows which inputs the model relies on, not the direction of the effect or causation.

### Charts
Save the charts from your Kaggle output into a `charts` folder:

![ROC curves](charts/roc_curves.png)
![Confusion matrix](charts/confusion_matrix.png)
![Feature importance](charts/feature_importance.png)

## Tech stack
- **Language:** Python 3.9+
- **Libraries:** scikit-learn, pandas, NumPy, Matplotlib

## Getting started
```bash
pip install -r requirements.txt
python risk_classifier.py
```
1. Download the Credit Risk Dataset from Kaggle and place `credit_risk_dataset.csv` in the same folder (or edit `DATA_PATH` in the script). On Kaggle, add it through **Add Input > Datasets**.
2. If the file is missing, the script runs on generated demo data and prints a warning. Demo results are not meaningful.

## Limitations
- **Possible leakage:** loan grade and interest rate are usually set by the lender after assessing risk, so they may not be available when making an original decision. Re-running without them would show how much the model depends on them.
- Results come from a single train/test split, with no cross-validation or hyperparameter tuning
- The default threshold of 0.5 was not optimised for business costs
- Historical lending data may contain bias, so a real lender would need fairness checks
- Missing values were filled with the median, which may hide patterns in why data is missing

## Possible improvements
- Cross-validation and hyperparameter tuning
- Tune the decision threshold to balance missed defaults against rejected good customers
- Gradient boosting (e.g. XGBoost) and a comparison
- SHAP values for per-applicant explanations
- Deploy as a Streamlit app

## Author
Patrick Chileshe | [LinkedIn](#) | [GitHub](#)
