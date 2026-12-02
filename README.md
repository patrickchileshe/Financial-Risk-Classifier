# Financial-Risk-Classifier
A machine learning project that predicts whether a loan applicant is likely to default, comparing two models and explaining which factors drive risk.

#Problem

Lenders need to identify risky applicants while still approving good ones. Defaults are rare, so accuracy alone is misleading. This project focuses on recall (defaults caught) and ROC-AUC (ranking quality).

#Approach
Load and explore the data (missing values, class balance)
Clean errors (impossible ages, duplicates)
Split into 80% training / 20% testing, keeping the default rate equal in both
Preprocess inside a scikit-learn Pipeline (median imputation, scaling, one-hot encoding) to avoid data leakage
Train and compare Logistic Regression and Random Forest with class weighting for imbalance
Evaluate with ROC-AUC, precision, recall and a confusion matrix
Explain results with feature importance

#Results

Replace with your real results after running on the Kaggle data.

Model	ROC-AUC	Default recall	Default precision
Logistic Regression	x.xx	x%	x%
Random Forest	x.xx	x%	x%

Top drivers of default risk: list the top 3 from the feature importance chart.

#Tech stack
Language: Python 3.9+
Libraries: scikit-learn, pandas, NumPy, Matplotlib
Getting started
bash
pip install -r requirements.txt
python risk_classifier.py
Download the Credit Risk Dataset from Kaggle and place credit_risk_dataset.csv in the same folder (or edit DATA_PATH in the script).
If the file is missing, the script runs on generated demo data and prints a warning. Demo results are not meaningful.

Charts are saved as roc_curves.png, confusion_matrix.png and feature_importance.png.

#Limitations
Historical data may contain bias; a real lender would need fairness checks
Probability thresholds should be tuned to the cost of a missed default versus a wrongly rejected applicant
No hyperparameter tuning or cross-validation yet
Possible improvements
Cross-validation and hyperparameter tuning
Gradient boosting (e.g. XGBoost)
SHAP values for per-applicant explanations
Deploy as a Streamlit app

#Author
Patrick Chileshe
