# Telco Customer Churn Prediction - Assignment 2

## 1. Problem Statement
The objective of this project is to predict customer churn for a telecommunications company. Churn prediction allows the company to identify customers who are likely to cancel their service and take proactive measures to retain them. This assignment involves:
- Implementing 6 different classification models.
- Evaluating them using multiple metrics.
- Building an interactive Streamlit web application for demonstration.

## 2. Dataset Description
- **Dataset Name**: Telco Customer Churn
- **Source**: Kaggle / GitHub (Treselle Systems)
- **Features**: 21 features including demographics (Gender, Senior Citizen), services (Internet, Phone), and account information (Tenure, Charges).
- **Instances**: 7,043 rows.
- **Target Variable**: `Churn` (Yes/No).

## 3. Models Used & Comparison
The following 6 classification models were implemented and evaluated:

1.  Logistic Regression
2.  Decision Tree Classifier
3.  K-Nearest Neighbor (kNN)
4.  Naive Bayes (Gaussian)
5.  Ensemble Model - Random Forest
6.  Ensemble Model - XGBoost

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 0.815 | 0.861 | 0.677 | 0.579 | 0.624 | 0.506 |
| **Decision Tree** | 0.727 | 0.655 | 0.484 | 0.499 | 0.491 | 0.305 |
| **kNN** | 0.757 | 0.779 | 0.545 | 0.504 | 0.524 | 0.362 |
| **Naive Bayes** | 0.758 | 0.843 | 0.529 | 0.775 | 0.629 | 0.477 |
| **Random Forest** | 0.798 | 0.831 | 0.665 | 0.480 | 0.558 | 0.441 |
| **XGBoost** | 0.798 | 0.844 | 0.645 | 0.525 | 0.579 | 0.452 |

## 4. Observations
- **Logistic Regression** performed surprisingly well, achieving the highest F1 Score (0.624) and MCC (0.506), suggesting linear separability features are strong.
- **Naive Bayes** achieved the highest **Recall** (0.775). In churn prediction, high recall is often preferred to identify as many at-risk customers as possible, even at the cost of some false positives.
- **Random Forest and XGBoost** showed good Accuracy (~80%) and AUC (~0.84) but lagged slightly behind Logistic Regression in F1 score on this test set.
- **Decision Tree** had the lowest performance across most metrics, likely due to overfitting.
- **Imbalanced Class**: The dataset has more "No Churn" than "Churn" examples, which makes Accuracy a less reliable metric than F1 or MCC.

## 5. How to Run
1.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
2.  **Train models** (if needed):
    ```bash
    python src/train_models.py
    ```
3.  **Run Streamlit App**:
    ```bash
    streamlit run app.py
    ```

## 6. Deployment on Streamlit Community Cloud
This app is ready for deployment. Follow these steps:
1.  Push this repository to GitHub.
2.  Go to [Streamlit Community Cloud](https://streamlit.io/cloud).
3.  Connect your GitHub account.
4.  Select this repository (`app.py` as the main file).
5.  Click **Deploy**.
