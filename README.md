# Aman Gupta - 2025ad05051
# Machine Learning Assignment - 2: Classification Models & Deployment

## a. Problem Statement
The goal of this project is to predict customer churn for a telecommunications company based on demographic attributes and service options.

## b. Dataset Description
* **Dataset:** Telco Customer Churn
* **Source:** Kaggle / UCI ML Repository
* **Total Instances:** 7,043 rows
* **Total Features:** 20 predictor features + 1 target (`Churn`)

## c. GitHub Repository Link
https://github.com/2025ad05051-aman-gupta/ml-assignment-2

## d. Models Used & Performance Metrics

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.7991 | 0.8403 | 0.6426 | 0.5481 | 0.5916 | 0.4621 |
| **Decision Tree** | 0.7850 | 0.8217 | 0.6035 | 0.5535 | 0.5774 | 0.4343 |
| **kNN** | 0.7537 | 0.7751 | 0.5387 | 0.5027 | 0.5201 | 0.3551 |
| **Naive Bayes** | 0.7466 | 0.8201 | 0.5160 | 0.7326 | 0.6055 | 0.4413 |
| **Random Forest** | 0.7921 | 0.8228 | 0.6392 | 0.4973 | 0.5594 | 0.4318 |
| **Gradient Boosting** | **0.8013** | **0.8449** | **0.6655** | 0.5053 | 0.5745 | 0.4552 |

### Observations on Model Performance

| ML Model Name | Observation about Model Performance |
| :--- | :--- |
| **Logistic Regression** | Performed strongly with an accuracy of 79.91%, AUC of 0.8403, and highest overall MCC (0.4621) and F1 Score (0.5916). |
| **Decision Tree** | Captured non-linear patterns well but suffered from moderate overfitting on test data, achieving an accuracy of 78.50%. |
| **kNN** | Delivered lower overall metric scores (Accuracy 75.37%, MCC 0.3551) due to high feature dimensionality. |
| **Naive Bayes** | Delivered the highest recall (73.26%), making it effective at catching churners despite lower overall precision (51.60%). |
| **Random Forest (Ensemble)** | Improved variance reduction over single Decision Trees with 79.21% accuracy and 0.8228 AUC. |
| **Gradient Boosting (Overall Winner)** | **Overall Winner!** Delivered the highest overall Accuracy (80.13%), AUC (0.8449), and Precision (66.55%). |
