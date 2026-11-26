# House Prices: Advanced Regression Techniques

**Author:** Tatev Arustamyan
**Course:** Picsart AI/ML, Classical Machine Learning (final project)

## Goal
Predict the sale price of 1459 houses (Kaggle competition) using regression models. Metric: RMSE on log(SalePrice).

## How to run
1. Put the 4 Kaggle files into data/raw/ (train.csv, test.csv, data_description.txt, sample_submission.csv).
2. Run notebooks/01_EDA.ipynb. It cleans the data and saves data/processed/train_processed.csv and test_processed.csv.
3. Run notebooks/02_Models.ipynb. It trains the models, saves results/model_comparison.csv and submissions/submission_ridge.csv.
All random seeds use random_state=42. Notebooks were run in Google Colab.

## What I did
- EDA: filled missing values (NA = "none" where the description says so), plotted distributions and correlations, removed 2 outliers from train, created new features (TotalSF, TotalBath, HouseAge), one-hot encoded categories for train and test together.
- Models (5-fold cross-validation, RMSE on log price): Baseline, Ridge, Random Forest, XGBoost, tuned Ridge and XGBoost with GridSearchCV.

## Results
| Model | CV RMSE |
|---|---|
| Baseline (mean) | 0.399 |
| Random Forest | 0.136 |
| Ridge (alpha=10) | 0.131 |
| XGBoost | 0.1225 |
| XGBoost (tuned) | 0.121 |
| Ridge (tuned, alpha=500) | 0.119 |

Winner: Ridge (alpha=500).
Kaggle public score: 0.13803 (screenshot: submissions/kaggle_score.png).

Error analysis: the biggest mistakes are on very cheap houses, many of them sold under unusual conditions (Abnorml, Family, Partial).

## Sources and AI tools
- AI tool: Claude (Anthropic) helped me understand the task and write and explain the code.
- Libraries: pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost.
- Data: Kaggle House Prices competition.
