# Credit Risk Prediction

Predicting whether a bank client is a **good or bad credit risk** using classic machine-learning models, trained and compared on the German Credit dataset.

## Goal

Given 20 attributes of a loan applicant (account status, credit history, loan amount, duration, savings, employment, age, ...), predict whether the client is likely to repay the loan (**good**, class `1`) or not (**bad**, class `2`).

## Dataset

[Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) from the UCI Machine Learning Repository: 1,000 clients, 20 attributes, 700 good / 300 bad.

> Hofmann, H. (1994). *Statlog (German Credit Data)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77 (license: CC BY 4.0)

## Method

1. **Preprocessing**: categorical attributes (e.g. `A11`, `A34`) are encoded as numbers (`OrdinalEncoder`), then all features are standardized (`StandardScaler`).
2. **Train/test split**: 80% training, 20% test.
3. **Class imbalance**: the training set is cleaned with **Tomek Links** undersampling (`imbalanced-learn`), which removes ambiguous "good" clients near the class border.
4. **Models**, each tuned with a 5-fold cross-validated grid search (`GridSearchCV`):
   - Logistic Regression
   - Support Vector Machine (SVM)
   - Decision Tree
   - K-Nearest Neighbors (KNN)
5. **Evaluation** on the test set: precision, recall, F1-score and a confusion matrix for each model, plus extra plots (KNN accuracy vs. *k*, a depth-4 decision tree, a 2-D logistic-regression decision boundary).

## Results

Test-set results (200 clients) from one run:

| Model | Best hyperparameters | Accuracy | Recall on bad clients |
|---|---|---|---|
| **Logistic Regression** | `C=0.01`, `solver=liblinear` | **0.80** | **0.64** |
| **SVM** | `kernel=linear`, `C=0.1` | **0.80** | 0.61 |
| Decision Tree | `criterion=gini`, `min_samples_leaf=4` | 0.73 | 0.56 |
| KNN | `k=5`, `weights=distance` | 0.73 | 0.42 |

Linear models (Logistic Regression and SVM) perform best. Detecting bad clients is the harder part: even the best model only catches about 2 out of 3 of them. That matters because, for a bank, lending to a bad client costs much more than refusing a good one.

*The decision tree has no fixed random seed, so its numbers can change slightly between runs.*

## How to run

```bash
pip install -r requirements.txt
python ML/cdw.py
```

The script prints the results of each model in the terminal and opens the plots one after another (close each window to continue).

## Project structure

```
ML/
├── cdw.py        # full pipeline: preprocessing, training, tuning, evaluation, plots
└── german.csv    # German Credit dataset (no header row, column 20 = class)
```

*Code comments are in French.*
