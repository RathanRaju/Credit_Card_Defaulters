# Credit Card Defaulters: Fraud Detection & Default Risk Modelling

![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-4C9A2A)
![XGBoost](https://img.shields.io/badge/XGBoost-boosting-EB5E28)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)

Two credit card risk problems, both built around **heavily imbalanced classes**:

| # | Problem | Data | Imbalance | Notebook |
|---|---------|------|-----------|----------|
| 1 | **Fraud detection**: is this transaction fraudulent? | 284,807 card transactions | 0.172% fraud (492 cases) | `Credit Card Fraud Detection.ipynb` |
| 2 | **Default prediction**: will this client miss next month's payment? | 30,000 credit card clients | 22.1% default (6,636 cases) | `Credit Card Fraud EDA.ipynb`* |

\* Despite its filename, `Credit Card Fraud EDA.ipynb` holds the default-prediction work on the UCI dataset.

The common thread is that **accuracy misleads on imbalanced data**. In both projects, a model that always predicts the majority class gets a higher accuracy than some of the trained models. So the evaluation here centres on recall, precision, F1, ROC-AUC, PR-AUC and the Matthews correlation coefficient (MCC).

---

## Results at a glance

| Problem | Best approach | Headline result | Why it matters |
|---------|---------------|-----------------|----------------|
| Fraud | Logistic Regression + **SMOTE inside cross-validation** | Catches **85.7% of frauds** (84 of 98) on the untouched 56,961-row test set; balanced accuracy **92.3%** | Flags only 1.3% of transactions to catch most fraud |
| Fraud | Logistic Regression (random undersampling) | CV ROC-AUC **0.976–0.980**; **92–94% accuracy** and **0.92–0.94 F1** on a balanced hold-out | Strongest ranking model across runs |
| Default | **XGBoost** (depth 3, 50 trees) | **82.2% accuracy**, ROC-AUC **0.771**, precision **69.7%** | Only model that clearly beats the 78.2% majority baseline |
| Default | Gaussian Naive Bayes (tuned) | Accuracy 66.0% → **78.0%** after tuning `var_smoothing` | Catches 51% of defaulters, but sits just below the baseline on accuracy |

---

## Repository contents

| File | What it is |
|------|------------|
| `Credit Card Fraud Detection.ipynb` | End-to-end fraud pipeline: scaling, undersampling, outlier removal, t-SNE/PCA, 4 tuned classifiers, SMOTE, evaluation |
| `Credit Card Fraud EDA.ipynb` | Default prediction on the UCI dataset: EDA, Gaussian Naive Bayes, XGBoost grid search |
| `default of credit card clients.xls` | UCI Default of Credit Card Clients dataset (30,000 × 24) |
| `*.png` | Figures exported from the fraud notebook (see [Figures](#figures)) |

The fraud dataset (`creditcard.csv`, about 150 MB) is not stored in the repo. See [How to reproduce](#how-to-reproduce).

---

## Part 1: Credit card fraud detection

### Dataset

- **Source:** [Credit Card Fraud Detection, ULB Machine Learning Group (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions made by European cardholders over two days in September 2013
- **Target:** `Class` (1 = fraud, 0 = legitimate): **492 frauds, 0.172%**
- **Features:** `V1`–`V28` are PCA components (anonymised for confidentiality), plus `Time` (seconds since the first transaction) and `Amount`
- **Data quality:** no missing values

![Class imbalance](Imbalanced_Data.png)

### Pipeline

```mermaid
flowchart LR
    A[Raw data<br/>284,807 rows] --> B[RobustScaler on<br/>Amount and Time]
    B --> C[Stratified hold-out<br/>227,846 train / 56,961 test]
    C --> D[Random undersampling<br/>492 fraud + 492 legit]
    D --> E[IQR outlier removal<br/>V14, V12, V10 → 947 rows]
    E --> F[t-SNE / PCA / SVD<br/>cluster check]
    F --> G[4 classifiers<br/>GridSearchCV]
    C --> H[SMOTE inside each CV fold<br/>+ RandomizedSearchCV LR]
    G --> I[Evaluate]
    H --> J[Evaluate on untouched<br/>original test set]
```

1. **Scaling.** `Amount` and `Time` are scaled with `RobustScaler`, which copes with outliers better than `StandardScaler`. The `V` features were already PCA-scaled.
2. **Hold-out split.** A `StratifiedKFold(n_splits=5)` split keeps the original fraud rate in both sets: **0.1729% train, 0.1720% test** (98 frauds in 56,961 test rows). This test set is kept apart and never resampled.
3. **Random undersampling.** The data is shuffled, then 492 legitimate transactions are sampled to match the 492 frauds, giving a 50/50 subsample of 984 rows.
4. **Correlation analysis (on the balanced subsample).** On the imbalanced data, correlations with `Class` are washed out. On the balanced subsample:
   - **Negative correlation with fraud:** `V17`, `V14`, `V12`, `V10` (lower values mean higher fraud likelihood)
   - **Positive correlation with fraud:** `V2`, `V4`, `V11`, `V19`
5. **Outlier removal (IQR × 1.5, fraud class only).**

   | Feature | Fraud-class outliers removed |
   |---------|-----------------------------:|
   | `V14` | 4 |
   | `V12` | 4 |
   | `V10` | 27 |

   The subsample shrinks from **984 → 975** (after `V14` and `V12`) **→ 947** rows (after `V10`).

6. **Dimensionality reduction.** t-SNE (3.4 s), PCA (0.08 s) and Truncated SVD (0.003 s) project the subsample to 2D. t-SNE separates fraud from non-fraud clearly, a good sign that the classes can be separated.
7. **Model selection.** Four classifiers are tuned with `GridSearchCV` on an 80/20 split of the 947-row subsample (757 train / 190 test).
8. **SMOTE done properly.** SMOTE runs **inside** each cross-validation fold through an `imblearn` pipeline, so synthetic samples never leak into validation folds. The final model is scored on the untouched original test set.

<details>
<summary><b>Hyperparameter search spaces</b></summary>

| Model | Grid |
|-------|------|
| Logistic Regression | `penalty`: l1, l2 · `C`: 0.001 – 1000 (7 values) |
| K-Nearest Neighbours | `n_neighbors`: 2–4 · `algorithm`: auto, ball_tree, kd_tree, brute |
| Support Vector Classifier | `C`: 0.5, 0.7, 0.9, 1 · `kernel`: rbf, poly, sigmoid, linear |
| Decision Tree | `criterion`: gini, entropy · `max_depth`: 2–3 · `min_samples_leaf`: 5–6 |
| LR + SMOTE | `RandomizedSearchCV` over the LR grid (`n_iter=4`), 5 folds |

</details>

### Results

#### A. Cross-validation on the undersampled training set (757 rows)

| Model | CV accuracy (tuned) | CV ROC-AUC (latest run) | CV ROC-AUC (earlier run, see chart) |
|-------|--------------------:|------------------------:|------------------------------------:|
| **Logistic Regression** | **94.46%** | **0.9758** | **0.9799** |
| Support Vector Classifier | 94.32% | 0.9745 | 0.9747 |
| K-Nearest Neighbours | 94.06% | 0.9385 | 0.9246 |
| Decision Tree | 93.66% | 0.9360 | 0.9174 |

Logistic Regression and SVC lead on ranking quality (ROC-AUC ≈ 0.975). KNN and the shallow decision tree trail by about 0.04–0.06.

#### B. Hold-out on the balanced test set (190 rows: 95 fraud / 95 legitimate)

| Model | Accuracy | Precision (fraud) | Recall (fraud) | F1 (fraud) | MCC | TP / FN / FP / TN |
|-------|---------:|------------------:|---------------:|-----------:|----:|:-----------------:|
| **Logistic Regression** | **92.1%** | 95.5% | 88.4% | 0.918 | **0.844** | 84 / 11 / 4 / 91 |
| Support Vector Classifier | **92.1%** | 93.5% | **90.5%** | **0.920** | 0.843 | 86 / 9 / 6 / 89 |
| K-Nearest Neighbours | 91.1% | **97.6%** | 84.2% | 0.904 | 0.829 | 80 / 15 / 2 / 93 |
| Decision Tree | 89.5% | 91.2% | 87.4% | 0.893 | 0.790 | 83 / 12 / 8 / 87 |

*Confusion matrix counts are worked back exactly from the saved classification reports. Only one integer solution fits each report.*

#### C. Real-world evaluation on the untouched test set (56,961 rows, 98 frauds)

This is the result that matters for deployment, because the test set keeps the true 0.17% fraud rate.

| Metric | LR + SMOTE | "Always legitimate" baseline |
|--------|-----------:|-----------------------------:|
| Accuracy | 98.79% | **99.83%** |
| Recall (fraud caught) | **85.7%** (84 / 98) | 0% |
| Precision (alerts that are real fraud) | 11.1% | n/a |
| F1 (fraud) | 0.197 | 0 |
| Specificity | 98.82% | 100% |
| False positive rate | 1.18% | 0% |
| Balanced accuracy | **92.3%** | 50% |
| MCC | **0.306** | 0 |
| Average precision (PR-AUC) | **0.74** | 0.0017 |
| Share of transactions flagged | 1.33% | 0% |
| False alerts per fraud caught | ≈ 8 | n/a |

**Confusion matrix (LR + SMOTE):** TP = 84 · FN = 14 · FP = 673 · TN = 56,190

The do-nothing baseline beats the model on accuracy (99.83% vs 98.79%) while catching **zero** fraud. That is why accuracy is the wrong metric here. Measured properly, the SMOTE model catches 6 in 7 frauds by reviewing about 1 in 75 transactions.

**Cross-validated SMOTE pipeline (5 folds on the 227,846-row training set):** accuracy 97.09% · precision 6.65% · recall **91.38%** · F1 0.123

**Average precision of the *undersampled* LR on the original test set:** 0.80 in the latest run. This beats SMOTE's 0.74 on ranking, but see the variance note below.

#### D. Run-to-run variability

The notebook shuffles the data without a fixed seed, so results move between runs. The exported charts (and the previous README) come from an earlier run. The tables above come from the latest outputs saved in the notebook.

| Metric | Earlier run (charts) | Latest saved run |
|--------|--------------------:|-----------------:|
| Undersampled LR, balanced test accuracy | 94.21% | 92.11% |
| Undersampled LR, balanced test F1 / MCC | 0.942 / 0.888 | 0.918 / 0.844 |
| LR + SMOTE, original test accuracy | 98.70% | 98.79% |
| LR CV ROC-AUC | 0.9799 | 0.9758 |
| LR + SMOTE, average precision | 0.75 | 0.74 |
| Undersampled LR, average precision on original test | **0.03** | **0.80** |

SMOTE results are stable (AP 0.74–0.75). Undersampling results swing widely (AP 0.03 → 0.80) because each run keeps a different 492 of the 284,315 legitimate transactions. That instability is a strong argument for SMOTE, or for averaging undersampling over many draws.

### Figures

| | |
|---|---|
| **Transaction amount and time distributions**<br/>![Distributions](Distribution%20of%20Transcation%20Amount%20and%20Time.png) | **Balanced subsample (50/50)**<br/>![Equally distributed classes](Equally%20Distributed%20Classes.png) |
| **Correlation matrix, imbalanced data (not for reference)**<br/>![Imbalanced correlation matrix](Imbalanced%20Correlation%20Matrix.png) | **ROC curves, top 4 classifiers (earlier run)**<br/>![ROC curve](ROC%20Curve.png) |
| **Undersampling precision–recall curve (earlier run, AP 0.03)**<br/>![Undersampling PR curve](UnderSampling.png) | **SMOTE precision–recall curve (earlier run, AP 0.75)**<br/>![Oversampling PR curve](OverSampling.png) |

**Confusion matrices on the balanced hold-out (earlier run)**

![Confusion matrices](Classification_Models.png)

### Key takeaways (fraud)

- **Logistic Regression is the most reliable model.** It has the highest ROC-AUC in both runs (0.976–0.980), with SVC a close second.
- **SMOTE beats undersampling for deployment.** It keeps all 284k legitimate transactions, gives stable results, and reaches 86% recall on real-distribution data.
- **The cost is false alarms.** About 8 legitimate transactions are flagged for every fraud caught. In production, blocking those cards would drive customer complaints, so alerts should go to step-up checks (an OTP or a call) rather than outright blocks, and the decision threshold should be set against the cost of a missed fraud versus a false alert.

---

## Part 2: Credit card default prediction

### Dataset

- **Source:** [Default of Credit Card Clients, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (Yeh & Lien, 2009)
- **Population:** 30,000 credit card clients of a Taiwanese bank, April–September 2005
- **Target:** `default payment next month`, **6,636 defaults (22.12%)**
- **23 features:**
  - `LIMIT_BAL`: credit limit (NT$)
  - Demographics: `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`
  - `PAY_0`, `PAY_2`–`PAY_6`: repayment status, September back to April (−1 = paid on time, 1–9 = months delayed)
  - `BILL_AMT1`–`BILL_AMT6`: monthly bill statement amounts
  - `PAY_AMT1`–`PAY_AMT6`: monthly amounts repaid
- **Data quality:** no missing values

**EDA finding:** the pair plot and correlation heatmap show strong correlation within the `PAY_*` and `BILL_AMT*` groups. A client who misses one payment tends to miss the next, and unpaid bills roll over. These columns were kept, because dropping them would throw away the payment-history signal.

### Method

1. **Split:** 67/33 train/test (`random_state=42`), giving 20,100 train and 9,900 test rows (2,158 defaulters, 21.8%)
2. **Scaling:** `StandardScaler`
3. **Gaussian Naive Bayes:** baseline, then `GridSearchCV` over 11 values of `var_smoothing` (5 folds). Best: `var_smoothing = 0.5` (CV accuracy 78.47%)
4. **XGBoost:** `GridSearchCV` over `n_estimators` ∈ {50, 100, 130} × `max_depth` ∈ 3–10 × 3 seeds, which is 72 candidates and 360 fits. Best: `max_depth = 3`, `n_estimators = 50` (CV accuracy 81.97%). The final model uses `learning_rate = 0.1`.

### Results (test set: 9,900 clients)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | MCC | TP / FN / FP / TN |
|-------|---------:|----------:|-------:|---:|--------:|-------:|----:|:-----------------:|
| Majority baseline ("no one defaults") | 78.20% | n/a | 0% | 0 | 0.500 | 0.218 | 0 | 0 / 2,158 / 0 / 7,742 |
| Gaussian NB (default) | 66.03% | 35.5% | **68.5%** | 0.468 | 0.727 | 0.475 | 0.283 | 1,478 / 680 / 2,683 / 5,059 |
| Gaussian NB (tuned, `var_smoothing=0.5`) | 77.99% | 49.5% | 51.0% | **0.503** | 0.718 | 0.470 | 0.361 | 1,101 / 1,057 / 1,122 / 6,620 |
| **XGBoost** (depth 3, 50 trees) | **82.19%** | **69.7%** | 32.4% | 0.442 | **0.771** | **0.528** | **0.390** | 699 / 1,459 / 304 / 7,438 |

*The two Naive Bayes accuracies (66.03% and 77.99%) are saved in the notebook. The other metrics, and all XGBoost results, come from re-running the notebook's own code on the same split (December 2026; scikit-learn 1.9, xgboost 3.4), because the XGBoost cells in the saved notebook were never executed. The re-run reproduces both saved accuracies exactly.*

**Most important features (XGBoost):**

| Feature | Importance |
|---------|-----------:|
| `PAY_0`: repayment status, most recent month | **38.2%** |
| `PAY_2`: repayment status, 2 months back | 12.9% |
| `PAY_3` | 6.5% |
| `PAY_4` | 5.9% |
| `PAY_AMT3` | 4.4% |
| `PAY_AMT1` | 3.7% |

Together, the six repayment-status features (`PAY_0`–`PAY_6`) account for **about 70%** of the model's importance. Recent payment behaviour predicts default far better than demographics or credit limit.

### Key takeaways (default)

- **Beat the baseline first.** Tuning Naive Bayes lifted accuracy from 66.0% to 78.0%, yet that still sits slightly below the 78.2% a model scores by predicting that no one defaults. XGBoost is the only model that clearly beats it.
- **XGBoost ranks best but is cautious.** It has the highest ROC-AUC (0.771), PR-AUC (0.528) and MCC (0.390). At the default 0.5 threshold, though, it catches only about 1 in 3 defaulters. Lowering the threshold would trade precision for recall, which is usually the right trade in credit risk.
- **Pick the model by cost.** Untuned Naive Bayes catches the most defaulters (68.5%) but flags many good clients. The best choice depends on the cost of a missed default compared with an unnecessary intervention.

---

## Limitations & next steps

- **Reproducibility:** set `random_state` on every shuffle and sampling step in the fraud notebook. Today, results vary between runs (see [run-to-run variability](#d-run-to-run-variability)).
- **Evaluation on the true distribution:** the undersampled models are scored on a balanced 190-row test set, which inflates precision. Scoring them on the untouched 56,961-row test set, as done for SMOTE, would give a fair comparison.
- **Scaler leakage (default notebook):** the test set is scaled with its own `StandardScaler` fit. Using the training scaler is the correct approach, and it slightly improves XGBoost (ROC-AUC 0.771 → 0.778, recall 32.4% → 35.7%).
- **Threshold tuning and cost-sensitive learning:** tune decision thresholds on precision–recall curves; try `class_weight="balanced"` and XGBoost `scale_pos_weight`.
- **Stronger models and explainability:** LightGBM/CatBoost, probability calibration, and SHAP values for per-decision explanations.
- **Fairness:** `SEX`, `AGE` and `MARRIAGE` are protected characteristics. A real credit-scoring model should be audited for bias, or should exclude them.

---

## How to reproduce

```bash
git clone https://github.com/RathanRaju/Credit_Card_Defaulters.git
cd Credit_Card_Defaulters

python -m venv .venv && source .venv/bin/activate
pip install numpy pandas scikit-learn imbalanced-learn xgboost matplotlib seaborn xlrd jupyter

# Fraud data: download creditcard.csv from Kaggle into the repo root
# https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

jupyter notebook
```

- `Credit Card Fraud Detection.ipynb` needs `creditcard.csv`
- `Credit Card Fraud EDA.ipynb` reads `default of credit card clients.xls` (included; `xlrd` is needed to open `.xls` files)
- The fraud notebook first installs `tensorflow` and `imblearn` with pip. TensorFlow is imported but not used, so it can be skipped.

## Tech stack

Python 3.9 · pandas · NumPy · scikit-learn · imbalanced-learn (SMOTE) · XGBoost · Matplotlib · Seaborn · Jupyter

## Acknowledgements

- Fraud data: Worldline and the Machine Learning Group of ULB (Université Libre de Bruxelles), via [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Default data: Yeh, I. C., & Lien, C. H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* Expert Systems with Applications, 36(2). Via the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- The fraud notebook's structure follows Janio Bachmann's Kaggle notebook [Credit Fraud: Dealing with Imbalanced Datasets](https://www.kaggle.com/code/janiobachmann/credit-fraud-dealing-with-imbalanced-datasets)

## Author

**Rathan Raju**, Senior Data Analyst · [GitHub](https://github.com/RathanRaju)
