# Credit Card Fraud Detection

Machine learning pipeline for detecting fraudulent credit card transactions under extreme class imbalance, where only 0.173% of records are fraud.

The project compares Logistic Regression against Random Forest, tests whether IQR based outlier removal on transaction amount helps or hurts, and tunes the decision threshold to balance precision and recall.

## Dataset

The [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle contains transactions made by European cardholders over two days in September 2013.

| Property | Value |
| :-- | :-- |
| Rows | 284,807 |
| Columns | 31 |
| Fraud cases | 492 (0.173%) |
| Legitimate cases | 284,315 (99.827%) |
| Missing values | 0 |

Features `V1` through `V28` are PCA components released to protect confidentiality. Only `Time`, `Amount`, and `Class` are in their original form.

![Class distribution](assets/class_distribution.png)

The dataset is not tracked in this repository. Download `creditcard.csv` from Kaggle and place it at `data/creditcard.csv`.

## Setup

```bash
git clone https://github.com/Zeni1210/credit-card-fraud-detection.git
cd credit-card-fraud-detection

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Place the dataset, then run the notebook:

```bash
jupyter notebook notebooks/credit_card_fraud_detection.ipynb
```

Expected layout:

```
credit-card-fraud-detection/
├── data/
│   └── creditcard.csv
├── notebooks/
│   └── credit_card_fraud_detection.ipynb
├── requirements.txt
└── README.md
```

## Exploratory analysis

Transaction amounts are heavily right skewed, with a median of 22.00 and a maximum of 25,691.16. Fraudulent transactions have a higher mean amount (122.21 vs 88.29) but a much lower median (9.25 vs 22.00), so fraud tends to cluster in small test charges with a long tail of large ones.

![Transaction amount by class](assets/amount_by_class.png)

Applying the 1.5 IQR rule to `Amount` flags 31,904 transactions as outliers, 11.2% of the dataset. Those outliers contain 91 fraud cases, meaning 18.5% of all fraud sits in the tail that a naive cleaning step would delete. The fraud rate inside the outlier group is 0.285%, well above the overall rate of 0.173%.

This is the central tension of the project. Outlier removal makes the data tidier and it also throws away fraud.

## Modeling

Both models use `class_weight="balanced"` to compensate for the imbalance. The split is 80/20 and stratified on `Class`, so the fraud ratio is preserved across train and test.

Scaling is applied to `Time` and `Amount` only, fitted on the training set and applied to the test set, so no test statistics leak into training.

| Model | Data | Precision | Recall | F1 | ROC-AUC |
| :-- | :-- | :-- | :-- | :-- | :-- |
| Logistic Regression | Original | 0.061 | 0.918 | 0.114 | 0.972 |
| Logistic Regression | IQR filtered | 0.073 | 0.938 | 0.136 | 0.981 |
| Random Forest | Original | 0.672 | 0.857 | 0.753 | 0.980 |
| Random Forest | IQR filtered | 0.785 | 0.913 | 0.844 | 0.979 |

Logistic Regression catches most fraud but at unusable precision. At 0.061, roughly 15 out of every 16 flagged transactions are false alarms. The high ROC-AUC of 0.972 shows why that metric is misleading on imbalanced data: it looks strong while the model is practically unusable.

Random Forest lifts precision by more than a factor of ten at a small cost in recall.

![ROC curve comparison](assets/roc_comparison.png)

The IQR filtered rows are not a fair comparison, because filtering removes rows from the test set as well. The easiest fraud cases stay and the hardest ones disappear, which inflates the score.

## Final pipeline

The final model fixes that by filtering only the training set. IQR bounds are computed on training data, applied to training data, and the model is then evaluated on the untouched test set of 56,962 transactions containing all 98 fraud cases.

Filtering removes 25,476 training rows and 74 fraud cases, leaving 320 fraud examples to learn from.

![Random Forest confusion matrix](assets/cm_rf_original.png)

| Configuration | Precision | Recall | F1 | ROC-AUC |
| :-- | :-- | :-- | :-- | :-- |
| Default threshold 0.500 | 0.771 | 0.827 | 0.798 | 0.985 |
| Tuned threshold 0.789 | 0.902 | 0.755 | 0.822 | 0.985 |

The threshold is selected by sweeping the precision recall curve and taking the point that maximizes F1.

![Precision and recall trade-off](assets/precision_recall_tradeoff.png)

Raising the threshold from 0.500 to 0.789 lifts precision from 0.771 to 0.902 and costs about 7 points of recall. Which setting is correct depends on business cost. A bank that pays more for an angry customer than for a missed charge wants the higher threshold. A bank absorbing the loss on every undetected fraud wants the lower one.

## Findings

Accuracy is meaningless here. A model predicting "legitimate" for every transaction scores 99.83%.

ROC-AUC is close to useless as a headline metric on this data. Logistic Regression reached 0.972 with a precision of 0.061.

Outlier removal is not free. The IQR rule discarded 18.5% of all fraud cases, and the group it discarded had a fraud rate 65% above the dataset average.

Preprocessing has to sit inside the train/test boundary. Both scaling and outlier filtering were originally applied to the full dataset, which quietly leaked information, and both were corrected to fit on training data only.

Threshold tuning is where most of the practical gain came from. Moving off the default 0.5 improved precision by 13 points without retraining anything.

## Tech stack

Python 3.12, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Plotly, Jupyter.

## Possible extensions

Gradient boosting with XGBoost or LightGBM, SMOTE and other resampling strategies, cost sensitive evaluation weighted by transaction amount, time aware validation instead of random splits, and SHAP values for per prediction explanations.

## License

MIT
