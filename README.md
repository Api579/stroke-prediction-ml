# Stroke Prediction: Demographic vs Health Factors

Do **demographic factors** (age, gender, marital status, residence) or **health factors** (hypertension, heart disease, glucose level, BMI, smoking) better predict stroke?

Originally a group project for an NTU machine learning module (Team of 3: Tay Yuyang, Apichart Yapakdee, Wai Yan Myint). After the course I reworked the analysis to fix a data leakage problem and evaluate it properly, with AI assistance (Claude).

## Results (v2, leakage-free)

Logistic regression vs random forest, stratified 5-fold cross-validation on the training set, SMOTE applied to training folds only:

| Features | Model | Recall | Precision | ROC-AUC |
|---|---|---|---|---|
| Demographic | Logistic regression | 0.77 | 0.13 | 0.83 |
| Health | Logistic regression | 0.58 | 0.10 | 0.70 |
| All | Logistic regression | 0.81 | 0.14 | **0.84** |
| All | Random forest | 0.21 | 0.11 | 0.81 |

On the untouched test set (1,022 patients, 50 strokes), the best model (logistic regression, all features) reached **ROC-AUC 0.83 and caught 80% of strokes**. About **13 in every 100 patients it flags** actually had a stroke.

**Findings**
- Demographic factors predict stroke better than health factors (ROC-AUC 0.83 vs 0.70), and that advantage is almost entirely **age**.
- Without balancing, the model reaches 95% accuracy by predicting "no stroke" for almost everyone: it catches 1 of 50 strokes.
- Logistic regression generalised better than a random forest on this small dataset.

## The leakage fix

The original notebook (`ML_code.ipynb`) applied SMOTE oversampling to the **whole dataset before splitting** it into training and test sets. Synthetic copies of training patients therefore ended up in the test set, which inflated the scores.

`ML_code_v2.ipynb` splits first, then applies SMOTE inside an `imblearn` pipeline so it only ever touches training data. The test set stays real and imbalanced (about 5% strokes).

| | Precision | Recall |
|---|---|---|
| v1 method (SMOTE before split) | 0.75 | 0.82 |
| v2 method (SMOTE on training data only) | 0.13 | 0.80 |

The honest precision is much lower: on real data, most alerts are false alarms. That's the number that would hold up in practice.

## Limitations

A small dataset (249 stroke cases out of 5,109) from a single public source, with many unknown smoking statuses and no clinical validation. Odds ratios show association, not cause. Not for medical use.

## Files

| File | Description |
|---|---|
| `ML_code_v2.ipynb` | Leakage-free rework: pipelines, cross-validation, model comparison, threshold tuning |
| `ML_code.ipynb` | Original group notebook (kept unchanged for reference) |
| `healthcare-dataset-stroke-data.csv` | [Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) by fedesoriano (Kaggle) |
| `Slides_Presentation.pptx` | Original project presentation |

## How to run

```
pip install numpy pandas matplotlib scikit-learn imbalanced-learn jupyter
jupyter notebook ML_code_v2.ipynb
```

Keep the CSV in the same folder as the notebook.
