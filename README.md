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
| All | Random forest, class weights instead of SMOTE | 0.29 | 0.23 | **0.84** |

On the untouched test set (1,022 patients, 50 strokes), the best model (logistic regression, all features) reached **ROC-AUC 0.83 and caught 80% of strokes**. About **13 in every 100 patients it flags** actually had a stroke.

**Findings**
- Demographic factors predict stroke better than health factors (ROC-AUC 0.83 vs 0.70), and that advantage is almost entirely **age**.
- Without balancing, the model reaches 95% accuracy by predicting "no stroke" for almost everyone: it catches 1 of 50 strokes.
- With SMOTE, the random forest looked worse than logistic regression. With **class weights** instead of SMOTE it ties (ROC-AUC 0.84), and at the same 80% recall every model flags about 14% true strokes. So the choice of model and balancing method barely matters here; logistic regression stays the final model because its odds ratios explain each prediction.
- For logistic regression, class weights work exactly as well as SMOTE, without any synthetic patients.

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
| `ML_code_v2.ipynb` | Leakage-free rework: pipelines, cross-validation, model and balancing comparison, threshold tuning, saved model |
| `requirements.txt` | Python packages, pinned to the versions the notebook was last run with |
| `ML_code.ipynb` | Original group notebook (kept unchanged for reference) |
| `healthcare-dataset-stroke-data.csv` | [Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) by fedesoriano (Kaggle) |
| `Slides_Presentation.pptx` | Original project presentation |

## How to run

```
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook ML_code_v2.ipynb
```

Keep the CSV in the same folder as the notebook. All randomness uses a fixed seed (42), so a rerun gives the same numbers.

Running the notebook also saves the final model to `stroke_model.joblib` (not committed). To score a new patient:

```python
import joblib, pandas as pd
saved = joblib.load('stroke_model.joblib')   # only load model files you made yourself
patient = pd.DataFrame([{'gender': 'Female', 'age': 72, 'hypertension': 1, 'heart_disease': 0,
                         'ever_married': 'Yes', 'work_type': 'Private', 'Residence_type': 'Urban',
                         'avg_glucose_level': 180.0, 'bmi': 29.0, 'smoking_status': 'formerly smoked'}])
score = saved['model'].predict_proba(patient)[0, 1]
print('flag for follow-up' if score >= saved['threshold'] else 'no flag')
```

The score ranks risk but isn't a calibrated probability, so use it with the saved threshold.
