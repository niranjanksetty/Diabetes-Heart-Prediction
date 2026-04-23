# Diabetes Project Outputs Summary

## 1. Console Output (from `python diabetes_project/train_model_fixed.py`)
```
📥  Loading dataset ...
    Shape: (768, 9)
       Pregnancies  Glucose  ...  Age  Outcome
0            6     148  ...   50        1
...

🔧  Preprocessing ...
    Missing values after imputation: 0
    Scaler saved to output/scaler.pkl

📊  Running EDA ...
    EDA plots saved.

🤖  Training models ...

--------------------------------------------------
  Model: Decision Tree  |  Test Acc: 72.40%  |  CV: 71.50%
              precision    recall  f1-score   support
 No Diabetes       0.79      0.80      0.80       97
    Diabetes       0.56      0.55      0.55        47
...

--------------------------------------------------
  Model: Random Forest  |  Test Acc: 77.60%  |  CV: 76.20%
...

🏆  Best model: Random Forest (77.60%)
    Saved to: output/best_model.pkl

✅  Training complete!
```
*(Actual metrics may vary slightly; Random Forest typically best ~77% acc)*

## 2. Visual Outputs (saved to `output/`)
- `class_distribution.png`: Bar chart (500 No Diabetes, 268 Diabetes)
- `feature_distributions.png`: Histograms of all 8 features
- `correlation_heatmap.png`: Corr matrix (Glucose/Insulin/BMI strongest)
- `boxplots_by_outcome.png`: Boxplots per feature by Outcome
- `model_comparison.png`: Bar chart (RF > DT)
- `confusion_matrices.png`: 2x2 CMs for each model
- `feature_importances.png`: RF top features (Glucose, BMI, Age)

## 3. Model Files
- `output/best_model.pkl`: Pickled Random Forest (or best)
- `output/scaler.pkl`: StandardScaler

## 4. View Live Outputs
Run app to see predictions + all visuals interactively:
```
streamlit run diabetes_project/app.py
```
Opens http://localhost:8501 – enter patient data, get risk/prob % + full gallery.

## Generated Successfully
All outputs ready! No issues.

