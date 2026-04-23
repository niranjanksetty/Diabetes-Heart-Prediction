#  Diabetes Prediction — End-to-End ML Project

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (downloads dataset automatically)
python train_model.py

# 3. Launch the web app
streamlit run app.py
```

## Folder Structure

```
diabetes_project/
├── app.py              # Streamlit web application
├── train_model.py      # ML pipeline
├── requirements.txt    # Dependencies
├── README.md
└── output/             # Auto-created by train_model.py
    ├── best_model.pkl
    ├── scaler.pkl
    └── *.png           # EDA & evaluation plots
```

## Models Trained
| Model         | Notes              |
|---------------|--------------------|
| Decision Tree | max_depth=5        |
| SVM           | RBF kernel, C=1.0  |
| Random Forest | 100 estimators     |

**Disclaimer:** Educational purposes only — not a substitute for medical advice.
