"""
train_model.py
--------------
End-to-end ML pipeline for Diabetes Prediction using the Pima Indians dataset.
Steps:
  1. Load & inspect data
  2. Preprocess (missing values, scaling)
  3. EDA with visualisations
  4. Train Decision Tree, SVM, Random Forest
  5. Compare accuracy & save best model with pickle
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")

DATASET_URL = (
    "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
)
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    print("📥  Loading dataset ...")
    df = pd.read_csv(DATASET_URL)
    print(f"    Shape: {df.shape}")
    print(df.head())
    return df


def preprocess(df):
    print("\n🔧  Preprocessing ...")
    zero_not_valid = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df[zero_not_valid] = df[zero_not_valid].replace(0, np.nan)
    for col in zero_not_valid:
        df[col].fillna(df[col].median(), inplace=True)
    print("    Missing values after imputation:", df.isnull().sum().sum())

    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    with open(os.path.join(OUTPUT_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    print("    Scaler saved to output/scaler.pkl")
    return X_train_sc, X_test_sc, y_train, y_test, X.columns.tolist(), df


def run_eda(df):
    print("\n📊  Running EDA ...")

    # Class distribution
    fig, ax = plt.subplots(figsize=(5, 4))
    df["Outcome"].value_counts().plot(kind="bar", color=["#4CAF50", "#F44336"],
                                      ax=ax, edgecolor="black")
    ax.set_title("Class Distribution")
    ax.set_xticklabels(["No Diabetes", "Diabetes"], rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "class_distribution.png"), dpi=120)
    plt.close()

    # Feature histograms
    features = df.drop("Outcome", axis=1).columns
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()
    for i, col in enumerate(features):
        axes[i].hist(df[col], bins=25, color="#5C6BC0", edgecolor="white")
        axes[i].set_title(col, fontsize=10)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_distributions.png"), dpi=120)
    plt.close()

    # Correlation heatmap
    fig, ax = plt.subplots(figsize=(9, 7))
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="coolwarm", linewidths=0.5, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), dpi=120)
    plt.close()

    # Box plots
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    for i, col in enumerate(features):
        df.boxplot(column=col, by="Outcome", ax=axes[i],
                   patch_artist=True, boxprops=dict(facecolor="#90CAF9"))
        axes[i].set_title(col, fontsize=9)
        axes[i].set_xlabel("")
    plt.suptitle("Feature Box Plots by Outcome")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "boxplots_by_outcome.png"), dpi=120)
    plt.close()
    print("    EDA plots saved.")


def train_and_evaluate(X_train, X_test, y_train, y_test, feature_names):
    print("\n🤖  Training models ...\n")
    models = {
        "Decision Tree" : DecisionTreeClassifier(random_state=42, max_depth=5),
 # "SVM"           : SVC(kernel="rbf", C=1.0, random_state=42, probability=True),
        "Random Forest" : RandomForestClassifier(n_estimators=100, random_state=42),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        cv  = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        results[name] = {"model": model, "accuracy": acc, "cv_mean": cv.mean(),
                         "cv_std": cv.std(), "y_pred": y_pred}
        print(f"{'─'*50}")
        print(f"  Model: {name}  |  Test Acc: {acc*100:.2f}%  |  CV: {cv.mean()*100:.2f}%")
        print(classification_report(y_test, y_pred,
                                    target_names=["No Diabetes", "Diabetes"]))

    # Accuracy bar chart
    fig, ax = plt.subplots(figsize=(7, 4))
    names = list(results.keys())
    accs  = [results[n]["accuracy"] * 100 for n in names]
    bars  = ax.bar(names, accs, color=["#42A5F5", "#AB47BC", "#66BB6A"],
                   edgecolor="black", width=0.5)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{acc:.2f}%", ha="center", fontweight="bold")
    ax.set_ylim(60, 100)
    ax.set_title("Model Accuracy Comparison")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=120)
    plt.close()

    # Confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, res["y_pred"])
        ConfusionMatrixDisplay(cm, display_labels=["No Diabetes", "Diabetes"]).plot(
            ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"), dpi=120)
    plt.close()

    # Feature importances
    rf = results["Random Forest"]["model"]
    importances = pd.Series(rf.feature_importances_,
                            index=feature_names).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    importances.plot(kind="barh", color="#66BB6A", edgecolor="black", ax=ax)
    ax.set_title("Random Forest – Feature Importances")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_importances.png"), dpi=120)
    plt.close()

    # Save best model
    best_name  = max(results, key=lambda n: results[n]["accuracy"])
    model_path = os.path.join(OUTPUT_DIR, "best_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(results[best_name]["model"], f)
    print(f"\n🏆  Best model: {best_name} ({results[best_name]['accuracy']*100:.2f}%)")
    print(f"    Saved to: {model_path}")
    return results, best_name


if __name__ == "__main__":
    df = load_data()
    X_train, X_test, y_train, y_test, feature_names, df_clean = preprocess(df)
    run_eda(df_clean)
    train_and_evaluate(X_train, X_test, y_train, y_test, feature_names)
    print("\n✅  Training complete!")

