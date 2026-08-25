import os
import sys
import warnings
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)
import joblib

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

TARGET = "SeriousDlqin2yrs"

RAW_COLUMNS = [
    "SeriousDlqin2yrs",
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]


def generate_synthetic_data(n=10000, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)

    age = rng.integers(21, 80, size=n)
    monthly_income = np.round(rng.lognormal(mean=8.3, sigma=0.55, size=n) / 10) * 10
    monthly_income = np.clip(monthly_income, 500, 50000)

    revolving_utilization = np.clip(rng.beta(2, 5, size=n) * 1.3, 0, 1.5)
    debt_ratio = np.clip(rng.beta(2, 4, size=n) * 1.5, 0, 2.0)

    late_30_59 = rng.poisson(0.3, size=n)
    late_60_89 = rng.poisson(0.15, size=n)
    late_90 = rng.poisson(0.12, size=n)

    open_credit_lines = rng.integers(0, 25, size=n)
    real_estate_loans = rng.integers(0, 5, size=n)
    dependents = rng.integers(0, 5, size=n)

    logit = (
        -3.2
        + 2.8 * revolving_utilization
        + 0.55 * late_30_59
        + 0.9 * late_60_89
        + 1.3 * late_90
        + 0.8 * debt_ratio
        - 0.00004 * monthly_income
        - 0.01 * age
        + 0.05 * dependents
    )
    prob_default = 1 / (1 + np.exp(-logit))
    target = rng.binomial(1, prob_default)

    df = pd.DataFrame(
        {
            "SeriousDlqin2yrs": target,
            "RevolvingUtilizationOfUnsecuredLines": revolving_utilization,
            "age": age,
            "NumberOfTime30-59DaysPastDueNotWorse": late_30_59,
            "DebtRatio": debt_ratio,
            "MonthlyIncome": monthly_income,
            "NumberOfOpenCreditLinesAndLoans": open_credit_lines,
            "NumberOfTimes90DaysLate": late_90,
            "NumberRealEstateLoansOrLines": real_estate_loans,
            "NumberOfTime60-89DaysPastDueNotWorse": late_60_89,
            "NumberOfDependents": dependents,
        }
    )

    missing_income_idx = rng.choice(n, size=int(0.15 * n), replace=False)
    df.loc[missing_income_idx, "MonthlyIncome"] = np.nan
    missing_dep_idx = rng.choice(n, size=int(0.03 * n), replace=False)
    df.loc[missing_dep_idx, "NumberOfDependents"] = np.nan

    return df


def load_data():
    candidates = [
        os.path.join(DATA_DIR, "cs-training.csv"),
        os.path.join(DATA_DIR, "credit_data.csv"),
        os.path.join(DATA_DIR, "GiveMeSomeCredit.csv"),
    ]

    for path in candidates:
        if os.path.exists(path):
            print(f"[data] Loading real dataset from: {path}")
            df = pd.read_csv(path, index_col=0) if _has_index_col(path) else pd.read_csv(path)
            missing = set(RAW_COLUMNS) - set(df.columns)
            if missing:
                print(f"[data] WARNING: uploaded file is missing columns {missing}. "
                      f"Falling back to synthetic data.")
                break
            return df[RAW_COLUMNS].copy(), "real"

    print("[data] No real dataset found in ./data/. Generating a synthetic "
          "dataset with realistic financial relationships instead.")
    print("[data] (See the docstring in load_data() / README.md for how to "
          "plug in the real Kaggle dataset.)")
    return generate_synthetic_data(), "synthetic"


def _has_index_col(path):
    with open(path, "r") as f:
        header = f.readline()
    return header.startswith(",") or header.lower().startswith("unnamed")


def engineer_features(df):
    df = df.copy()

    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(0)

    df["age"] = df["age"].clip(lower=18, upper=100)
    df["RevolvingUtilizationOfUnsecuredLines"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(0, 3)
    df["DebtRatio"] = df["DebtRatio"].clip(0, 5)

    df["TotalPastDueEvents"] = (
        df["NumberOfTime30-59DaysPastDueNotWorse"]
        + df["NumberOfTime60-89DaysPastDueNotWorse"]
        + df["NumberOfTimes90DaysLate"]
    )

    df["HasSeriousDelinquency"] = (df["NumberOfTimes90DaysLate"] > 0).astype(int)

    df["EstimatedMonthlyDebt"] = df["DebtRatio"] * df["MonthlyIncome"]

    df["IncomePerDependent"] = df["MonthlyIncome"] / (df["NumberOfDependents"] + 1)

    df["HighUtilization"] = (df["RevolvingUtilizationOfUnsecuredLines"] > 0.75).astype(int)

    df["RealEstateLoanRatio"] = df["NumberRealEstateLoansOrLines"] / (
        df["NumberOfOpenCreditLinesAndLoans"] + 1
    )

    df["AgeGroup"] = pd.cut(
        df["age"], bins=[17, 25, 35, 45, 55, 65, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "56-65", "65+"],
    )
    df = pd.get_dummies(df, columns=["AgeGroup"], drop_first=True)

    return df


def build_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def evaluate_model(name, model, X_train, X_test, y_train, y_test, results, roc_data):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)

    print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
    print(classification_report(y_test, y_pred, target_names=["Good (0)", "Default (1)"]))
    print(f"ROC-AUC (test):        {roc_auc:.4f}")
    print(f"ROC-AUC (5-fold CV):   {cv_auc.mean():.4f} +/- {cv_auc.std():.4f}")

    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_data[name] = (fpr, tpr, roc_auc)

    results.append(
        {
            "Model": name,
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4),
            "CV ROC-AUC (mean)": round(cv_auc.mean(), 4),
            "CV ROC-AUC (std)": round(cv_auc.std(), 4),
        }
    )
    return model, cm


def plot_roc_curves(roc_data, path):
    plt.figure(figsize=(7, 6))
    for name, (fpr, tpr, auc) in roc_data.items():
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linewidth=2)
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion_matrices(cms, path):
    fig, axes = plt.subplots(1, len(cms), figsize=(5 * len(cms), 4))
    if len(cms) == 1:
        axes = [axes]
    for ax, (name, cm) in zip(axes, cms.items()):
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Good", "Default"], yticklabels=["Good", "Default"],
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_feature_importance(model, feature_names, path, top_n=15):
    importances = pd.Series(model.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=False).head(top_n)
    plt.figure(figsize=(8, 6))
    sns.barplot(x=importances.values, y=importances.index, color="steelblue")
    plt.title("Top Feature Importances (Random Forest)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    print("Credit Scoring Model\n" + "=" * 60)

    df, source = load_data()
    print(f"[data] Loaded {len(df):,} records (source: {source}). "
          f"Default rate: {df[TARGET].mean():.2%}")

    df = engineer_features(df)

    feature_cols = [c for c in df.columns if c != TARGET]
    X = df[feature_cols]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)

    models = build_models()
    results = []
    roc_data = {}
    cms = {}
    fitted_models = {}

    for name, model in models.items():
        fitted, cm = evaluate_model(
            name, model, X_train_scaled, X_test_scaled, y_train, y_test, results, roc_data
        )
        fitted_models[name] = fitted
        cms[name] = cm

    results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
    print("\n" + "=" * 60 + "\nModel Comparison Summary\n" + "=" * 60)
    print(results_df.to_string(index=False))

    issue_path = os.path.join(OUTPUT_DIR, "model_comparison.csv")
    results_df.to_csv(issue_path, index=False)

    plot_roc_curves(roc_data, os.path.join(OUTPUT_DIR, "roc_curves.png"))
    plot_confusion_matrices(cms, os.path.join(OUTPUT_DIR, "confusion_matrices.png"))
    plot_feature_importance(
        fitted_models["Random Forest"], X.columns, os.path.join(OUTPUT_DIR, "feature_importance.png")
    )

    best_name = results_df.iloc[0]["Model"]
    best_model = fitted_models[best_name]
    joblib.dump(best_model, os.path.join(OUTPUT_DIR, "best_credit_model.joblib"))
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, "feature_scaler.joblib"))
    with open(os.path.join(OUTPUT_DIR, "feature_columns.json"), "w") as f:
        json.dump(list(X.columns), f, indent=2)

    print(f"\n[done] Best model: {best_name} (ROC-AUC = {results_df.iloc[0]['ROC-AUC']})")
    print(f"[done] Saved model, scaler, plots, and metrics to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()