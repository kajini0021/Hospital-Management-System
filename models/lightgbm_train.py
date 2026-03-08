"""
LightGBM training and evaluation script for hospital analytics
- Trains LightGBM classifiers for 30-day readmission and severity
- Saves models, feature importance, and SHAP summary plots
"""
import os
import joblib
import sys

# ensure project root is on path so we can import lmt_analysis
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
import lightgbm as lgb
import matplotlib.pyplot as plt
import shap


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models')
os.makedirs(MODEL_DIR, exist_ok=True)


def load_data():
    patients = pd.read_csv(os.path.join(DATA_DIR, 'patients.csv'))
    admissions = pd.read_csv(os.path.join(DATA_DIR, 'admissions.csv'))
    lab = pd.read_csv(os.path.join(DATA_DIR, 'lab_results.csv'))
    return patients, admissions, lab


def prepare_readmission(patients, admissions, lab):
    # reuse same preparation logic as lmt_analysis to keep features consistent
    from lmt_analysis import prepare_readmission_data
    X, y, merged = prepare_readmission_data(patients, admissions, lab)
    return X, y


def prepare_severity(patients, admissions, lab):
    from lmt_analysis import prepare_severity_data
    X, y, merged = prepare_severity_data(patients, admissions, lab)
    return X, y


def train_evaluate_lgb(X, y, task_name='task', model_name='model'):
    print(f"\n[LightGBM] Training {task_name}...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    clf = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1] if hasattr(clf, 'predict_proba') else None

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None

    auc_str = f"{auc:.4f}" if auc is not None else "N/A"
    print(f"{task_name} - Accuracy: {acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, AUC: {auc_str}")

    # Save model
    model_path = os.path.join(MODEL_DIR, f"{model_name}.pkl")
    joblib.dump(clf, model_path)
    print(f"Saved model to {model_path}")

    # Feature importance
    fi = pd.DataFrame({
        'feature': X.columns.tolist(),
        'importance': clf.feature_importances_
    }).sort_values('importance', ascending=False)
    fi_path = os.path.join(MODEL_DIR, f"{model_name}_feature_importance.csv")
    fi.to_csv(fi_path, index=False)
    print(f"Saved feature importance to {fi_path}")

    # SHAP summary (force-plot can be heavy; use summary_plot PNG)
    try:
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_test)
        plt.figure(figsize=(8, 6))
        shap.summary_plot(shap_values, X_test, show=False)
        shp_path = os.path.join(MODEL_DIR, f"{model_name}_shap_summary.png")
        plt.tight_layout()
        plt.savefig(shp_path, dpi=150)
        plt.close()
        print(f"Saved SHAP summary to {shp_path}")
    except Exception as e:
        print(f"SHAP plotting skipped: {e}")

    # Save metrics and confusion matrix
    metrics = {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc
    }
    metrics_path = os.path.join(MODEL_DIR, f"{model_name}_metrics.json")
    pd.Series(metrics).to_json(metrics_path)
    cm_path = os.path.join(MODEL_DIR, f"{model_name}_confusion_matrix.csv")
    pd.DataFrame(confusion_matrix(y_test, y_pred)).to_csv(cm_path, index=False)
    print(f"Saved metrics and confusion matrix to {metrics_path}, {cm_path}")

    return clf, metrics, fi


def main():
    patients, admissions, lab = load_data()

    # Readmission
    X_r, y_r = prepare_readmission(patients, admissions, lab)
    train_evaluate_lgb(X_r, y_r, task_name='30-Day Readmission', model_name='lgb_readmission')

    # Severity
    X_s, y_s = prepare_severity(patients, admissions, lab)
    train_evaluate_lgb(X_s, y_s, task_name='Severity Classification', model_name='lgb_severity')


if __name__ == '__main__':
    main()
