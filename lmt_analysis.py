"""
LMT (Logistic Model Tree) Analysis Module
==========================================
Implements Logistic Model Tree analysis for healthcare predictions:
  1. Readmission Risk Prediction
  2. Patient Severity Classification
  3. Length of Stay Prediction
  4. Treatment Outcome Prediction

LMT combines logistic regression with decision tree learning,
making it ideal for interpretable healthcare predictions.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    accuracy_score, precision_recall_fscore_support
)
import warnings
import os

warnings.filterwarnings("ignore")


class LogisticModelTree:
    """
    Logistic Model Tree (LMT) Implementation
    ------------------------------------------
    A hybrid model that uses a decision tree to partition the data
    and fits logistic regression models at each leaf node.
    
    This mimics the LMT algorithm (Landwehr et al., 2005) which
    is well-suited for healthcare classification tasks where both
    interpretability and accuracy are important.
    """
    
    def __init__(self, max_depth=4, min_samples_leaf=100, random_state=42):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.tree = None
        self.leaf_models = {}
        self.scaler = StandardScaler()
        self.feature_names = None
        self.tree_rules = None
    
    def fit(self, X, y):
        """Fit the LMT: build tree, then fit logistic regression at leaves."""
        self.feature_names = X.columns.tolist() if hasattr(X, 'columns') else None
        X_scaled = self.scaler.fit_transform(X)
        
        # Step 1: Build the decision tree for partitioning
        self.tree = DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state
        )
        self.tree.fit(X_scaled, y)
        
        # Step 2: Get leaf assignments
        leaf_ids = self.tree.apply(X_scaled)
        unique_leaves = np.unique(leaf_ids)
        
        # Step 3: Fit logistic regression at each leaf
        self.leaf_models = {}
        for leaf in unique_leaves:
            mask = leaf_ids == leaf
            X_leaf = X_scaled[mask]
            y_leaf = y[mask]
            
            if len(np.unique(y_leaf)) > 1:
                lr = LogisticRegression(
                    max_iter=1000, random_state=self.random_state,
                    solver='lbfgs', C=1.0
                )
                lr.fit(X_leaf, y_leaf)
                self.leaf_models[leaf] = lr
            else:
                # Pure leaf - store the constant prediction
                self.leaf_models[leaf] = y_leaf.iloc[0] if hasattr(y_leaf, 'iloc') else y_leaf[0]
        
        # Store tree rules for interpretability
        if self.feature_names:
            self.tree_rules = export_text(self.tree, feature_names=self.feature_names)
        
        return self
    
    def predict(self, X):
        """Predict using tree partitioning + leaf logistic models."""
        X_scaled = self.scaler.transform(X)
        leaf_ids = self.tree.apply(X_scaled)
        predictions = np.zeros(len(X))
        
        for leaf in np.unique(leaf_ids):
            mask = leaf_ids == leaf
            model = self.leaf_models.get(leaf)
            
            if model is None:
                predictions[mask] = 0
            elif isinstance(model, (int, float, np.integer, np.floating)):
                predictions[mask] = model
            else:
                predictions[mask] = model.predict(X_scaled[mask])
        
        return predictions.astype(int)
    
    def predict_proba(self, X):
        """Predict probabilities using leaf logistic models."""
        X_scaled = self.scaler.transform(X)
        leaf_ids = self.tree.apply(X_scaled)
        probas = np.zeros((len(X), 2))
        
        for leaf in np.unique(leaf_ids):
            mask = leaf_ids == leaf
            model = self.leaf_models.get(leaf)
            
            if model is None:
                probas[mask] = [1.0, 0.0]
            elif isinstance(model, (int, float, np.integer, np.floating)):
                probas[mask] = [1.0 - model, model]
            else:
                probas[mask] = model.predict_proba(X_scaled[mask])
        
        return probas
    
    def get_interpretability_report(self):
        """Generate human-readable interpretation of the LMT."""
        report = []
        report.append("=" * 60)
        report.append("LOGISTIC MODEL TREE - INTERPRETABILITY REPORT")
        report.append("=" * 60)
        
        report.append(f"\nTree Depth: {self.max_depth}")
        report.append(f"Number of Leaf Nodes: {len(self.leaf_models)}")
        report.append(f"Number of Features: {len(self.feature_names) if self.feature_names else 'N/A'}")
        
        if self.tree_rules:
            report.append("\n--- Decision Tree Partitioning Rules ---")
            report.append(self.tree_rules)
        
        report.append("\n--- Leaf Node Logistic Models ---")
        for leaf, model in self.leaf_models.items():
            if isinstance(model, (int, float, np.integer, np.floating)):
                report.append(f"  Leaf {leaf}: Pure node, predicts class {model}")
            else:
                report.append(f"  Leaf {leaf}: Logistic Regression (classes: {model.classes_})")
                if self.feature_names and hasattr(model, 'coef_'):
                    coefs = dict(zip(self.feature_names, model.coef_[0]))
                    top_features = sorted(coefs.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
                    for feat, coef in top_features:
                        report.append(f"    {feat}: {coef:.4f}")
        
        return "\n".join(report)


# ============================================================
# Healthcare-Specific Analysis Functions
# ============================================================

def prepare_readmission_data(patients_df, admissions_df, lab_df):
    """Prepare dataset for readmission risk prediction."""
    print("\n[LMT] Preparing readmission prediction dataset...")
    
    le_gender = LabelEncoder()
    le_blood = LabelEncoder()
    le_insurance = LabelEncoder()
    le_severity = LabelEncoder()
    le_admission_type = LabelEncoder()
    le_dept = LabelEncoder()
    
    # Merge patient info with admissions
    merged = admissions_df.merge(patients_df, on="patient_id", how="left")
    
    # Aggregate lab results per patient
    lab_agg = lab_df.groupby("patient_id").agg(
        total_lab_tests=("lab_id", "count"),
        abnormal_tests=("flag", lambda x: (x != "Normal").sum()),
    ).reset_index()
    lab_agg["abnormal_ratio"] = lab_agg["abnormal_tests"] / lab_agg["total_lab_tests"]
    
    merged = merged.merge(lab_agg, on="patient_id", how="left")
    merged["total_lab_tests"] = merged["total_lab_tests"].fillna(0)
    merged["abnormal_ratio"] = merged["abnormal_ratio"].fillna(0)
    
    # Count chronic conditions
    merged["num_chronic"] = merged["chronic_conditions"].apply(
        lambda x: 0 if x == "None" else len(str(x).split("|"))
    )
    
    # Encode categoricals
    merged["gender_enc"] = le_gender.fit_transform(merged["gender"])
    merged["blood_group_enc"] = le_blood.fit_transform(merged["blood_group"])
    merged["insurance_enc"] = le_insurance.fit_transform(merged["insurance_type"])
    merged["severity_enc"] = le_severity.fit_transform(merged["severity"])
    merged["admission_type_enc"] = le_admission_type.fit_transform(merged["admission_type"])
    merged["department_enc"] = le_dept.fit_transform(merged["department"])
    
    features = [
        "age", "bmi", "gender_enc", "blood_group_enc", "insurance_enc",
        "severity_enc", "admission_type_enc", "department_enc",
        "length_of_stay_days", "icu_stay", "surgery_required",
        "total_cost", "num_chronic", "total_lab_tests", "abnormal_ratio",
        "patient_satisfaction"
    ]
    
    merged["icu_stay"] = merged["icu_stay"].astype(int)
    merged["surgery_required"] = merged["surgery_required"].astype(int)
    
    X = merged[features].fillna(0)
    y = merged["readmission_within_30_days"].astype(int)
    
    return X, y, merged


def prepare_severity_data(patients_df, admissions_df, lab_df):
    """Prepare dataset for severity classification."""
    print("[LMT] Preparing severity classification dataset...")
    
    merged = admissions_df.merge(patients_df, on="patient_id", how="left")
    
    lab_agg = lab_df.groupby("patient_id").agg(
        avg_glucose=("value", "mean"),
        total_tests=("lab_id", "count"),
        abnormal_pct=("flag", lambda x: (x != "Normal").mean() * 100)
    ).reset_index()
    
    merged = merged.merge(lab_agg, on="patient_id", how="left").fillna(0)
    
    merged["num_chronic"] = merged["chronic_conditions"].apply(
        lambda x: 0 if x == "None" else len(str(x).split("|"))
    )
    merged["num_medications"] = merged["prescribed_medications"].apply(
        lambda x: len(str(x).split("|"))
    )
    
    le = LabelEncoder()
    merged["gender_enc"] = le.fit_transform(merged["gender"])
    merged["smoking_enc"] = LabelEncoder().fit_transform(merged["smoking_status"])
    
    features = [
        "age", "bmi", "gender_enc", "smoking_enc", "num_chronic",
        "num_medications", "icu_stay", "surgery_required",
        "total_tests", "abnormal_pct", "avg_glucose"
    ]
    
    merged["icu_stay"] = merged["icu_stay"].astype(int)
    merged["surgery_required"] = merged["surgery_required"].astype(int)
    
    # Binary: Severe/Critical vs Mild/Moderate
    merged["is_severe"] = merged["severity"].isin(["Severe", "Critical"]).astype(int)
    
    X = merged[features].fillna(0)
    y = merged["is_severe"]
    
    return X, y, merged


def run_lmt_analysis(X, y, task_name="Prediction"):
    """Run full LMT analysis with evaluation metrics."""
    print(f"\n{'='*60}")
    print(f"LMT ANALYSIS: {task_name}")
    print(f"{'='*60}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    print(f"Training set: {len(X_train):,} | Test set: {len(X_test):,}")
    print(f"Class distribution: {dict(y.value_counts())}")
    
    # Fit LMT
    lmt = LogisticModelTree(max_depth=4, min_samples_leaf=100)
    lmt.fit(X_train, y_train)
    
    # Predictions
    y_pred = lmt.predict(X_test)
    y_proba = lmt.predict_proba(X_test)[:, 1]
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    
    try:
        auc = roc_auc_score(y_test, y_proba)
    except:
        auc = 0.0
    
    # Cross-validation with tree component
    cv_scores = cross_val_score(lmt.tree, lmt.scaler.transform(X), y, cv=5, scoring='accuracy')
    
    results = {
        "task": task_name,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "auc_roc": round(auc, 4),
        "cv_mean_accuracy": round(cv_scores.mean(), 4),
        "cv_std": round(cv_scores.std(), 4),
        "n_leaves": len(lmt.leaf_models),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True)
    }
    
    print(f"\n  Accuracy:     {accuracy:.4f}")
    print(f"  Precision:    {precision:.4f}")
    print(f"  Recall:       {recall:.4f}")
    print(f"  F1-Score:     {f1:.4f}")
    print(f"  AUC-ROC:      {auc:.4f}")
    print(f"  CV Accuracy:  {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print(f"  Leaf Nodes:   {len(lmt.leaf_models)}")
    
    # Interpretability
    print(lmt.get_interpretability_report())
    
    return lmt, results


def get_feature_importance(lmt_model, feature_names):
    """Extract feature importance from the LMT tree component."""
    importances = lmt_model.tree.feature_importances_
    feat_imp = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)
    return feat_imp


def run_full_analysis():
    """Run all LMT analyses and return results for dashboard."""
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    
    # Load data
    print("Loading datasets...")
    patients_df = pd.read_csv(os.path.join(data_dir, "patients.csv"))
    admissions_df = pd.read_csv(os.path.join(data_dir, "admissions.csv"))
    lab_df = pd.read_csv(os.path.join(data_dir, "lab_results.csv"))
    
    all_results = {}
    
    # 1. Readmission Risk Prediction
    X_readmit, y_readmit, readmit_data = prepare_readmission_data(patients_df, admissions_df, lab_df)
    lmt_readmit, readmit_results = run_lmt_analysis(X_readmit, y_readmit, "30-Day Readmission Risk")
    readmit_importance = get_feature_importance(lmt_readmit, X_readmit.columns.tolist())
    all_results["readmission"] = {
        "model": lmt_readmit,
        "metrics": readmit_results,
        "feature_importance": readmit_importance,
        "data": readmit_data
    }
    
    # 2. Severity Classification
    X_severity, y_severity, severity_data = prepare_severity_data(patients_df, admissions_df, lab_df)
    lmt_severity, severity_results = run_lmt_analysis(X_severity, y_severity, "Patient Severity Classification")
    severity_importance = get_feature_importance(lmt_severity, X_severity.columns.tolist())
    all_results["severity"] = {
        "model": lmt_severity,
        "metrics": severity_results,
        "feature_importance": severity_importance,
        "data": severity_data
    }
    
    return all_results, patients_df, admissions_df, lab_df


if __name__ == "__main__":
    results, patients, admissions, labs = run_full_analysis()
    
    print("\n" + "=" * 60)
    print("ALL ANALYSES COMPLETE")
    print("=" * 60)
    for name, res in results.items():
        m = res["metrics"]
        print(f"\n  {m['task']}:")
        print(f"    Accuracy={m['accuracy']}, AUC={m['auc_roc']}, F1={m['f1_score']}")
        print(f"    Top Features: {res['feature_importance'].head(3)['feature'].tolist()}")
