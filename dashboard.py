"""
Healthcare Hospital Analytics Dashboard
========================================
Interactive Dash-based dashboard providing:
  1. Executive KPI Summary
  2. LMT Model Performance & Insights
  3. Patient Demographics & Trends
  4. Department-wise Analytics
  5. Revenue & Operational Metrics
  6. Predictive Analytics (Readmission, Severity)

Budget-friendly solution: runs locally, no cloud infrastructure needed.
"""

import dash
from dash import dcc, html, dash_table, callback_context
from dash.dependencies import Input, Output
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import os
import sys

# ============================================================
# Data Loading
# ============================================================
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def load_data():
    """Load all CSV datasets."""
    data = {}
    files = {
        "patients": "patients.csv",
        "opd": "opd_visits.csv",
        "admissions": "admissions.csv",
        "lab": "lab_results.csv",
        "video": "video_metadata.csv",
        "transactions": "daily_transactions.csv"
    }
    for key, fname in files.items():
        fpath = os.path.join(DATA_DIR, fname)
        if os.path.exists(fpath):
            data[key] = pd.read_csv(fpath)
            print(f"  Loaded {fname}: {len(data[key]):,} records")
        else:
            print(f"  WARNING: {fname} not found!")
            data[key] = pd.DataFrame()
    return data


def compute_kpis(data):
    """Compute executive-level KPIs."""
    patients = data["patients"]
    admissions = data["admissions"]
    opd = data["opd"]
    transactions = data["transactions"]
    
    kpis = {
        "total_patients": len(patients),
        "active_patients": patients["is_active"].sum() if "is_active" in patients.columns else 0,
        "total_opd_visits": len(opd),
        "total_admissions": len(admissions),
        "avg_los": round(admissions["length_of_stay_days"].mean(), 1) if "length_of_stay_days" in admissions.columns else 0,
        "readmission_rate": round(admissions["readmission_within_30_days"].mean() * 100, 1) if "readmission_within_30_days" in admissions.columns else 0,
        "avg_satisfaction": round(admissions["patient_satisfaction"].mean(), 2) if "patient_satisfaction" in admissions.columns else 0,
        "total_revenue": transactions["total_revenue"].sum() if "total_revenue" in transactions.columns else 0,
        "avg_daily_revenue": round(transactions["total_revenue"].mean()) if "total_revenue" in transactions.columns else 0,
        "avg_bed_occupancy": round(transactions["bed_occupancy_pct"].mean(), 1) if "bed_occupancy_pct" in transactions.columns else 0,
        "icu_utilization": round(transactions["icu_occupancy_pct"].mean(), 1) if "icu_occupancy_pct" in transactions.columns else 0,
        "mortality_rate": round(
            (admissions["discharge_status"] == "Expired").mean() * 100, 2
        ) if "discharge_status" in admissions.columns else 0,
    }
    return kpis


# ============================================================
# LMT Results Loader (from pre-computed or on-the-fly)
# ============================================================
def load_lmt_results():
    """Try importing and running LMT analysis."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from lmt_analysis import (
            prepare_readmission_data, prepare_severity_data,
            run_lmt_analysis, get_feature_importance
        )
        
        patients = pd.read_csv(os.path.join(DATA_DIR, "patients.csv"))
        admissions = pd.read_csv(os.path.join(DATA_DIR, "admissions.csv"))
        lab = pd.read_csv(os.path.join(DATA_DIR, "lab_results.csv"))
        
        # Readmission
        X_r, y_r, _ = prepare_readmission_data(patients, admissions, lab)
        lmt_r, metrics_r = run_lmt_analysis(X_r, y_r, "30-Day Readmission Risk")
        feat_r = get_feature_importance(lmt_r, X_r.columns.tolist())
        
        # Severity
        X_s, y_s, _ = prepare_severity_data(patients, admissions, lab)
        lmt_s, metrics_s = run_lmt_analysis(X_s, y_s, "Patient Severity Classification")
        feat_s = get_feature_importance(lmt_s, X_s.columns.tolist())
        
        return {
            "readmission": {"metrics": metrics_r, "features": feat_r},
            "severity": {"metrics": metrics_s, "features": feat_s}
        }
    except Exception as e:
        print(f"  LMT analysis skipped: {e}")
        return None


# ============================================================
# Dashboard App
# ============================================================
print("Loading data...")
data = load_data()
kpis = compute_kpis(data)

print("Running LMT analysis...")
lmt_results = load_lmt_results()

# Load LightGBM metrics if present
def load_lgb_results():
    import json
    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
    results = {}
    try:
        rpath = os.path.join(models_dir, 'lgb_readmission_metrics.json')
        spath = os.path.join(models_dir, 'lgb_severity_metrics.json')
        if os.path.exists(rpath):
            with open(rpath, 'r') as f:
                results['readmission'] = { 'metrics': json.load(f) }
        if os.path.exists(spath):
            with open(spath, 'r') as f:
                results['severity'] = { 'metrics': json.load(f) }
        # try to load feature importance CSVs
        fr = os.path.join(models_dir, 'lgb_readmission_feature_importance.csv')
        fs = os.path.join(models_dir, 'lgb_severity_feature_importance.csv')
        if os.path.exists(fr):
            results['readmission']['features'] = pd.read_csv(fr)
        if os.path.exists(fs):
            results['severity']['features'] = pd.read_csv(fs)
    except Exception as e:
        print(f"  LightGBM metrics load skipped: {e}")
    return results if results else None

lgb_results = load_lgb_results()

# Load Tabular Models (TabNet, SAINT, FT-Transformer)
def load_tabular_models_results():
    """Load TabNet, SAINT, and FT-Transformer results"""
    import json
    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
    results = {}
    
    try:
        # TabNet (Feature Importance / Severity Classification)
        tabnet_metrics_path = os.path.join(models_dir, 'tabnet_outputs', 'tabnet_metrics.json')
        tabnet_fi_path = os.path.join(models_dir, 'tabnet_outputs', 'tabnet_feature_importance.csv')
        if os.path.exists(tabnet_metrics_path):
            with open(tabnet_metrics_path, 'r') as f:
                results['tabnet'] = {'metrics': json.load(f)}
            if os.path.exists(tabnet_fi_path):
                results['tabnet']['feature_importance'] = pd.read_csv(tabnet_fi_path)
        
        # SAINT (Readmission Risk Prediction)        
        saint_metrics_path = os.path.join(models_dir, 'saint_outputs', 'saint_metrics.json')
        saint_pred_path = os.path.join(models_dir, 'saint_outputs', 'saint_predictions.csv')
        if os.path.exists(saint_metrics_path):
            with open(saint_metrics_path, 'r') as f:
                results['saint'] = {'metrics': json.load(f)}
            if os.path.exists(saint_pred_path):
                results['saint']['predictions'] = pd.read_csv(saint_pred_path)
        
        # FT-Transformer (Vital Sign Forecasting)
        ft_metrics_path = os.path.join(models_dir, 'fttransformer_outputs', 'fttransformer_metrics.json')
        ft_pred_path = os.path.join(models_dir, 'fttransformer_outputs', 'fttransformer_predictions.csv')
        if os.path.exists(ft_metrics_path):
            with open(ft_metrics_path, 'r') as f:
                results['fttransformer'] = {'metrics': json.load(f)}
            if os.path.exists(ft_pred_path):
                results['fttransformer']['predictions'] = pd.read_csv(ft_pred_path)
        
        # Model Comparison Results
        comp_dir = os.path.join(models_dir, 'comparison_outputs')
        class_comp_path = os.path.join(comp_dir, 'classification_comparison.csv')
        reg_comp_path = os.path.join(comp_dir, 'regression_comparison.csv')
        if os.path.exists(class_comp_path):
            results['classification_comparison'] = pd.read_csv(class_comp_path)
        if os.path.exists(reg_comp_path):
            results['regression_comparison'] = pd.read_csv(reg_comp_path)
            
    except Exception as e:
        print(f"  Tabular models load skipped: {e}")
    
    return results if results else None

tabular_results = load_tabular_models_results()

# Initialize Dash app
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    title="Healthcare Analytics Dashboard",
    suppress_callback_exceptions=True
)

# ============================================================
# Layout Components
# ============================================================

def create_kpi_card(title, value, icon="", color="primary", subtitle=""):
    return dbc.Card(
        dbc.CardBody([
            html.Div([
                html.H6(title, className="text-muted mb-1", style={"fontSize": "0.8rem"}),
                html.H3(value, className=f"text-{color} mb-0", style={"fontWeight": "bold"}),
                html.Small(subtitle, className="text-muted") if subtitle else html.Span()
            ])
        ]),
        className="shadow-sm border-0 h-100"
    )


def build_kpi_row():
    return dbc.Row([
        dbc.Col(create_kpi_card(
            "Total Patients", f"{kpis['total_patients']:,}",
            color="primary", subtitle=f"{kpis['active_patients']:,} active"
        ), md=2),
        dbc.Col(create_kpi_card(
            "OPD Visits", f"{kpis['total_opd_visits']:,}",
            color="info"
        ), md=2),
        dbc.Col(create_kpi_card(
            "Admissions", f"{kpis['total_admissions']:,}",
            color="success", subtitle=f"Avg LOS: {kpis['avg_los']} days"
        ), md=2),
        dbc.Col(create_kpi_card(
            "Readmission Rate", f"{kpis['readmission_rate']}%",
            color="warning"
        ), md=2),
        dbc.Col(create_kpi_card(
            "Bed Occupancy", f"{kpis['avg_bed_occupancy']}%",
            color="danger", subtitle=f"ICU: {kpis['icu_utilization']}%"
        ), md=2),
        dbc.Col(create_kpi_card(
            "Avg Daily Revenue", f"Rs {kpis['avg_daily_revenue']:,.0f}",
            color="success"
        ), md=2),
    ], className="mb-4 g-3")


# ============================================================
# LMT Metrics Table Builder (defined early so layout can use it)
def _build_lmt_metrics_table():
    """Build a summary table of all model metrics (LMT, LightGBM, Tabular Models)."""
    rows = []
    
    # LMT Results
    if lmt_results:
        for name, res in lmt_results.items():
            m = res["metrics"]
            rows.append({
                "Model": "LMT",
                "Task": m["task"],
                "Accuracy": f"{m['accuracy']:.4f}",
                "Precision": f"{m['precision']:.4f}",
                "Recall": f"{m['recall']:.4f}",
                "F1-Score": f"{m['f1_score']:.4f}",
                "AUC-ROC": f"{m['auc_roc']:.4f}",
                "Details": "Leaf nodes: %s" % m.get('n_leaves', '-')
            })
    
    # LightGBM Results
    if lgb_results:
        for key, res in lgb_results.items():
            m = res.get('metrics', {})
            rows.append({
                "Model": "LightGBM",
                "Task": m.get('task', key.replace('_',' ').title()),
                "Accuracy": f"{m.get('accuracy', 0):.4f}",
                "Precision": f"{m.get('precision', 0):.4f}",
                "Recall": f"{m.get('recall', 0):.4f}",
                "F1-Score": f"{m.get('f1', 0):.4f}",
                "AUC-ROC": f"{m.get('auc', 0):.4f}",
                "Details": "Gradient Boosting"
            })
    
    # Tabular Deep Learning Models
    if tabular_results:
        # TabNet
        if 'tabnet' in tabular_results:
            m = tabular_results['tabnet']['metrics']
            rows.append({
                "Model": "TabNet",
                "Task": "Severity Classification",
                "Accuracy": f"{m.get('accuracy', 0):.4f}",
                "Precision": f"{m.get('precision', 0):.4f}",
                "Recall": f"{m.get('recall', 0):.4f}",
                "F1-Score": f"{m.get('f1_score', 0):.4f}",
                "AUC-ROC": f"{m.get('auc', 0):.4f}",
                "Details": "Attention-based DL"
            })
        
        # SAINT
        if 'saint' in tabular_results:
            m = tabular_results['saint']['metrics']
            rows.append({
                "Model": "SAINT",
                "Task": "Readmission Prediction",
                "Accuracy": f"{m.get('accuracy', 0):.4f}",
                "Precision": f"{m.get('precision', 0):.4f}",
                "Recall": f"{m.get('recall', 0):.4f}",
                "F1-Score": f"{m.get('f1_score', 0):.4f}",
                "AUC-ROC": f"{m.get('auc', 0):.4f}",
                "Details": "Transformer-based DL"
            })

    if not rows:
        return html.Div()

    cols = [
        {"name": c, "id": c} for c in ["Model", "Task", "Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC", "Details"]
    ]
    return dash_table.DataTable(
        data=rows,
        columns=cols,
        style_header={"backgroundColor": "#2c3e50", "color": "white", "fontWeight": "bold"},
        style_cell={"textAlign": "center", "padding": "8px"},
        style_data_conditional=[
            {"if": {"row_index": "odd"}, "backgroundColor": "#f8f9fa"}
        ]
    )

# ============================================================
# Chart Builders
# ============================================================

def build_department_charts():
    """Department-wise analysis charts."""
    admissions = data["admissions"]
    opd = data["opd"]
    
    # Department admission count
    dept_adm = admissions["department"].value_counts().reset_index()
    dept_adm.columns = ["Department", "Admissions"]
    
    fig_dept = px.bar(
        dept_adm, x="Admissions", y="Department", orientation="h",
        color="Admissions", color_continuous_scale="Viridis",
        title="Admissions by Department"
    )
    fig_dept.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20))
    
    # Severity distribution by department
    severity_dept = admissions.groupby(["department", "severity"]).size().reset_index(name="count")
    fig_sev = px.sunburst(
        severity_dept, path=["department", "severity"], values="count",
        title="Severity Distribution by Department",
        color="count", color_continuous_scale="RdYlBu_r"
    )
    fig_sev.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20))
    
    return fig_dept, fig_sev


def build_patient_demographics():
    """Patient demographics visualizations."""
    patients = data["patients"]
    
    # Age distribution
    fig_age = px.histogram(
        patients, x="age", nbins=30, color="gender",
        title="Patient Age Distribution by Gender",
        barmode="overlay", opacity=0.7,
        color_discrete_map={"Male": "#3498db", "Female": "#e74c3c"}
    )
    fig_age.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
    
    # BMI distribution
    fig_bmi = px.violin(
        patients, y="bmi", x="gender", color="gender", box=True,
        title="BMI Distribution by Gender",
        color_discrete_map={"Male": "#3498db", "Female": "#e74c3c"}
    )
    fig_bmi.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
    
    # Insurance type pie
    ins_counts = patients["insurance_type"].value_counts().reset_index()
    ins_counts.columns = ["Insurance Type", "Count"]
    fig_ins = px.pie(
        ins_counts, values="Count", names="Insurance Type",
        title="Insurance Type Distribution", hole=0.4
    )
    fig_ins.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
    
    # Blood group
    bg_counts = patients["blood_group"].value_counts().reset_index()
    bg_counts.columns = ["Blood Group", "Count"]
    fig_bg = px.bar(
        bg_counts, x="Blood Group", y="Count", color="Blood Group",
        title="Blood Group Distribution"
    )
    fig_bg.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
    
    return fig_age, fig_bmi, fig_ins, fig_bg


def build_revenue_charts():
    """Revenue and operations trend charts."""
    txn = data["transactions"]
    txn["date"] = pd.to_datetime(txn["date"])
    
    # Weekly revenue trend
    txn_weekly = txn.set_index("date").resample("W").agg({
        "total_revenue": "sum",
        "opd_revenue": "sum",
        "inpatient_revenue": "sum",
        "lab_revenue": "sum",
        "opd_patient_count": "sum",
        "new_admissions": "sum"
    }).reset_index()
    
    fig_rev = go.Figure()
    fig_rev.add_trace(go.Scatter(
        x=txn_weekly["date"], y=txn_weekly["total_revenue"],
        mode="lines", name="Total Revenue", line=dict(width=2, color="#2ecc71")
    ))
    fig_rev.add_trace(go.Scatter(
        x=txn_weekly["date"], y=txn_weekly["inpatient_revenue"],
        mode="lines", name="Inpatient Revenue", line=dict(width=1.5, color="#3498db")
    ))
    fig_rev.add_trace(go.Scatter(
        x=txn_weekly["date"], y=txn_weekly["opd_revenue"],
        mode="lines", name="OPD Revenue", line=dict(width=1.5, color="#e67e22")
    ))
    fig_rev.update_layout(
        title="Weekly Revenue Trends", height=400,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02)
    )
    
    # Bed & ICU occupancy trends
    txn_daily = txn.set_index("date").resample("W").agg({
        "bed_occupancy_pct": "mean",
        "icu_occupancy_pct": "mean"
    }).reset_index()
    
    fig_occ = go.Figure()
    fig_occ.add_trace(go.Scatter(
        x=txn_daily["date"], y=txn_daily["bed_occupancy_pct"],
        mode="lines+markers", name="Bed Occupancy %",
        line=dict(color="#e74c3c"), marker=dict(size=4)
    ))
    fig_occ.add_trace(go.Scatter(
        x=txn_daily["date"], y=txn_daily["icu_occupancy_pct"],
        mode="lines+markers", name="ICU Occupancy %",
        line=dict(color="#9b59b6"), marker=dict(size=4)
    ))
    fig_occ.add_hline(y=85, line_dash="dash", line_color="red", annotation_text="Critical Threshold (85%)")
    fig_occ.update_layout(
        title="Weekly Bed & ICU Occupancy Trends", height=400,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02)
    )
    
    return fig_rev, fig_occ


def build_lmt_charts():
    """LMT model performance and feature importance charts."""
    # Combine LMT and LightGBM metrics for comparison if available
    models = []
    if lmt_results:
        for name, res in lmt_results.items():
            m = res["metrics"]
            models.append({
                "Model": "LMT",
                "Task": m["task"],
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1-Score": m["f1_score"],
                "AUC-ROC": m["auc_roc"]
            })
    if lgb_results:
        for key, res in lgb_results.items():
            m = res.get('metrics', {})
            models.append({
                "Model": "LightGBM",
                "Task": m.get('task', key),
                "Accuracy": float(m.get('accuracy', 0)),
                "Precision": float(m.get('precision', 0)),
                "Recall": float(m.get('recall', 0)),
                "F1-Score": float(m.get('f1', 0)),
                "AUC-ROC": float(m.get('auc', 0))
            })

    if not models:
        return None, None, None, None

    models_df = pd.DataFrame(models)
    models_melted = models_df.melt(
        id_vars=["Model", "Task"], var_name="Metric", value_name="Score"
    )

    fig_perf = px.bar(
        models_melted, x="Metric", y="Score", color="Model",
        barmode="group", title="Model Performance Comparison",
        color_discrete_sequence=["#3498db", "#e74c3c"]
    )
    fig_perf.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20))
    fig_perf.update_yaxes(range=[0, 1])

    # Feature importance - prefer LightGBM if available, else LMT feature importances
    if lgb_results and 'readmission' in lgb_results and lgb_results['readmission'].get('features') is not None:
        feat_r = lgb_results['readmission']['features'].head(10)
        fig_feat_r = px.bar(
            feat_r, x="importance", y="feature", orientation="h",
            title="Readmission Risk - Feature Importance (LightGBM)",
            color="importance", color_continuous_scale="Blues"
        )
    else:
        feat_r = lmt_results['readmission']['features'].head(10) if lmt_results and 'readmission' in lmt_results else pd.DataFrame()
        fig_feat_r = px.bar(feat_r, x="importance", y="feature", orientation="h", title="Readmission Risk - Feature Importance", color="importance") if not feat_r.empty else None

    if lgb_results and 'severity' in lgb_results and lgb_results['severity'].get('features') is not None:
        feat_s = lgb_results['severity']['features'].head(10)
        fig_feat_s = px.bar(
            feat_s, x="importance", y="feature", orientation="h",
            title="Severity Classification - Feature Importance (LightGBM)",
            color="importance", color_continuous_scale="Reds"
        )
    else:
        feat_s = lmt_results['severity']['features'].head(10) if lmt_results and 'severity' in lmt_results else pd.DataFrame()
        fig_feat_s = px.bar(feat_s, x="importance", y="feature", orientation="h", title="Severity - Feature Importance", color="importance") if not feat_s.empty else None

    # Confusion matrix: prefer LMT confusion matrix for readmission (if present)
    cm_readmit = None
    if lmt_results and 'readmission' in lmt_results:
        cm_readmit = np.array(lmt_results['readmission']['metrics']['confusion_matrix'])
    elif lgb_results and 'readmission' in lgb_results:
        # try to load confusion matrix CSV
        cm_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'lgb_readmission_confusion_matrix.csv')
        if os.path.exists(cm_file):
            cm_readmit = pd.read_csv(cm_file, header=None).values

    fig_cm = None
    if cm_readmit is not None:
        fig_cm = px.imshow(
            cm_readmit,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["No Readmission", "Readmission"],
            y=["No Readmission", "Readmission"],
            title="Readmission Prediction - Confusion Matrix",
            color_continuous_scale="Blues",
            text_auto=True
        )
        fig_cm.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20))

    return fig_perf, fig_feat_r, fig_feat_s, fig_cm


def build_opd_analysis():
    """OPD-specific analysis charts."""
    opd = data["opd"]
    opd["visit_date"] = pd.to_datetime(opd["visit_date"])
    
    # Visit trend over time
    # pandas no longer supports 'M' alias; use 'ME' (month end)
    monthly_visits = opd.set_index("visit_date").resample("ME").size().reset_index(name="visits")
    fig_trend = px.line(
        monthly_visits, x="visit_date", y="visits",
        title="Monthly OPD Visit Trend",
        markers=True
    )
    fig_trend.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
    
    # Wait time by department
    fig_wait = px.box(
        opd, x="department", y="wait_time_minutes",
        title="OPD Wait Time by Department (minutes)",
        color="department"
    )
    fig_wait.update_layout(
        height=400, margin=dict(l=20, r=20, t=40, b=20),
        xaxis_tickangle=45, showlegend=False
    )
    
    # Top diagnoses
    top_diag = opd["diagnosis"].value_counts().head(15).reset_index()
    top_diag.columns = ["Diagnosis", "Count"]
    fig_diag = px.bar(
        top_diag, y="Diagnosis", x="Count", orientation="h",
        title="Top 15 OPD Diagnoses", color="Count",
        color_continuous_scale="Tealgrn"
    )
    fig_diag.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20))
    
    # Satisfaction distribution
    fig_sat = px.histogram(
        opd, x="satisfaction_score", nbins=5,
        title="Patient Satisfaction Score Distribution (OPD)",
        color_discrete_sequence=["#3498db"]
    )
    fig_sat.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
    
    return fig_trend, fig_wait, fig_diag, fig_sat


def build_lab_analysis():
    """Lab results analysis charts."""
    lab = data["lab"]
    
    # Test type distribution
    test_counts = lab["test_name"].value_counts().reset_index()
    test_counts.columns = ["Test", "Count"]
    fig_tests = px.pie(
        test_counts, values="Count", names="Test",
        title="Lab Test Distribution", hole=0.4
    )
    fig_tests.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20))
    
    # Abnormal results by test type
    abnormal = lab[lab["flag"] != "Normal"].groupby("test_name").size().reset_index(name="abnormal_count")
    total = lab.groupby("test_name").size().reset_index(name="total")
    merged = abnormal.merge(total, on="test_name")
    merged["abnormal_pct"] = round(merged["abnormal_count"] / merged["total"] * 100, 1)
    
    fig_abnormal = px.bar(
        merged.sort_values("abnormal_pct", ascending=True),
        x="abnormal_pct", y="test_name", orientation="h",
        title="Abnormal Result Percentage by Test Type",
        color="abnormal_pct", color_continuous_scale="OrRd"
    )
    fig_abnormal.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20))
    
    return fig_tests, fig_abnormal


def build_data_storage_analysis():
    """Analysis of structured vs unstructured data storage."""
    video = data["video"]
    
    if video.empty:
        return None, None
    
    # Storage by type
    storage = video.groupby("video_type")["file_size_mb"].sum().reset_index()
    storage.columns = ["Video Type", "Total Size (MB)"]
    storage["Total Size (GB)"] = round(storage["Total Size (MB)"] / 1024, 1)
    
    fig_storage = px.bar(
        storage.sort_values("Total Size (GB)", ascending=True),
        x="Total Size (GB)", y="Video Type", orientation="h",
        title="Unstructured Data Storage by Type (GB)",
        color="Total Size (GB)", color_continuous_scale="Purples"
    )
    fig_storage.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20))
    
    # Storage location distribution
    loc_counts = video["storage_location"].value_counts().reset_index()
    loc_counts.columns = ["Location", "Count"]
    fig_loc = px.pie(
        loc_counts, values="Count", names="Location",
        title="Data Storage Location Distribution", hole=0.4,
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    fig_loc.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
    
    return fig_storage, fig_loc


def build_tabular_models_analysis():
    """Build visualizations for advanced tabular models (TabNet, SAINT, FT-Transformer)."""
    
    # Model Comparison Chart
    fig_comparison = None
    if tabular_results and tabular_results.get('classification_comparison') is not None:
        comp_df = tabular_results['classification_comparison']
        # Melt the dataframe for grouped bar chart
        comp_melted = comp_df.melt(
            id_vars=['Model'], 
            value_vars=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
            var_name='Metric', 
            value_name='Score'
        )
        fig_comparison = px.bar(
            comp_melted, x='Metric', y='Score', color='Model',
            barmode='group', title='Deep Learning Models Performance Comparison',
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig_comparison.update_layout(
            height=450, margin=dict(l=20, r=20, t=40, b=20),
            yaxis_title='Score', yaxis_range=[0, 1]
        )
    
    # TabNet Feature Importance
    fig_tabnet_feat = None
    if tabular_results and 'tabnet' in tabular_results and tabular_results['tabnet'].get('features') is not None:
        tabnet_feat = tabular_results['tabnet']['features'].head(15)
        fig_tabnet_feat = px.bar(
            tabnet_feat, x='importance', y='feature', orientation='h',
            title='TabNet - Top 15 Feature Importances (Attention-Based)',
            color='importance', color_continuous_scale='Viridis'
        )
        fig_tabnet_feat.update_layout(
            height=500, margin=dict(l=20, r=20, t=40, b=20),
            yaxis={'categoryorder': 'total ascending'}
        )
    
    # SAINT Predictions Distribution
    fig_saint_pred = None
    if tabular_results and 'saint' in tabular_results and tabular_results['saint'].get('predictions') is not None:
        saint_pred = tabular_results['saint']['predictions']
        
        # Create histogram of prediction probabilities
        fig_saint_pred = px.histogram(
            saint_pred, x='probability_class_1', nbins=30,
            title='SAINT - Readmission Probability Distribution',
            color_discrete_sequence=['#e74c3c']
        )
        fig_saint_pred.update_layout(
            height=400, margin=dict(l=20, r=20, t=40, b=20),
            xaxis_title='Readmission Probability',
            yaxis_title='Count'
        )
    
    # FT-Transformer Vital Signs Forecasting
    fig_ft_vitals = None
    if tabular_results and 'fttransformer' in tabular_results and tabular_results['fttransformer'].get('predictions') is not None:
        ft_pred = tabular_results['fttransformer']['predictions']
        
        # Sample first 100 predictions for visualization
        sample_pred = ft_pred.head(100).reset_index(drop=True)
        
        fig_ft_vitals = go.Figure()
        
        # Blood Pressure predictions
        fig_ft_vitals.add_trace(go.Scatter(
            y=sample_pred['true_bp_systolic'],
            mode='lines+markers',
            name='Actual Systolic BP',
            line=dict(color='#3498db', width=2),
            marker=dict(size=4)
        ))
        fig_ft_vitals.add_trace(go.Scatter(
            y=sample_pred['pred_bp_systolic'],
            mode='lines+markers',
            name='Predicted Systolic BP',
            line=dict(color='#3498db', width=2, dash='dash'),
            marker=dict(size=4)
        ))
        
        fig_ft_vitals.update_layout(
            title='FT-Transformer - Blood Pressure Forecasting (Sample 100 Patients)',
            height=450, margin=dict(l=20, r=20, t=40, b=20),
            xaxis_title='Patient Index',
            yaxis_title='BP Value (mmHg)',
            hovermode='x unified'
        )
    
    # Regression Metrics Table
    fig_regression_table = None
    if tabular_results and tabular_results.get('regression_comparison') is not None:
        reg_df = tabular_results['regression_comparison']
        
        # Create formatted table
        fig_regression_table = go.Figure(data=[go.Table(
            header=dict(
                values=list(reg_df.columns),
                fill_color='#2c3e50',
                font=dict(color='white', size=12),
                align='center'
            ),
            cells=dict(
                values=[reg_df[col] for col in reg_df.columns],
                fill_color='#ecf0f1',
                align='center',
                font=dict(size=11)
            )
        )])
        fig_regression_table.update_layout(
            title='FT-Transformer Regression Metrics',
            height=300, margin=dict(l=20, r=20, t=40, b=20)
        )
    
    return fig_comparison, fig_tabnet_feat, fig_saint_pred, fig_ft_vitals, fig_regression_table


# ============================================================
# Build all chart objects
# ============================================================
fig_dept, fig_sev = build_department_charts()
fig_age, fig_bmi, fig_ins, fig_bg = build_patient_demographics()
fig_rev, fig_occ = build_revenue_charts()
fig_perf, fig_feat_r, fig_feat_s, fig_cm = build_lmt_charts()
fig_opd_trend, fig_wait, fig_diag, fig_sat = build_opd_analysis()
fig_tests, fig_abnormal = build_lab_analysis()
fig_storage, fig_loc = build_data_storage_analysis()
fig_tab_comp, fig_tab_feat, fig_saint_dist, fig_ft_vitals, fig_reg_table = build_tabular_models_analysis()


# ============================================================
# Main Layout
# ============================================================
app.layout = dbc.Container([
    # Header
    dbc.Row([
        dbc.Col([
            html.H2("🏥 Healthcare Analytics Dashboard", className="text-primary mb-0"),
            html.P("Central Hospital — 50,000 Patient Capacity | LMT-Powered Insights",
                   className="text-muted mb-0", style={"fontSize": "0.9rem"}),
        ], md=8),
        dbc.Col([
            html.Div([
                html.Small("Budget-Optimized Solution", className="text-success"),
                html.Br(),
                html.Small("Data Mining & Warehouse Project", className="text-muted"),
            ], className="text-end")
        ], md=4),
    ], className="py-3 border-bottom mb-3"),
    
    # Navigation Tabs
    dbc.Tabs([
        # ---- Tab 1: Executive Overview ----
        dbc.Tab(label="📊 Executive Overview", children=[
            html.Div([
                html.H5("Key Performance Indicators", className="mt-3 mb-3"),
                build_kpi_row(),
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=fig_rev), md=6),
                    dbc.Col(dcc.Graph(figure=fig_occ), md=6),
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=fig_dept), md=6),
                    dbc.Col(dcc.Graph(figure=fig_sev), md=6),
                ]),
            ])
        ]),
        
        # ---- Tab 2: LMT Model Insights ----
        dbc.Tab(label="🤖 LMT Model Insights", children=[
            html.Div([
                html.H5("Logistic Model Tree (LMT) — Predictive Analytics", className="mt-3 mb-3"),
                dbc.Alert([
                    html.Strong("LMT Usage: "),
                    "Logistic Model Trees combine decision tree partitioning with logistic regression "
                    "at leaf nodes. This provides both interpretable rules AND probabilistic predictions, "
                    "making it ideal for healthcare scenarios where transparency is critical."
                ], color="info", className="mb-3"),
                
                # Model performance
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=fig_perf) if fig_perf else html.P("LMT analysis not available"), md=6),
                    dbc.Col(dcc.Graph(figure=fig_cm) if fig_cm else html.P(""), md=6),
                ], className="mb-3") if fig_perf else html.Div(),
                
                # Feature importance
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=fig_feat_r) if fig_feat_r else html.Div(), md=6),
                    dbc.Col(dcc.Graph(figure=fig_feat_s) if fig_feat_s else html.Div(), md=6),
                ], className="mb-3"),
                
                # LMT Metrics Table
                html.H6("Model Performance Summary", className="mt-3"),
                _build_lmt_metrics_table() if lmt_results else html.P("Run LMT analysis first."),
            ])
        ]),
        
        # ---- Tab 3: Patient Demographics ----
        dbc.Tab(label="👥 Patient Demographics", children=[
            html.Div([
                html.H5("Patient Population Analysis", className="mt-3 mb-3"),
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=fig_age), md=6),
                    dbc.Col(dcc.Graph(figure=fig_bmi), md=6),
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=fig_ins), md=6),
                    dbc.Col(dcc.Graph(figure=fig_bg), md=6),
                ]),
            ])
        ]),
        
        # ---- Tab 4: OPD Analytics ----
        dbc.Tab(label="🏃 OPD Analytics", children=[
            html.Div([
                html.H5("Outpatient Department Analytics", className="mt-3 mb-3"),
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=fig_opd_trend), md=6),
                    dbc.Col(dcc.Graph(figure=fig_sat), md=6),
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=fig_wait), md=12),
                ], className="mb-3"),
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=fig_diag), md=12),
                ]),
            ])
        ]),
        
        # ---- Tab 5: Lab & Diagnostics ----
        dbc.Tab(label="🔬 Lab & Diagnostics", children=[
            html.Div([
                html.H5("Laboratory Results Analysis", className="mt-3 mb-3"),
                dbc.Row([
                    dbc.Col(dcc.Graph(figure=fig_tests), md=6),
                    dbc.Col(dcc.Graph(figure=fig_abnormal), md=6),
                ]),
            ])
        ]),
        
        # ---- Tab 6: Data & Storage ----
        dbc.Tab(label="💾 Data & Storage", children=[
            html.Div([
                html.H5("Data Storage Analysis — Structured & Unstructured", className="mt-3 mb-3"),
                dbc.Alert([
                    html.Strong("Cost Optimization: "),
                    "Moving infrequently accessed video/imaging data to cold/archive storage "
                    "can reduce storage costs by 60-80%. The dashboard helps identify candidates for archival."
                ], color="warning", className="mb-3"),
                dbc.Row([
                    dbc.Col(
                        dcc.Graph(figure=fig_storage) if fig_storage else html.P("No video metadata available"),
                        md=6
                    ),
                    dbc.Col(
                        dcc.Graph(figure=fig_loc) if fig_loc else html.Div(),
                        md=6
                    ),
                ]),
            ])
        ]),
        
        # ---- Tab 7: Advanced Tabular Models ----
        dbc.Tab(label="🧠 Advanced Tabular Models", children=[
            html.Div([
                html.H5("Deep Learning for Tabular Data", className="mt-3 mb-3"),
                dbc.Alert([
                    html.Strong("Advanced Models: "),
                    "TabNet (attention-based feature selection), SAINT (self-attention and intersample attention), "
                    "and FT-Transformer (feature tokenization with transformers) represent state-of-the-art "
                    "deep learning approaches for tabular healthcare data."
                ], color="success", className="mb-3"),
                
                # Model Comparison
                html.H6("Classification Models Performance Comparison", className="mt-3"),
                dbc.Row([
                    dbc.Col(
                        dcc.Graph(figure=fig_tab_comp) if fig_tab_comp else html.P("Model comparison data not available"),
                        md=12
                    ),
                ], className="mb-3"),
                
                # TabNet Feature Importance
                html.H6("TabNet Feature Importance Analysis", className="mt-3"),
                dbc.Row([
                    dbc.Col(
                        dcc.Graph(figure=fig_tab_feat) if fig_tab_feat else html.P("TabNet results not available"),
                        md=12
                    ),
                ], className="mb-3"),
                
                # SAINT Predictions and FT-Transformer Vitals
                html.H6("Model Predictions", className="mt-3"),
                dbc.Row([
                    dbc.Col(
                        dcc.Graph(figure=fig_saint_dist) if fig_saint_dist else html.Div(),
                        md=6
                    ),
                    dbc.Col(
                        dcc.Graph(figure=fig_ft_vitals) if fig_ft_vitals else html.Div(),
                        md=6
                    ),
                ], className="mb-3"),
                
                # Regression Metrics Table
                html.H6("FT-Transformer Regression Performance", className="mt-3"),
                dbc.Row([
                    dbc.Col(
                        dcc.Graph(figure=fig_reg_table) if fig_reg_table else html.Div(),
                        md=12
                    ),
                ]),
            ])
        ]),
    ], className="mb-4"),
    
    # Footer
    html.Hr(),
    html.Footer([
        html.Small(
            "Healthcare Analytics Dashboard | Data Mining & Warehouse Project | "
            "LMT-Based Predictive Analytics | Budget-Optimized Solution",
            className="text-muted"
        )
    ], className="text-center pb-3")

], fluid=True)


# ============================================================
# Run Server
# ============================================================
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("STARTING HEALTHCARE ANALYTICS DASHBOARD")
    print("=" * 60)
    print("  Open your browser at: http://127.0.0.1:8050")
    print("  Press Ctrl+C to stop the server")
    print("=" * 60)
    app.run(debug=True, port=8050)
