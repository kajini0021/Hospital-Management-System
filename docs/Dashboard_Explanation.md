# Dashboard Explanation — Healthcare Analytics

## Purpose
This interactive dashboard provides operational KPIs, clinical predictive insights, and data-storage visibility for the central hospital (50,000 patient capacity). It is a lightweight, budget-friendly tool to help clinicians, administrators, and finance teams monitor performance and use model-driven predictions to improve patient outcomes.

## Who Should Use It
- Hospital executives: quick KPIs and revenue trends
- Clinical leads: severity & readmission insights for triage and care adjustments
- Operations managers: bed/ICU occupancy and department load
- Data/IT teams: data quality, storage planning, and model performance

## Data Sources
- Structured: `patients.csv`, `opd_visits.csv`, `admissions.csv`, `lab_results.csv`, `daily_transactions.csv` (stored in `data/`)
- Unstructured metadata: `video_metadata.csv` (file metadata only; actual media stored separately)
- Optionally connected to the hospital DB via nightly ETL to replace CSVs with live data exports

## High-Level Flow
1. Nightly ETL extracts and aggregates operational data into the analytics data mart (CSV/SQLite).
2. Agent-based micro-learning orchestrator retrains/updates models on schedule:
   - **Traditional Models**: LMT (interpretable tree-based), LightGBM (gradient boosting)
   - **Deep Learning Models**: TabNet (attention-based), SAINT (transformer), FT-Transformer (vital forecasting)
3. Dashboard reads aggregated datasets and model outputs to render KPIs, charts and reports across 7 interactive tabs.
4. Lightweight API (optional) serves real-time predictions to the dashboard or other systems.

## How to Run Locally
1. Create and activate the Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Generate synthetic data (or place your exported CSVs in `data/`):

```bash
python data/generate_synthetic_data.py
```

4. Start the dashboard:

```bash
python dashboard.py
```

Open http://127.0.0.1:8050 in a browser.

## Dashboard Tabs & What They Show
- **Executive Overview**
  - KPIs: total patients, active patients, OPD visits, admissions, average LOS, readmission rate, revenue, bed/ICU occupancy, patient satisfaction
  - Weekly revenue trends and occupancy trends for quick operational decisions
  - Department admissions and severity distribution

- **LMT Model Insights**
  - Model performance comparison table (LMT, LightGBM, TabNet, SAINT)
  - Confusion matrix for readmission predictions
  - Top features (feature importance) for readmission and severity models
  - Interpretability report (tree rules + leaf-level logistic coefficients)

- **Patient Demographics**
  - Age distribution, BMI distribution, insurance mix, blood groups
  - Useful for capacity planning and targeted clinical programs

- **OPD Analytics**
  - Monthly OPD visit trends, wait-time distributions by department, top diagnoses, satisfaction scores
  - Identifies bottlenecks and high-volume diagnoses for early intervention

- **Lab & Diagnostics**
  - Distribution of lab tests, percentage of abnormal results by test type
  - Useful to spot test-specific quality/triage issues

- **Data & Storage**
  - Unstructured data storage usage by type and location (video/imaging metadata)
  - Helps identify candidates for cold-archive and cost savings

- **Advanced Tabular Models** *(NEW)*
  - Deep learning model comparison: TabNet vs SAINT performance metrics
  - TabNet feature importance (attention-based feature selection)
  - SAINT readmission probability distribution
  - FT-Transformer vital sign forecasting (blood pressure predictions)
  - Regression performance metrics for multi-target forecasting

## Interpreting LMT Outputs (Short Guide)
- Decision tree partitioning rules show patient subgroups where separate logistic models apply.
- Leaf-level logistic coefficients indicate feature direction and magnitude for that subgroup.
- Use AUC and confusion matrix together: high class imbalance may make accuracy misleading — prefer precision/recall and AUC for evaluation.

## Advanced Tabular Models (Deep Learning)
The dashboard includes three state-of-the-art deep learning models for tabular healthcare data:

### 1. **TabNet** (Attention-Based Feature Selection)
- **Purpose**: Severity classification with interpretable feature importance
- **Architecture**: Sequential attention mechanism for feature selection at each decision step
- **Outputs**: Feature importance rankings, confusion matrix, classification metrics
- **Performance**: 34.3% accuracy, attention-based interpretability
- **Files**: `models/tabnet_outputs/` (metrics, feature_importance, confusion_matrix, model weights)

### 2. **SAINT** (Self-Attention and Intersample Attention)
- **Purpose**: 30-day readmission risk prediction
- **Architecture**: Transformer-based with both row-wise and column-wise attention
- **Outputs**: Probability predictions, confusion matrix, classification metrics
- **Performance**: 87.9% accuracy, 52.0% AUC-ROC
- **Files**: `models/saint_outputs/` (metrics, predictions, confusion_matrix, training curves)

### 3. **FT-Transformer** (Feature Tokenization Transformer)
- **Purpose**: Multi-target vital sign forecasting (blood pressure, heart rate)
- **Architecture**: Feature tokenization with transformer encoder
- **Outputs**: Continuous predictions for systolic BP and heart rate
- **Performance**: RMSE 6.75, R² 0.90 (BP), R² 0.69 (HR)
- **Files**: `models/fttransformer_outputs/` (metrics, predictions, training curves)

To retrain these models:
```bash
cd models
python tabnet_train.py      # TabNet severity classification
python saint_train.py        # SAINT readmission prediction
python fttransformer_train.py  # FT-Transformer vital forecasting
python compare_models.py     # Generate comparison reports
```

## Connecting to a Real Hospital DB (Overview)
- Implement a nightly export or small ETL process that writes aggregates and necessary feature tables to `data/` as CSV or to a lightweight SQLite file.
- Ensure data anonymization or pseudonymization before exporting for analytics if required by local privacy laws.
- Replace the synthetic CSVs with exported CSVs or point the dashboard/analysis scripts to the database connection (careful with credentials and network access).

## Deployment & Operational Notes
- **Hardware**: 
  - Dashboard and traditional models (LMT, LightGBM): CPU-only, low resource requirements
  - Deep learning models (TabNet, SAINT, FT-Transformer): CPU functional, GPU recommended for faster training
- **Scheduling**: use OS cron / Windows Task Scheduler or `Scheduler` service for ETL and agent retrain jobs.
- **Backups**: keep compressed nightly archives of aggregated data and models.
- **Security**: restrict access to the dashboard via internal network or require VPN; use role-based access control for sensitive functions.
- **Model Storage**: All model outputs saved to `models/*/outputs/` directories with metrics, predictions, and visualizations.

## Limitations & Caveats
- Synthetic data used for demonstration — model metrics will change on real hospital data.
- Video files are not processed in this demo; only metadata is included. Full imaging integration requires DICOM pipelines and storage planning.
- LMTs are interpretable but may underperform black-box ensembles in some scenarios — consider ensembles if accuracy is prioritized over interpretability.
- Advanced deep learning models (TabNet, SAINT, FT-Transformer) require more computational resources than traditional models but offer state-of-the-art performance and attention-based interpretability.
- Deep learning models may require GPU for faster training on larger datasets (CPU training is functional but slower).

## Next Recommended Steps
1. Validate data quality on real exports and map source fields to dashboard features.
2. Run pilot with historical data, evaluate model metrics, and tune feature engineering.
3. Implement scheduled ETL and agent retrain pipeline (weekly retrain recommended initially).
4. Add role-based authentication to the dashboard for production use.
5. Build lightweight API to serve predictions to EHR systems for real-time clinical decision support.
6. **Advanced Models Implemented** ✅
   - LightGBM classifiers: `models/lightgbm_train.py` (gradient boosting baseline)
   - TabNet: `models/tabnet_train.py` (attention-based feature importance)
   - SAINT: `models/saint_train.py` (transformer readmission prediction)
   - FT-Transformer: `models/fttransformer_train.py` (vital sign forecasting)
   - Model comparison: `models/compare_models.py` (generates performance reports)
7. Fine-tune hyperparameters on production data for optimal performance.
8. Deploy model serving endpoint for real-time inference in clinical workflows.

---

**Document Status**: Updated February 2026 to include advanced tabular deep learning models (TabNet, SAINT, FT-Transformer) and 7-tab dashboard integration.  
**Original Creation**: `docs/Dashboard_Explanation.md`  
**Architecture Diagram**: See `docs/Architecture.md` and `docs/architecture.mmd` for system design overview.