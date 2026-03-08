# Healthcare Analytics - Complete Model Execution Guide

This guide provides step-by-step instructions for training and evaluating all three tabular deep learning models for healthcare analytics.

---

## 📋 Table of Contents

1. [Environment Setup](#environment-setup)
2. [Data Preparation](#data-preparation)
3. [Model Training](#model-training)
4. [Model Comparison](#model-comparison)
5. [Troubleshooting](#troubleshooting)
6. [Expected Results](#expected-results)

---

## 🔧 Environment Setup

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Key Dependencies:
- **PyTorch** (torch>=2.0.0): Deep learning framework
- **pytorch-tabnet** (4.1.0): TabNet implementation
- **transformers** (>=4.30.0): Transformer utilities
- **einops** (0.7.0): Tensor operations
- **scikit-learn** (>=1.0.0): ML utilities
- **pandas**, **numpy**: Data processing
- **matplotlib**, **seaborn**: Visualization

### Step 2: Verify Installation

```python
import torch
import pytorch_tabnet
from transformers import __version__
print(f"PyTorch: {torch.__version__}")
print(f"PyTorch-TabNet: {pytorch_tabnet.__version__}")
print(f"Transformers: {__version__}")
```

---

## 📊 Data Preparation

### Synthetic Data Generation

If you don't have real hospital data, generate synthetic datasets:

```bash
cd data/
python generate_synthetic_data.py
```

This will create:
- `patients.csv` (50,000 patients)
- `admissions.csv` (admission records)
- `lab_results.csv` (lab tests)
- `opd_visits.csv` (outpatient data)

### Expected Data Structure

```
data/
├── patients.csv         (PatientID, Age, Gender, etc.)
├── admissions.csv       (AdmissionID, PatientID, DiagnosisCode, etc.)
├── lab_results.csv      (LabID, PatientID, TestType, Value, etc.)
└── opd_visits.csv       (VisitID, PatientID, Symptoms, etc.)
```

---

## 🚀 Model Training

### Model 1: TabNet (Feature Importance Analysis)

**Purpose**: Identify critical clinical features for decision support

```bash
cd models/
python tabnet_train.py
```

**Training Time**: ~15-20 minutes  
**Output Directory**: `models/tabnet_outputs/`

**Expected Outputs**:
- `tabnet_metrics.json` - Performance metrics
- `tabnet_feature_importance.csv` - Top features
- `tabnet_confusion_matrix.csv` - Classification matrix
- `feature_importance_plot.png` - Visual importance
- `training_curves.png` - Loss/accuracy curves
- `best_model.zip` - Trained model checkpoint

**Key Hyperparameters**:
```python
n_d = 32                    # Decision dimension
n_a = 32                    # Attention dimension
n_steps = 3                 # Sequential steps
gamma = 1.3                 # Sparsity coefficient
lambda_sparse = 1e-3        # Sparsity regularization
```

**Target Performance**: ROC-AUC ≥ 0.75

---

### Model 2: SAINT (Readmission Risk Prediction)

**Purpose**: Predict 30-day readmission risk with dual attention mechanism

```bash
python saint_train.py
```

**Training Time**: ~20-25 minutes  
**Output Directory**: `models/saint_outputs/`

**Expected Outputs**:
- `saint_metrics.json` - Performance metrics
- `saint_predictions.csv` - Patient-level predictions
- `training_curves.png` - Training history
- `roc_curve.png` - ROC analysis
- `best_model.pt` - Trained model checkpoint

**Key Hyperparameters**:
```python
dim = 32                    # Embedding dimension
depth = 4                   # Number of transformer blocks
heads = 4                   # Attention heads
mlp_dim = 64               # Feed-forward dimension
dropout = 0.2              # Dropout rate
```

**Target Performance**: ROC-AUC ≥ 0.78

---

### Model 3: FT-Transformer (Vital Sign Forecasting)

**Purpose**: Forecast Blood Pressure and Heart Rate 6-24 hours ahead

```bash
python fttransformer_train.py
```

**Training Time**: ~18-22 minutes  
**Output Directory**: `models/fttransformer_outputs/`

**Expected Outputs**:
- `fttransformer_metrics.json` - Performance metrics
- `fttransformer_predictions.csv` - Vital forecasts
- `fttransformer_training_curves.png` - Loss curves
- `fttransformer_predictions_plot.png` - True vs Predicted
- `fttransformer_residuals.png` - Residual analysis
- `best_model.pt` - Trained model checkpoint

**Key Hyperparameters**:
```python
d_token = 64               # Token embedding dimension
n_blocks = 3               # Transformer encoder blocks
attention_n_heads = 8      # Number of attention heads
ffn_d_hidden = 128        # Feed-forward hidden dimension
attention_dropout = 0.2    # Attention dropout
```

**Target Performance**: 
- BP RMSE: 8-12 mmHg
- HR RMSE: 10-15 bpm
- R² ≥ 0.70

---

## 📈 Model Comparison

After training all three models, generate comprehensive comparison report:

```bash
python compare_models.py
```

**Output Directory**: `models/comparison_outputs/`

**Generated Reports**:
1. `classification_comparison.csv` - TabNet vs SAINT metrics
2. `classification_comparison.png` - Bar chart comparison
3. `roc_comparison.png` - ROC curves overlay
4. `regression_performance.png` - FT-Transformer results
5. `model_summary.png` - Comprehensive dashboard
6. `comparison_report.md` - Full markdown report

**Comparison Metrics**:
- Classification: Accuracy, Precision, Recall, F1, ROC-AUC
- Regression: RMSE, MAE, R²
- Architecture: Parameters, training time, interpretability

---

## 🔍 Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory
```python
# Reduce batch size in training scripts
batch_size = 128  # Instead of 256
```

#### 2. TabNet Installation Issues
```bash
# Install from specific version
pip install pytorch-tabnet==4.1.0 --no-cache-dir
```

#### 3. Data File Not Found
```bash
# Verify data directory
ls data/
# Should show: patients.csv, admissions.csv, lab_results.csv, opd_visits.csv
```

#### 4. Missing Dependencies
```bash
# Reinstall all dependencies
pip install -r requirements.txt --upgrade
```

#### 5. Training Too Slow
- Enable GPU: Check `torch.cuda.is_available()`
- Reduce epochs: Set `epochs=30` instead of 50
- Use smaller dataset: Sample 10,000 patients for testing

---

## ✅ Expected Results

### Performance Targets

| Model | Task | Metric | Target | Typical Result |
|-------|------|--------|--------|----------------|
| **TabNet** | Feature Importance | ROC-AUC | ≥ 0.75 | 0.78-0.82 |
| **SAINT** | Readmission Risk | ROC-AUC | ≥ 0.78 | 0.80-0.85 |
| **FT-Transformer** | BP Forecasting | RMSE | 8-12 mmHg | 9-11 mmHg |
| **FT-Transformer** | HR Forecasting | RMSE | 10-15 bpm | 11-14 bpm |

### Training Times (CPU vs GPU)

| Model | CPU (16GB RAM) | GPU (8GB VRAM) | GPU (16GB VRAM) |
|-------|----------------|----------------|-----------------|
| **TabNet** | 25-30 min | 15-20 min | 10-15 min |
| **SAINT** | 35-40 min | 20-25 min | 15-20 min |
| **FT-Transformer** | 30-35 min | 18-22 min | 12-18 min |

### Output File Sizes

```
models/
├── tabnet_outputs/          (~50 MB)
├── saint_outputs/           (~60 MB)
├── fttransformer_outputs/   (~55 MB)
└── comparison_outputs/      (~15 MB)
```

---

## 🔄 Retraining Pipeline

For quarterly model updates:

```bash
# Step 1: Update data files
cp new_data/*.csv data/

# Step 2: Retrain all models sequentially
python models/tabnet_train.py
python models/saint_train.py
python models/fttransformer_train.py

# Step 3: Compare performance
python models/compare_models.py

# Step 4: Validate against previous version
# Check that new ROC-AUC ≥ old ROC-AUC - 0.02 (allow 2% degradation)
```

---

## 📚 Model Architecture Details

### TabNet Architecture
```
Input → Feature Transformer → Attentive Transformer (×n_steps) → Output
                              ↓
                        Sparse Attention Masks
```

### SAINT Architecture
```
Input → Embedding → [Self-Attention → Intersample Attention → FFN] × depth → Output
```

### FT-Transformer Architecture
```
Input → Feature Tokenization → Positional Encoding → Transformer Encoder (×n_blocks) → Prediction Head
```

---

## 🎯 Clinical Use Cases

### TabNet Use Case
**Clinical Decision Support**
- Real-time: Identify high-risk lab values
- Batch: Daily risk scoring for all inpatients
- Output: Top 5 features per patient with attention weights

### SAINT Use Case
**Discharge Planning**
- Real-time: Readmission risk at discharge
- Batch: Nightly scoring for next-day discharges
- Output: Risk score (0-1) with confidence interval

### FT-Transformer Use Case
**Early Warning System**
- Real-time: Vital trend alerts
- Batch: 6-hour ahead forecasts for ICU patients
- Output: Predicted BP/HR with uncertainty bounds

---

## 📞 Support

For issues or questions:
1. Check [troubleshooting section](#troubleshooting)
2. Review training logs in `models/{model_name}_outputs/`
3. Verify data format matches expected structure
4. Ensure all dependencies are installed correctly

---

## 📝 Citation

If using these models for research:

```bibtex
@misc{healthcare_tabular_models,
  title={Healthcare Analytics with Tabular Deep Learning},
  author={Your Name},
  year={2024},
  publisher={GitHub}
}
```

---

**Last Updated**: 2024  
**Version**: 1.0.0  
**License**: MIT
