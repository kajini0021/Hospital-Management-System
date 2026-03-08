# Tabular ML Models Reference
## TabNet, SAINT, and FT-Transformer

---

## 1. TabNet (Feature Importance)

### **Overview**
TabNet is an attention-based deep learning architecture designed for tabular data. It uses sequential attention to select the most relevant features at each decision step, providing interpretability through feature importance scores.

### **Key Features**
- **Sparse feature selection** using learnable masks
- **Sequential attention mechanism** for feature selection
- **Built-in interpretability** with feature importance scores
- **Self-supervised pre-training** capabilities

### **Architecture**
```
Input Features → Feature Transformer → Attentive Transformer → Decision Steps → Output
                                    ↓
                              Feature Masks (Interpretability)
```

### **Use Case in This Project**
- **Purpose**: Identify which clinical and demographic features most strongly predict patient outcomes
- **Input**: Patient demographics, admission details, lab results, vital signs
- **Output**: 
  - Feature importance scores (0-1 scale)
  - Interpretable decision paths
  - Predictions with explainability

### **Implementation**
```python
from pytorch_tabnet.tab_model import TabNetClassifier

model = TabNetClassifier(
    n_d=64,              # Width of decision step
    n_a=64,              # Width of attention embedding
    n_steps=5,           # Number of sequential decision steps
    gamma=1.5,           # Coefficient for feature reuse
    n_independent=2,     # Number of independent GLU layers
    n_shared=2          # Number of shared GLU layers
)

model.fit(
    X_train, y_train,
    eval_set=[(X_valid, y_valid)],
    max_epochs=200,
    patience=20
)

# Get feature importance
feature_importance = model.feature_importances_
```

### **Expected Performance**
- AUC-ROC: 0.75-0.85 for readmission/severity tasks
- Training time: 10-30 minutes on CPU for ~10k records
- Interpretability: Top 10 features typically explain 60-80% of predictions

---

## 2. SAINT (Readmission Risk Prediction)

### **Overview**
SAINT (Self-Attention and Intersample Attention Transformer) is a hybrid deep learning architecture that combines:
- **Self-attention** across features (like standard transformers)
- **Intersample attention** across data samples in a mini-batch

### **Key Features**
- **Dual attention mechanism** (feature-wise + sample-wise)
- **Contrastive learning** for improved representations
- **Handles mixed data types** (numeric + categorical)
- **State-of-the-art performance** on tabular benchmarks

### **Architecture**
```
Input → Embedding Layer → Self-Attention (features) → Intersample Attention (samples) → MLP → Output
```

### **Use Case in This Project**
- **Purpose**: Predict 30-day readmission risk with high accuracy
- **Input**: 
  - Patient history (prior admissions, LOS)
  - Current admission details
  - Lab results and vital signs
  - Demographic features
- **Output**: 
  - Readmission probability (0-1)
  - Risk category (Low, Medium, High)
  - Top contributing features

### **Implementation**
```python
import torch
from saint import SAINT

model = SAINT(
    categories=categorical_dims,      # Dimensions of categorical features
    num_continuous=num_cont_features,  # Number of continuous features
    dim=32,                           # Embedding dimension
    depth=6,                          # Number of transformer layers
    heads=8,                          # Number of attention heads
    attn_dropout=0.1,
    ff_dropout=0.1
)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
criterion = torch.nn.BCEWithLogitsLoss()

# Training loop
for epoch in range(epochs):
    for batch in train_loader:
        optimizer.zero_grad()
        x_cat, x_cont, y = batch
        output = model(x_cat, x_cont)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
```

### **Expected Performance**
- AUC-ROC: 0.78-0.88 for readmission prediction
- Precision: 0.65-0.75 at 50% recall
- Training time: 20-60 minutes on GPU for ~50k records
- Inference: <1ms per patient

### **Clinical Deployment**
- **Nightly batch scoring**: Process all admitted patients
- **Output CSV format**:
  ```
  patient_id, readmission_prob, risk_category, top_features, last_updated
  ```

---

## 3. FT-Transformer (Vital Sign Forecasting)

### **Overview**
FT-Transformer (Feature Tokenizer + Transformer) is a pure transformer architecture adapted for tabular data. It tokenizes each feature independently before applying standard transformer layers.

### **Key Features**
- **Feature tokenization** (each feature becomes a token)
- **Positional embeddings** for feature order
- **Standard transformer layers** (multi-head attention + FFN)
- **Time-series forecasting** capabilities

### **Architecture**
```
Input Features → Feature Tokenizer → Positional Encoding → Transformer Encoder Layers → Prediction Head → Forecast
```

### **Use Case in This Project**
- **Purpose**: Forecast vital signs 6-24 hours ahead to detect early deterioration
- **Input**:
  - Historical vital signs (BP, HR, SpO2, temp, RR)
  - Time-series features (trends, variability)
  - Patient context (age, diagnosis, medications)
- **Output**:
  - Forecasted vital values with confidence intervals
  - Early warning alerts for abnormal trends
  - Risk scores for clinical deterioration

### **Implementation**
```python
import torch
from ft_transformer import FTTransformer

model = FTTransformer(
    n_cont_features=num_continuous,
    cat_cardinalities=categorical_dims,
    d_token=64,              # Token embedding dimension
    n_blocks=3,              # Number of transformer blocks
    attention_n_heads=8,     # Attention heads
    attention_dropout=0.2,
    ffn_d_hidden=128,
    ffn_dropout=0.1,
    residual_dropout=0.0
)

# For time-series forecasting
class TimeSeriesFTTransformer(nn.Module):
    def __init__(self, base_model, forecast_horizon):
        super().__init__()
        self.base = base_model
        self.forecast_head = nn.Linear(base_model.d_out, forecast_horizon)
    
    def forward(self, x_cat, x_cont):
        features = self.base(x_cat, x_cont)
        forecast = self.forecast_head(features)
        return forecast

# Training
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(epochs):
    for x_cat, x_cont, y_future in train_loader:
        optimizer.zero_grad()
        pred = model(x_cat, x_cont)
        loss = criterion(pred, y_future)
        loss.backward()
        optimizer.step()
```

### **Expected Performance**
- RMSE: 8-12 mmHg for blood pressure, 5-10 bpm for heart rate
- MAE: 6-10 for vital sign forecasts
- Calibration: 90% confidence intervals capture 85-95% of actual values
- Inference: ~2ms per patient per forecast window

### **Clinical Integration**
- **Real-time or 6-hourly forecasting**
- **Alert thresholds**:
  - High risk: Forecasted vitals outside normal range in next 6 hours
  - Medium risk: Trend towards abnormal in 12-24 hours
- **Dashboard display**: Time-series chart with forecast ribbon

---

## Comparison Table

| Model | Primary Use | Architecture | Interpretability | Training Time | Inference Speed |
|-------|-------------|--------------|------------------|---------------|-----------------|
| **TabNet** | Feature Importance | Attention + Sequential | ⭐⭐⭐⭐⭐ High | Medium | Fast |
| **SAINT** | Readmission Risk | Dual Attention (self+inter) | ⭐⭐⭐ Medium | Medium-High | Very Fast |
| **FT-Transformer** | Vital Forecasting | Feature Tokenizer + Transformer | ⭐⭐ Low-Medium | Medium | Fast |

---

## Installation Requirements

```bash
# Core dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install pytorch-tabnet
pip install pandas numpy scikit-learn

# For SAINT (custom implementation required or use reference)
pip install einops  # For tensor operations

# For FT-Transformer
pip install transformers  # Hugging Face transformers
```

---

## Integration Workflow

```mermaid
flowchart TB
  Data[Patient Data<br/>from DW] --> Prep[Preprocessing<br/>+ Feature Engineering]
  
  Prep --> TabNet[TabNet Training]
  Prep --> SAINT[SAINT Training]
  Prep --> FT[FT-Transformer Training]
  
  TabNet --> FI[Feature Importance<br/>Analysis]
  SAINT --> Risk[Risk Scores<br/>CSV Output]
  FT --> Forecast[Vital Forecasts<br/>+ Alerts]
  
  FI --> Dashboard[Clinical Dashboard]
  Risk --> Dashboard
  Forecast --> Dashboard
  
  Dashboard --> Clinicians[Clinicians]
  
  style TabNet fill:#f0e1ff
  style SAINT fill:#f0e1ff
  style FT fill:#f0e1ff
  style Dashboard fill:#e1ffe1
```

---

## Model Retraining Schedule

| Model | Retraining Frequency | Trigger Conditions |
|-------|---------------------|-------------------|
| **TabNet** | Monthly | - New features added<br/>- Data drift detected<br/>- Performance degradation |
| **SAINT** | Weekly | - Readmission rate changes >10%<br/>- AUC drops below 0.75<br/>- Data drift |
| **FT-Transformer** | Bi-weekly | - Forecast error increases >20%<br/>- New vital sign patterns<br/>- Seasonal adjustments |

---

## Performance Monitoring

### Key Metrics to Track

**TabNet:**
- Feature importance stability (week-over-week correlation)
- Top 10 features consistency
- Prediction accuracy when used as classifier

**SAINT:**
- AUC-ROC, Precision, Recall
- Calibration curve (predicted vs. actual readmission %)
- Alert rate (% patients flagged as high-risk)

**FT-Transformer:**
- RMSE, MAE for each vital sign
- Calibration of confidence intervals
- Early warning sensitivity (true positive rate for deterioration)

---

## References

1. **TabNet**: Arik, S. Ö., & Pfister, T. (2021). TabNet: Attentive Interpretable Tabular Learning. AAAI.
2. **SAINT**: Somepalli, G., et al. (2021). SAINT: Improved Neural Networks for Tabular Data via Row Attention and Contrastive Pre-Training. arXiv.
3. **FT-Transformer**: Gorishniy, Y., et al. (2021). Revisiting Deep Learning Models for Tabular Data. NeurIPS.

---

**End of Reference Document**
