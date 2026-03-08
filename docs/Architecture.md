**Solution Architecture — Advanced Healthcare Analytics**

This repository includes a Mermaid diagram (`docs/architecture.mmd`) describing the components, hosting, and data flows for the complete system with traditional and deep learning models.

**System Overview**

The healthcare analytics system now includes **five distinct model types**:
1. **LMT** (Logistic Model Trees) - Interpretable baseline
2. **LightGBM** - High-performance gradient boosting
3. **TabNet** - Attention-based feature importance
4. **SAINT** - Transformer readmission prediction
5. **FT-Transformer** - Multi-target vital forecasting

All models are integrated into a **7-tab interactive dashboard** with comprehensive visualizations and model comparison.

**View diagram (Mermaid)**

```mermaid
flowchart LR
  subgraph Users[Users]
    U[Stakeholders]
  end

  U -->|Web| Dashboard[Dashboard\n(Dash, Python, 7 Tabs)\nContainer App]
  Dashboard -->|Reads/Writes| Storage[Azure Blob Storage / Data Lake]
  Dashboard -->|Logs| AppInsights[Azure Application Insights]
  Dashboard -->|Optional| PredictionAPI[Prediction API\n(FastAPI)\nApp Service]

  subgraph ML[Modeling & Training]
    Trainer[Model Trainer\n(LightGBM)\nContainer App]
    LMT[LMT Analysis\n(Interpretable)\nContainer App]
    TabNet[TabNet\n(Attention-Based)\nContainer App]
    SAINT[SAINT\n(Transformer)\nContainer App]
    FTTransformer[FT-Transformer\n(Vital Forecasting)\nContainer App]
    Compare[Model Compare Runner\n(Container App)]
    ModelRegistry[Azure Container Registry / Blob (models)]
    SHAP[SHAP & Explainability\n(PNGs, artifacts)]
  end

  Trainer -->|Reads| Storage
  Trainer -->|Saves models & artifacts| ModelRegistry
  Trainer -->|Writes| SHAP
  Trainer -->|Logs| AppInsights

  LMT -->|Reads| Storage
  LMT -->|Writes interpretability| SHAP
  LMT -->|Logs| AppInsights

  TabNet -->|Reads| Storage
  TabNet -->|Saves feature importance| ModelRegistry
  TabNet -->|Writes attention masks| SHAP
  TabNet -->|Logs| AppInsights

  SAINT -->|Reads| Storage
  SAINT -->|Saves readmission models| ModelRegistry
  SAINT -->|Writes predictions| SHAP
  SAINT -->|Logs| AppInsights

  FTTransformer -->|Reads| Storage
  FTTransformer -->|Saves vital models| ModelRegistry
  FTTransformer -->|Writes forecasts| SHAP
  FTTransformer -->|Logs| AppInsights

  Compare -->|Reads metrics| ModelRegistry
  Compare -->|Reads| Storage
  Compare -->|Writes comparison CSVs| ModelRegistry

  subgraph Orchestration[Orchestration]
    Orchestrator[Orchestrator / Scheduler\n(CLI / Container App)]
    DataGen[Data Generator\n(Function App / Timer Trigger)]
  end

  Orchestrator -->|Trigger| Trainer
  Orchestrator -->|Trigger| LMT
  Orchestrator -->|Trigger| TabNet
  Orchestrator -->|Trigger| SAINT
  Orchestrator -->|Trigger| FTTransformer
  Orchestrator -->|Trigger| DataGen
  DataGen -->|Writes synthetic / ETL output| Storage

  %% Cross-cutting
  AppInsights -->|Monitoring| Ops[Operations]
  ModelRegistry -->|Pull models for serving| PredictionAPI
  Storage -->|Source of truth| Ops

  classDef azure fill:#f2f9ff,stroke:#2b7cff;
  class Dashboard,Trainer,LMT,TabNet,SAINT,FTTransformer,Compare,Orchestrator,PredictionAPI azure;
  class Storage,ModelRegistry,AppInsights,SHAP azure;
```

**Export to PNG**

If you want a PNG file (`docs/architecture.png`) you can generate it locally using the Mermaid CLI.

1) Using `npx` (no global install required):

```powershell
npx @mermaid-js/mermaid-cli -i docs/architecture.mmd -o docs/architecture.png -w 1600 -H 900
```

2) Or install globally and run `mmdc`:

```powershell
npm install -g @mermaid-js/mermaid-cli
mmdc -i docs/architecture.mmd -o docs/architecture.png -w 1600 -H 900
```

3) Alternative (VS Code): open `docs/Architecture.md` or `docs/architecture.mmd` and use a Mermaid preview extension ("Markdown Preview Mermaid Support" or "Mermaid Preview") then export PNG from the preview.

If you want, I can try to run Mermaid CLI here (requires Node). Say "render PNG for me" and I'll attempt it (I may need to install Node/npm in the environment).