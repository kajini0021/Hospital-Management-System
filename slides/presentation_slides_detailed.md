# Healthcare Analytics Presentation
## Data Insights & Cost-Efficient Analytics for Central Hospital
### Final Year Project – Data Mining & Analytics

---

## 🟦 TITLE SLIDE

**Data Insights & Cost-Efficient Analytics for Central Hospital**

* Minimizing Database Footprint while Improving Treatment Quality
* Final Year Project – Data Mining & Analytics
* Presenter: *[Your Name]*
* Date: *[Presentation Date]*

---

## 🟦 SLIDE 01 — Executive Summary

### **Problem in Existing System**

* **Lack of advanced analytics** for patient outcome prediction
* **Lack of integration** between structured and unstructured medical data
* **Lack of intelligent decision support** for clinicians
* **Lack of optimized storage**, causing increasing database size and cost

### **Proposed Solution**

* Introduce lightweight analytical data layer
* Apply **data mining and advanced tabular ML** for patient insight extraction
* Reduce database size using **automated feature extraction**
* Deliver **cost-efficient predictive dashboards**

---

### Reading Script for Slide 1 (2-3 minutes)

**Opening:**
"Good morning/afternoon. Today I'm presenting a final-year project that addresses real-world challenges in healthcare data analytics. Let me start by clearly outlining the problems in the existing system."

**Problem Walkthrough:**
"First, the hospital **lacks advanced analytics** for patient outcome prediction. Current systems only generate basic operational reports without predictive capabilities.

Second, there is a **lack of integration** between structured patient records and unstructured data like video-based observations. This fragmentation prevents comprehensive patient risk assessment.

Third, clinicians **lack intelligent decision support**. They rely on manual review and experience rather than data-driven insights to identify high-risk patients.

Finally, there is a **lack of optimized storage** strategy. Raw data—especially video files—are retained indefinitely, causing the database to grow continuously and driving up costs."

**Solution Transition:**
"Our proposed solution directly addresses each of these gaps through a four-part approach."

**Solution Walkthrough:**
"First, we introduce a lightweight analytical data layer—a separate mini data warehouse that doesn't burden the operational database.

Second, we apply advanced data mining and tabular machine learning models to extract patient insights. Specifically, we'll use three state-of-the-art models:
- **TabNet** for feature importance and interpretability
- **SAINT** for readmission risk prediction
- **FT-Transformer** for vital sign forecasting

Third, we reduce database size through automated feature extraction from video data, storing only derived features rather than raw footage.

Finally, we deliver cost-efficient predictive dashboards that give clinicians actionable insights without requiring expensive infrastructure."

---

## 🟦 SLIDE 02 — Current State & Constraints

### **Current Environment**

* Central database handles **OPD and admitted patient records**
* Supports only **operational reporting** (daily/weekly)
* Stores **structured data** (admissions, lab results) and **video-based records**
* Designed mainly for **transactions, not analytics**

### **Key Constraints**

* **Limited IT budget** – finance avoids large CAPEX investments
* **Growing storage demand** – especially from video data
* **No automated risk prediction** – manual clinical review only
* **Performance impact** from analytics on live operational DB

---

### Reading Script for Slide 2 (1.5-2 minutes)

"Let me describe the current state and the constraints we're working within.

The hospital operates a central database that handles both OPD and admitted patient records. This database currently supports only operational reporting—daily admission counts, weekly summaries—nothing predictive. It stores structured data like admission records and lab results alongside video-based observations.

Critically, this database was designed for transactions, not analytics. Running complex queries or training machine learning models directly on it causes performance issues.

Now, the constraints. First, there's a **limited IT budget**. The finance department explicitly avoids large capital expenditure investments, preferring predictable operational expenses.

Second, **storage demand is growing**, especially from video data that's retained indefinitely without a clear archival policy.

Third, there's **no automated risk prediction**. Clinicians rely entirely on manual review and experience, which is time-consuming and inconsistent.

Finally, running analytics on the live database creates **performance impacts** that affect day-to-day operations."

---

## 🟦 SLIDE 03 — Practical Low-Cost Architecture

### **Proposed Architecture**

* **Separate analytical database** (mini data warehouse)
* **ETL pipeline** to extract and clean essential patient data
* **Tiered storage**: hot data for analytics, cold archive for raw videos
* **On-demand ML processing** (no always-running servers)

### **Benefits**

* Reduced infrastructure cost
* Improved operational system performance
* Scalable analytics without impacting transactions

---

### Architecture Diagram

```mermaid
flowchart LR
  subgraph Operational
    OPSDB[(Operational DB<br/>Admissions, OPD, Labs)]
    VideoStore[(Video Storage)]
  end
  
  subgraph ETL
    Extract[ETL Pipeline<br/>Scheduled Extract]
    FeatureExt[Feature Extractor<br/>Video → Features]
  end
  
  subgraph Analytics
    DW[(Analytical DB<br/>Data Warehouse)]
    HotStorage[(Hot Storage<br/>Recent Features)]
    ColdArchive[(Cold Archive<br/>Raw Video)]
  end
  
  subgraph ML
    TabNet[TabNet Model<br/>Feature Importance]
    SAINT[SAINT Model<br/>Readmission Risk]
    FTTransformer[FT-Transformer<br/>Vital Forecasting]
  end
  
  subgraph Presentation
    Dashboard[BI Dashboard<br/>KPIs & Alerts]
    Reports[Risk Reports<br/>Nightly CSV]
  end
  
  OPSDB --> Extract --> DW
  VideoStore --> FeatureExt --> HotStorage
  FeatureExt --> ColdArchive
  DW --> TabNet
  DW --> SAINT
  DW --> FTTransformer
  TabNet --> Dashboard
  SAINT --> Reports
  FTTransformer --> Dashboard
  
  classDef ops fill:#e1f5ff,stroke:#333
  classDef analytics fill:#fff4e1,stroke:#333
  classDef ml fill:#f0e1ff,stroke:#333
  classDef pres fill:#e1ffe1,stroke:#333
  
  class OPSDB,VideoStore ops
  class DW,HotStorage,ColdArchive analytics
  class TabNet,SAINT,FTTransformer ml
  class Dashboard,Reports pres
```

---

### Reading Script for Slide 3 (2 minutes)

"This slide shows our practical, low-cost architecture, and I'd like to draw your attention to the diagram.

On the left, we have the operational systems—the live database handling admissions, OPD, and labs, plus the video storage.

In the middle, we introduce an **ETL pipeline** that runs on a schedule—say, nightly or every few hours—to extract essential patient data and load it into a separate analytical database. This is our mini data warehouse.

For video data, we run a **feature extractor** that processes videos to extract clinical features—things like patient movement patterns, duration metrics, and vital sign trends captured on video. The compact features go to hot storage for analytics. The raw video gets archived to cold storage, where it's encrypted and has a retention policy.

On the right side, we have our **three advanced tabular ML models**:
- **TabNet** provides feature importance, helping us understand which factors most influence patient outcomes
- **SAINT**, a self-attention network, predicts readmission risk
- **FT-Transformer** forecasts vital signs to detect early deterioration

These models run **on-demand**—we're not maintaining always-on servers. They produce outputs that feed into the BI dashboard and nightly risk reports.

The benefits are clear: reduced infrastructure cost because we're not scaling the operational database, improved performance because analytics don't burden live transactions, and scalability as data grows."

---

## 🟦 SLIDE 04 — Analytics & ML Roadmap

### **Phase A (Month 1)**

* Deploy **KPI dashboards**: OPD volume, admissions, average LOS, readmission rate
* Establish baseline metrics

### **Phase B (Months 1–3)**

* Deploy **TabNet** for feature importance analysis
* Deploy **SAINT** for readmission risk prediction (batch scoring)
* Deploy **FT-Transformer** for vital sign forecasting

### **Phase C (Months 3–9)**

* Integrate **real-time risk alerts** for clinicians
* Optimize **resource allocation** based on predictions
* Continuous **model performance improvement**

---

### Reading Script for Slide 4 (1.5 minutes)

"Our roadmap is divided into three phases.

**Phase A**, in the first month, focuses on quick wins. We deploy KPI dashboards showing OPD volume, admissions, average length of stay, and readmission rates. This establishes baseline metrics and demonstrates immediate value.

**Phase B**, months one through three, is where the advanced analytics come in. We deploy our three tabular models:
- **TabNet** analyzes feature importance, so we understand which clinical and demographic factors are most predictive
- **SAINT** performs nightly batch scoring to predict readmission risk for each patient
- **FT-Transformer** forecasts vital sign trends, helping detect early signs of patient deterioration

**Phase C**, months three through nine, focuses on operationalization. We integrate real-time risk alerts so clinicians are notified of high-risk patients. We optimize resource allocation—things like bed management and staff scheduling—based on predictions. And we continuously improve model performance using clinical feedback and retraining."

---

## 🟦 SLIDE 05 — Data Minimization, Privacy & Governance

### **Data Reduction**

* Store **derived features** instead of raw video (GB → MB reduction)
* Remove **duplicate and unused attributes** from analytical DB
* **Archive historical data** to cold storage after defined retention period

### **Privacy & Security**

* **Patient data anonymization** for analytics datasets
* **Role-based access control** (RBAC) for sensitive data
* **Encryption** in storage and transfer
* **Audit logs** for compliance and traceability

---

### Reading Script for Slide 5 (1.5 minutes)

"Data minimization and privacy are critical.

For **data reduction**, we take three approaches. First, we store derived features instead of raw video—this typically reduces storage from gigabytes per patient to megabytes. Second, we remove duplicate and unused attributes from the analytical database, keeping only what's necessary for modeling. Third, we archive historical data to cold storage after a defined retention period—for example, after 12 months.

For **privacy and security**, we implement four controls. First, patient data is anonymized or pseudonymized for analytics datasets so analysts never work with directly identifiable information.

Second, we enforce role-based access control. Only authorized clinical staff can access identifiable records.

Third, all data is encrypted both at rest and in transfer.

Fourth, we maintain audit logs for every access and query, ensuring compliance with healthcare regulations and enabling traceability for audits."

---

## 🟦 SLIDE 06 — Cost, Implementation Phases & Expected Impact

### **Cost Control Strategy**

* **Open-source tools**: Python, PostgreSQL, PyTorch (for TabNet, SAINT, FT-Transformer)
* **Serverless ETL** and batch ML (pay only for compute hours used)
* **Pay-as-you-go storage** (cold archive at minimal cost)

### **Expected Impact**

* **Reduced readmission rates** (5–10% reduction target)
* **Improved clinical decision making** with feature importance and risk scores
* **Optimized OPD scheduling** using vital forecasting
* **Lower IT operational costs** through data minimization

---

### Reading Script for Slide 6 (1.5 minutes)

"Let's talk about cost control and expected impact.

Our **cost control strategy** relies on three principles. First, we use open-source tools—Python for scripting, PostgreSQL for the analytical database, and PyTorch for our three tabular models: TabNet, SAINT, and FT-Transformer. This eliminates expensive licensing fees.

Second, we use serverless ETL and batch machine learning. We spin up compute resources only when needed—for the nightly ETL job and model scoring—and pay only for the hours used, not for 24/7 infrastructure.

Third, we adopt pay-as-you-go storage. Recent analytical features stay in fast storage, but raw videos and historical data move to cold archive at a fraction of the cost.

Now, the **expected impact**. Clinically, we target a 5 to 10 percent reduction in 30-day readmission rates by identifying high-risk patients early.

We improve clinical decision-making by providing feature importance from TabNet—so doctors know which factors matter most—and risk scores from SAINT.

We optimize OPD scheduling using FT-Transformer's vital sign forecasts, helping allocate resources where they're needed.

And financially, we lower IT operational costs through data minimization and efficient infrastructure."

---

## 🟦 THANK YOU / NEXT STEPS

### **Next Steps**

* Approve **4-week pilot implementation**
* Build **dashboard + ETL prototype**
* Validate **ML predictions** with clinical feedback

### **Thank You**

**Questions?**

---

### Reading Script for Thank You (30 seconds)

"To conclude, we have three immediate next steps.

First, we're requesting approval for a four-week pilot implementation to demonstrate feasibility and value.

Second, we'll build a dashboard and ETL prototype using a small subset of real data.

Third, we'll validate the machine learning predictions—TabNet's feature importance, SAINT's readmission risk, and FT-Transformer's vital forecasts—with clinical feedback.

Thank you for your time. I'm happy to answer any questions."

---

## 📊 ARCHITECTURE DIAGRAMS FOR PRESENTATION

### Diagram 1: High-Level Architecture

```mermaid
flowchart TB
  subgraph sources[Data Sources]
    A[(Operational DB)]
    B[(Video Storage)]
  end
  
  subgraph processing[Processing Layer]
    C[ETL Pipeline]
    D[Feature Extractor]
  end
  
  subgraph storage[Storage Layer]
    E[(Analytical DW)]
    F[(Hot Features)]
    G[(Cold Archive)]
  end
  
  subgraph ml[ML Models]
    H[TabNet<br/>Feature Importance]
    I[SAINT<br/>Readmission Risk]
    J[FT-Transformer<br/>Vital Forecasting]
  end
  
  subgraph output[Output Layer]
    K[Dashboard]
    L[Risk Reports]
    M[Alerts]
  end
  
  A --> C --> E
  B --> D --> F
  D --> G
  E --> H & I & J
  F --> J
  H & I --> K
  I --> L
  J --> M
  
  style sources fill:#e3f2fd
  style processing fill:#fff3e0
  style storage fill:#f3e5f5
  style ml fill:#e8f5e9
  style output fill:#fce4ec
```

### Diagram 2: Data Flow

```mermaid
flowchart LR
  Raw[Raw Patient Data<br/>+ Videos] -->|ETL| Clean[Cleaned Tables<br/>+ Features]
  Clean -->|Train| Models[ML Models<br/>TabNet, SAINT,<br/>FT-Transformer]
  Models -->|Predict| Scores[Risk Scores<br/>+ Forecasts]
  Scores -->|Visualize| Users[Clinicians<br/>+ Administrators]
  
  style Raw fill:#ffcdd2
  style Clean fill:#fff9c4
  style Models fill:#c5e1a5
  style Scores fill:#b2dfdb
  style Users fill:#ce93d8
```

---

## 📋 TECHNICAL DETAILS FOR Q&A

### **TabNet (Feature Importance)**
- Architecture: Attention-based sequential feature selection
- Purpose: Identify most important clinical predictors
- Output: Feature importance scores + interpretable decision paths
- Library: PyTorch TabNet

### **SAINT (Readmission Risk)**
- Architecture: Self-Attention and Intersample Attention Transformer
- Purpose: Predict 30-day readmission probability
- Output: Risk score (0–1) per patient
- Library: Custom PyTorch implementation

### **FT-Transformer (Vital Forecasting)**
- Architecture: Feature Tokenizer + Transformer
- Purpose: Forecast vital signs (BP, HR, SpO2) 6–24 hours ahead
- Output: Time-series predictions with confidence intervals
- Library: PyTorch + Hugging Face Transformers

---

**End of Presentation Slides**


