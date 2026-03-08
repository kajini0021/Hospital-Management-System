"""
Healthcare Hospital Synthetic Data Generator
=============================================
Generates realistic synthetic data for a central hospital with 50,000 patient capacity.
Covers both admitted (inpatient) and OPD (outpatient) patients.
Includes structured data and metadata for unstructured video-based records.
"""

import pandas as pd
import numpy as np
from faker import Faker
from datetime import datetime, timedelta
import os
import random

fake = Faker()
Faker.seed(42)
np.random.seed(42)
random.seed(42)

# ============================================================
# Configuration
# ============================================================
NUM_PATIENTS = 50000
NUM_OPD_VISITS = 120000  # OPD visits over a year
NUM_ADMISSIONS = 30000   # Inpatient admissions over a year
NUM_LAB_RESULTS = 80000
NUM_VIDEO_RECORDS = 5000  # Unstructured video metadata

DEPARTMENTS = [
    "General Medicine", "Cardiology", "Orthopedics", "Neurology",
    "Pediatrics", "Oncology", "Gynecology", "Dermatology",
    "ENT", "Ophthalmology", "Psychiatry", "Pulmonology",
    "Nephrology", "Gastroenterology", "Urology"
]

DIAGNOSES = {
    "General Medicine": ["Fever", "Diabetes Type 2", "Hypertension", "Anemia", "Thyroid Disorder"],
    "Cardiology": ["Coronary Artery Disease", "Heart Failure", "Arrhythmia", "Myocardial Infarction", "Angina"],
    "Orthopedics": ["Fracture", "Osteoarthritis", "Disc Herniation", "Ligament Tear", "Spondylosis"],
    "Neurology": ["Migraine", "Epilepsy", "Stroke", "Parkinson's Disease", "Alzheimer's Disease"],
    "Pediatrics": ["Pneumonia", "Bronchitis", "Gastroenteritis", "Measles", "Chickenpox"],
    "Oncology": ["Breast Cancer", "Lung Cancer", "Leukemia", "Colorectal Cancer", "Lymphoma"],
    "Gynecology": ["PCOS", "Endometriosis", "Uterine Fibroids", "Ovarian Cyst", "Pregnancy Complications"],
    "Dermatology": ["Eczema", "Psoriasis", "Acne", "Fungal Infection", "Vitiligo"],
    "ENT": ["Sinusitis", "Tonsillitis", "Hearing Loss", "Vertigo", "Nasal Polyps"],
    "Ophthalmology": ["Cataract", "Glaucoma", "Diabetic Retinopathy", "Myopia", "Conjunctivitis"],
    "Psychiatry": ["Depression", "Anxiety Disorder", "Bipolar Disorder", "Schizophrenia", "PTSD"],
    "Pulmonology": ["Asthma", "COPD", "Tuberculosis", "Pneumonia", "Pulmonary Fibrosis"],
    "Nephrology": ["Chronic Kidney Disease", "Kidney Stones", "Nephritis", "Renal Failure", "UTI"],
    "Gastroenterology": ["GERD", "Peptic Ulcer", "IBS", "Hepatitis", "Liver Cirrhosis"],
    "Urology": ["Kidney Stones", "BPH", "Prostate Cancer", "Urinary Incontinence", "Bladder Cancer"]
}

MEDICATIONS = [
    "Paracetamol", "Metformin", "Amlodipine", "Atorvastatin", "Omeprazole",
    "Amoxicillin", "Ciprofloxacin", "Ibuprofen", "Insulin", "Aspirin",
    "Losartan", "Salbutamol", "Prednisolone", "Warfarin", "Ranitidine",
    "Clopidogrel", "Furosemide", "Pantoprazole", "Azithromycin", "Doxycycline"
]

BLOOD_GROUPS = ["A+", "A-", "B+", "B-", "O+", "O-", "AB+", "AB-"]
INSURANCE_TYPES = ["Government", "Private", "Self-Pay", "Corporate", "NGO-Sponsored"]
ADMISSION_TYPES = ["Emergency", "Elective", "Transfer", "Referral"]
DISCHARGE_STATUS = ["Discharged", "Transferred", "LAMA", "Expired", "Referred"]

# ============================================================
# 1. Patient Master Data
# ============================================================
def generate_patients(n=NUM_PATIENTS):
    print(f"Generating {n} patient records...")
    patients = []
    for i in range(n):
        pid = f"P{str(i+1).zfill(6)}"
        gender = random.choice(["Male", "Female"])
        age = int(np.clip(np.random.normal(45, 20), 1, 95))
        bmi = round(np.clip(np.random.normal(25, 5), 15, 45), 1)
        
        # Chronic conditions more likely with age
        has_chronic = random.random() < (age / 150)
        chronic_conditions = []
        if has_chronic:
            num_conditions = random.randint(1, 3)
            chronic_conditions = random.sample(
                ["Diabetes", "Hypertension", "Asthma", "COPD", "Heart Disease",
                 "Arthritis", "Thyroid Disorder", "Chronic Kidney Disease"], 
                num_conditions
            )
        
        patients.append({
            "patient_id": pid,
            "name": fake.name_male() if gender == "Male" else fake.name_female(),
            "age": age,
            "gender": gender,
            "blood_group": random.choice(BLOOD_GROUPS),
            "bmi": bmi,
            "phone": fake.phone_number(),
            "city": fake.city(),
            "state": fake.state(),
            "insurance_type": random.choices(
                INSURANCE_TYPES, weights=[25, 30, 20, 15, 10]
            )[0],
            "chronic_conditions": "|".join(chronic_conditions) if chronic_conditions else "None",
            "smoking_status": random.choices(
                ["Never", "Former", "Current"], weights=[60, 25, 15]
            )[0],
            "registration_date": fake.date_between(
                start_date=datetime(2020, 1, 1), end_date=datetime(2025, 12, 31)
            ),
            "is_active": random.choices([True, False], weights=[85, 15])[0]
        })
    return pd.DataFrame(patients)


# ============================================================
# 2. OPD Visits Data
# ============================================================
def generate_opd_visits(patients_df, n=NUM_OPD_VISITS):
    print(f"Generating {n} OPD visit records...")
    visits = []
    patient_ids = patients_df["patient_id"].tolist()
    
    for i in range(n):
        vid = f"OPD{str(i+1).zfill(7)}"
        pid = random.choice(patient_ids)
        dept = random.choice(DEPARTMENTS)
        diagnosis = random.choice(DIAGNOSES[dept])
        visit_date = fake.date_between(
            start_date=datetime(2024, 1, 1), end_date=datetime(2025, 12, 31)
        )
        
        # Simulate follow-up probability
        is_followup = random.random() < 0.35
        
        visits.append({
            "visit_id": vid,
            "patient_id": pid,
            "department": dept,
            "doctor_id": f"D{random.randint(1, 200):04d}",
            "visit_date": visit_date,
            "visit_type": "Follow-up" if is_followup else "New",
            "diagnosis": diagnosis,
            "severity": random.choices(
                ["Mild", "Moderate", "Severe"], weights=[50, 35, 15]
            )[0],
            "prescribed_medications": "|".join(random.sample(MEDICATIONS, random.randint(1, 4))),
            "consultation_fee": random.choice([200, 300, 500, 700, 1000]),
            "wait_time_minutes": int(np.clip(np.random.exponential(30), 5, 180)),
            "satisfaction_score": random.randint(1, 5)
        })
    return pd.DataFrame(visits)


# ============================================================
# 3. Inpatient Admissions Data
# ============================================================
def generate_admissions(patients_df, n=NUM_ADMISSIONS):
    print(f"Generating {n} admission records...")
    admissions = []
    patient_ids = patients_df["patient_id"].tolist()
    
    for i in range(n):
        aid = f"ADM{str(i+1).zfill(7)}"
        pid = random.choice(patient_ids)
        dept = random.choice(DEPARTMENTS)
        diagnosis = random.choice(DIAGNOSES[dept])
        
        admit_date = fake.date_time_between(
            start_date=datetime(2024, 1, 1), end_date=datetime(2025, 12, 31)
        )
        los = int(np.clip(np.random.exponential(5), 1, 60))  # Length of stay
        discharge_date = admit_date + timedelta(days=los)
        
        severity = random.choices(
            ["Mild", "Moderate", "Severe", "Critical"], weights=[20, 35, 30, 15]
        )[0]
        
        # Cost correlates with severity and LOS
        base_cost = {"Mild": 5000, "Moderate": 15000, "Severe": 35000, "Critical": 70000}
        total_cost = base_cost[severity] + (los * random.randint(1000, 5000))
        
        readmission = random.random() < 0.12  # 12% readmission rate
        
        admissions.append({
            "admission_id": aid,
            "patient_id": pid,
            "department": dept,
            "doctor_id": f"D{random.randint(1, 200):04d}",
            "admission_type": random.choice(ADMISSION_TYPES),
            "admission_date": admit_date,
            "discharge_date": discharge_date,
            "length_of_stay_days": los,
            "diagnosis": diagnosis,
            "severity": severity,
            "icu_stay": severity in ["Severe", "Critical"] and random.random() < 0.5,
            "surgery_required": random.random() < 0.3,
            "prescribed_medications": "|".join(random.sample(MEDICATIONS, random.randint(2, 6))),
            "total_cost": round(total_cost, 2),
            "insurance_covered": round(total_cost * random.uniform(0.3, 0.9), 2),
            "discharge_status": random.choices(
                DISCHARGE_STATUS, weights=[70, 10, 5, 5, 10]
            )[0],
            "readmission_within_30_days": readmission,
            "patient_satisfaction": random.randint(1, 5)
        })
    return pd.DataFrame(admissions)


# ============================================================
# 4. Lab Results Data
# ============================================================
def generate_lab_results(patients_df, n=NUM_LAB_RESULTS):
    print(f"Generating {n} lab result records...")
    lab_tests = {
        "Blood Glucose (Fasting)": {"unit": "mg/dL", "normal_range": (70, 110), "abnormal_range": (40, 400)},
        "HbA1c": {"unit": "%", "normal_range": (4.0, 5.6), "abnormal_range": (3.0, 14.0)},
        "Total Cholesterol": {"unit": "mg/dL", "normal_range": (125, 200), "abnormal_range": (80, 350)},
        "Blood Pressure Systolic": {"unit": "mmHg", "normal_range": (90, 120), "abnormal_range": (70, 200)},
        "Blood Pressure Diastolic": {"unit": "mmHg", "normal_range": (60, 80), "abnormal_range": (40, 130)},
        "Hemoglobin": {"unit": "g/dL", "normal_range": (12, 17), "abnormal_range": (5, 20)},
        "WBC Count": {"unit": "cells/mcL", "normal_range": (4500, 11000), "abnormal_range": (1000, 30000)},
        "Platelet Count": {"unit": "cells/mcL", "normal_range": (150000, 400000), "abnormal_range": (50000, 800000)},
        "Creatinine": {"unit": "mg/dL", "normal_range": (0.6, 1.2), "abnormal_range": (0.3, 10.0)},
        "ALT (SGPT)": {"unit": "U/L", "normal_range": (7, 56), "abnormal_range": (3, 500)},
        "TSH": {"unit": "mIU/L", "normal_range": (0.4, 4.0), "abnormal_range": (0.01, 20.0)},
    }
    
    results = []
    patient_ids = patients_df["patient_id"].tolist()
    
    for i in range(n):
        lid = f"LAB{str(i+1).zfill(7)}"
        pid = random.choice(patient_ids)
        test_name = random.choice(list(lab_tests.keys()))
        test_info = lab_tests[test_name]
        
        # 70% normal, 30% abnormal
        if random.random() < 0.7:
            value = round(random.uniform(*test_info["normal_range"]), 2)
            flag = "Normal"
        else:
            value = round(random.uniform(*test_info["abnormal_range"]), 2)
            if value < test_info["normal_range"][0]:
                flag = "Low"
            elif value > test_info["normal_range"][1]:
                flag = "High"
            else:
                flag = "Normal"
        
        results.append({
            "lab_id": lid,
            "patient_id": pid,
            "test_name": test_name,
            "test_date": fake.date_between(
                start_date=datetime(2024, 1, 1), end_date=datetime(2025, 12, 31)
            ),
            "value": value,
            "unit": test_info["unit"],
            "normal_range_low": test_info["normal_range"][0],
            "normal_range_high": test_info["normal_range"][1],
            "flag": flag
        })
    return pd.DataFrame(results)


# ============================================================
# 5. Video / Unstructured Data Metadata
# ============================================================
def generate_video_metadata(patients_df, n=NUM_VIDEO_RECORDS):
    print(f"Generating {n} video/unstructured metadata records...")
    video_types = [
        "Endoscopy", "Ultrasound Imaging", "MRI Scan", "CT Scan",
        "Echocardiogram", "X-Ray", "Surgical Recording", "Consultation Recording"
    ]
    
    records = []
    patient_ids = patients_df["patient_id"].tolist()
    
    for i in range(n):
        vid_id = f"VID{str(i+1).zfill(6)}"
        pid = random.choice(patient_ids)
        vtype = random.choice(video_types)
        
        records.append({
            "video_id": vid_id,
            "patient_id": pid,
            "video_type": vtype,
            "department": random.choice(DEPARTMENTS),
            "recording_date": fake.date_between(
                start_date=datetime(2024, 1, 1), end_date=datetime(2025, 12, 31)
            ),
            "duration_seconds": random.randint(30, 3600),
            "file_size_mb": round(random.uniform(10, 2000), 1),
            "resolution": random.choice(["720p", "1080p", "4K"]),
            "format": random.choice(["MP4", "DICOM", "AVI"]),
            "ai_annotation_available": random.random() < 0.3,
            "findings_summary": fake.sentence(nb_words=10),
            "storage_location": random.choice(["Local NAS", "Cloud Archive", "Hot Storage"])
        })
    return pd.DataFrame(records)


# ============================================================
# 6. Daily Transactions / Revenue Data
# ============================================================
def generate_daily_transactions():
    print("Generating daily transaction summaries...")
    date_range = pd.date_range(start="2024-01-01", end="2025-12-31", freq="D")
    
    transactions = []
    for dt in date_range:
        # Seasonal patterns
        month = dt.month
        weekday = dt.weekday()
        is_weekend = weekday >= 5
        
        base_opd = 350 if not is_weekend else 150
        base_admissions = 50 if not is_weekend else 30
        
        # Flu season bump
        seasonal_factor = 1.3 if month in [11, 12, 1, 2] else 1.0
        
        opd_count = int(np.clip(np.random.normal(base_opd * seasonal_factor, 40), 50, 600))
        admission_count = int(np.clip(np.random.normal(base_admissions * seasonal_factor, 10), 5, 100))
        discharge_count = int(np.clip(np.random.normal(admission_count * 0.9, 8), 0, 100))
        
        opd_revenue = opd_count * random.randint(300, 700)
        inpatient_revenue = admission_count * random.randint(10000, 50000)
        lab_revenue = int(opd_count * 0.6) * random.randint(200, 2000)
        pharmacy_revenue = (opd_count + admission_count) * random.randint(100, 500)
        
        transactions.append({
            "date": dt.date(),
            "day_of_week": dt.strftime("%A"),
            "opd_patient_count": opd_count,
            "new_admissions": admission_count,
            "discharges": discharge_count,
            "icu_occupancy_pct": round(random.uniform(40, 95), 1),
            "bed_occupancy_pct": round(random.uniform(55, 98), 1),
            "opd_revenue": opd_revenue,
            "inpatient_revenue": inpatient_revenue,
            "lab_revenue": lab_revenue,
            "pharmacy_revenue": pharmacy_revenue,
            "total_revenue": opd_revenue + inpatient_revenue + lab_revenue + pharmacy_revenue,
            "emergency_cases": int(np.clip(np.random.exponential(15), 0, 60)),
            "surgeries_performed": random.randint(5, 30)
        })
    return pd.DataFrame(transactions)


# ============================================================
# Main: Generate & Save All Data
# ============================================================
def main():
    output_dir = os.path.dirname(os.path.abspath(__file__))
    
    print("=" * 60)
    print("HEALTHCARE SYNTHETIC DATA GENERATION")
    print("=" * 60)
    
    # Generate all datasets
    patients_df = generate_patients()
    opd_df = generate_opd_visits(patients_df)
    admissions_df = generate_admissions(patients_df)
    lab_df = generate_lab_results(patients_df)
    video_df = generate_video_metadata(patients_df)
    transactions_df = generate_daily_transactions()
    
    # Save to CSV
    datasets = {
        "patients.csv": patients_df,
        "opd_visits.csv": opd_df,
        "admissions.csv": admissions_df,
        "lab_results.csv": lab_df,
        "video_metadata.csv": video_df,
        "daily_transactions.csv": transactions_df
    }
    
    for filename, df in datasets.items():
        filepath = os.path.join(output_dir, filename)
        df.to_csv(filepath, index=False)
        print(f"  Saved {filename}: {len(df):,} records, {df.shape[1]} columns")
    
    # Print summary statistics
    print("\n" + "=" * 60)
    print("DATA GENERATION SUMMARY")
    print("=" * 60)
    print(f"  Patients:          {len(patients_df):>10,}")
    print(f"  OPD Visits:        {len(opd_df):>10,}")
    print(f"  Admissions:        {len(admissions_df):>10,}")
    print(f"  Lab Results:       {len(lab_df):>10,}")
    print(f"  Video Records:     {len(video_df):>10,}")
    print(f"  Daily Transactions:{len(transactions_df):>10,}")
    print(f"  Total Records:     {sum(len(df) for df in datasets.values()):>10,}")
    
    # Storage estimate
    total_csv_size = sum(
        os.path.getsize(os.path.join(output_dir, f)) 
        for f in datasets.keys()
    )
    print(f"\n  Total CSV storage: {total_csv_size / (1024*1024):.1f} MB")
    print("=" * 60)
    
    return datasets


if __name__ == "__main__":
    main()
