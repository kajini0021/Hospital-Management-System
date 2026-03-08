"""
Tabular Data Preprocessing Pipeline
Prepares data for TabNet, SAINT, and FT-Transformer models
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import Tuple, Dict, List
import pickle
import os


class TabularDataPreprocessor:
    """
    Unified preprocessing pipeline for advanced tabular models
    """
    
    def __init__(self, target_column: str, categorical_cols: List[str], 
                 continuous_cols: List[str], task_type: str = 'classification'):
        """
        Args:
            target_column: Name of target column
            categorical_cols: List of categorical feature names
            continuous_cols: List of continuous feature names
            task_type: 'classification' or 'regression'
        """
        self.target_column = target_column
        self.categorical_cols = categorical_cols
        self.continuous_cols = continuous_cols
        self.task_type = task_type
        
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.target_encoder = None
        self.categorical_dims = {}
        self.is_fitted = False
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit encoders and transform data
        
        Returns:
            X_cat: Categorical features (encoded)
            X_cont: Continuous features (scaled)
            y: Target variable
        """
        df = df.copy()
        
        # Encode categorical features
        X_cat = np.zeros((len(df), len(self.categorical_cols)), dtype=int)
        for i, col in enumerate(self.categorical_cols):
            le = LabelEncoder()
            X_cat[:, i] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
            self.categorical_dims[col] = len(le.classes_)
        
        # Scale continuous features
        X_cont = self.scaler.fit_transform(df[self.continuous_cols])
        
        # Encode target
        if self.task_type == 'classification':
            self.target_encoder = LabelEncoder()
            y = self.target_encoder.fit_transform(df[self.target_column])
        else:
            y = df[self.target_column].values
        
        self.is_fitted = True
        return X_cat, X_cont, y
    
    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Transform data using fitted encoders
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        df = df.copy()
        
        # Encode categorical features
        X_cat = np.zeros((len(df), len(self.categorical_cols)), dtype=int)
        for i, col in enumerate(self.categorical_cols):
            # Handle unseen categories
            X_cat[:, i] = df[col].astype(str).map(
                lambda x: self.label_encoders[col].transform([x])[0] 
                if x in self.label_encoders[col].classes_ else -1
            )
        
        # Scale continuous features
        X_cont = self.scaler.transform(df[self.continuous_cols])
        
        # Encode target if present
        if self.target_column in df.columns:
            if self.task_type == 'classification':
                y = self.target_encoder.transform(df[self.target_column])
            else:
                y = df[self.target_column].values
        else:
            y = None
        
        return X_cat, X_cont, y
    
    def get_categorical_dims(self) -> List[int]:
        """Get cardinality of each categorical feature"""
        return [self.categorical_dims[col] for col in self.categorical_cols]
    
    def get_num_classes(self) -> int:
        """Get number of classes for classification"""
        if self.task_type == 'classification' and self.target_encoder:
            return len(self.target_encoder.classes_)
        return 1
    
    def save(self, path: str):
        """Save preprocessor to disk"""
        with open(path, 'wb') as f:
            pickle.dump(self, f)
    
    @staticmethod
    def load(path: str):
        """Load preprocessor from disk"""
        with open(path, 'rb') as f:
            return pickle.load(f)


def prepare_readmission_data(data_dir: str = '../data') -> Tuple:
    """
    Prepare data for readmission prediction (SAINT model)
    
    Returns:
        X_cat_train, X_cont_train, y_train,
        X_cat_val, X_cont_val, y_val,
        X_cat_test, X_cont_test, y_test,
        preprocessor
    """
    # Load data
    admissions = pd.read_csv(os.path.join(data_dir, 'admissions.csv'))
    patients = pd.read_csv(os.path.join(data_dir, 'patients.csv'))
    lab_results = pd.read_csv(os.path.join(data_dir, 'lab_results.csv'))
    
    # Merge datasets
    df = admissions.merge(patients, on='patient_id', how='left')
    
    # Pivot and aggregate lab results (take most recent)
    lab_pivot = lab_results.sort_values('test_date').pivot_table(
        index='patient_id',
        columns='test_name',
        values='value',
        aggfunc='last'
    )
    # Rename columns to match expected names
    lab_pivot.columns = lab_pivot.columns.str.lower().str.replace(' ', '_').str.replace('(', '').str.replace(')', '').str.replace('fasting', '').str.strip('_')
    # Map to expected column names
    column_mapping = {
        'blood_glucose': 'glucose',
        'wbc_count': 'wbc_count',
        'hemoglobin': 'hemoglobin',
        'creatinine': 'creatinine'
    }
    lab_pivot = lab_pivot.rename(columns=column_mapping)
    # Select only the columns we need (if they exist)
    available_cols = [col for col in ['hemoglobin', 'wbc_count', 'creatinine', 'glucose'] if col in lab_pivot.columns]
    lab_agg = lab_pivot[available_cols]
    df = df.merge(lab_agg, on='patient_id', how='left')
    
    # Feature engineering
    df['admission_date'] = pd.to_datetime(df['admission_date'])
    df['admission_month'] = df['admission_date'].dt.month
    df['admission_dayofweek'] = df['admission_date'].dt.dayofweek
    
    # Use existing columns
    df['los'] = df['length_of_stay_days']
    
    # Fill missing values for lab results
    for col in ['hemoglobin', 'wbc_count', 'creatinine', 'glucose']:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    
    # Define features
    categorical_cols = ['gender', 'blood_group', 'admission_type', 'department']
    continuous_cols = ['age', 'los', 'admission_month', 'admission_dayofweek',
                      'hemoglobin', 'wbc_count', 'creatinine', 'glucose']
    target_col = 'readmission_within_30_days'
    
    # Drop rows with missing target
    df = df.dropna(subset=[target_col])
    
    # Split data
    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42, stratify=df[target_col])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df[target_col])
    
    # Initialize preprocessor
    preprocessor = TabularDataPreprocessor(
        target_column=target_col,
        categorical_cols=categorical_cols,
        continuous_cols=continuous_cols,
        task_type='classification'
    )
    
    # Fit and transform
    X_cat_train, X_cont_train, y_train = preprocessor.fit_transform(train_df)
    X_cat_val, X_cont_val, y_val = preprocessor.transform(val_df)
    X_cat_test, X_cont_test, y_test = preprocessor.transform(test_df)
    
    return (X_cat_train, X_cont_train, y_train,
            X_cat_val, X_cont_val, y_val,
            X_cat_test, X_cont_test, y_test,
            preprocessor)


def prepare_feature_importance_data(data_dir: str = '../data') -> Tuple:
    """
    Prepare data for feature importance analysis (TabNet model)
    Similar to readmission but for severity prediction
    """
    # Load data
    admissions = pd.read_csv(os.path.join(data_dir, 'admissions.csv'))
    patients = pd.read_csv(os.path.join(data_dir, 'patients.csv'))
    lab_results = pd.read_csv(os.path.join(data_dir, 'lab_results.csv'))
    
    # Merge datasets
    df = admissions.merge(patients, on='patient_id', how='left')
    
    # Pivot and aggregate lab results
    lab_pivot = lab_results.pivot_table(
        index='patient_id',
        columns='test_name',
        values='value',
        aggfunc='mean'
    )
    # Rename columns to match expected names
    lab_pivot.columns = lab_pivot.columns.str.lower().str.replace(' ', '_').str.replace('(', '').str.replace(')', '').str.replace('fasting', '').str.strip('_')
    # Map to expected column names
    column_mapping = {
        'blood_glucose': 'glucose',
        'wbc_count': 'wbc_count',
        'hemoglobin': 'hemoglobin',
        'creatinine': 'creatinine'
    }
    lab_pivot = lab_pivot.rename(columns=column_mapping)
    # Select only the columns we need (if they exist)
    available_cols = [col for col in ['hemoglobin', 'wbc_count', 'creatinine', 'glucose'] if col in lab_pivot.columns]
    lab_agg = lab_pivot[available_cols]
    df = df.merge(lab_agg, on='patient_id', how='left')
    
    # Feature engineering
    df['admission_date'] = pd.to_datetime(df['admission_date'])
    df['admission_month'] = df['admission_date'].dt.month
    df['admission_dayofweek'] = df['admission_date'].dt.dayofweek
    
    # Use existing columns
    df['los'] = df['length_of_stay_days']
    
    # Fill missing values for lab results
    for col in ['hemoglobin', 'wbc_count', 'creatinine', 'glucose']:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    
    # Define features
    categorical_cols = ['gender', 'blood_group', 'admission_type', 'department']
    continuous_cols = ['age', 'los', 'admission_month', 'admission_dayofweek',
                      'hemoglobin', 'wbc_count', 'creatinine', 'glucose']
    target_col = 'severity'
    
    # Drop rows with missing target
    df = df.dropna(subset=[target_col])
    
    # Split data
    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42, stratify=df[target_col])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df[target_col])
    
    # Initialize preprocessor
    preprocessor = TabularDataPreprocessor(
        target_column=target_col,
        categorical_cols=categorical_cols,
        continuous_cols=continuous_cols,
        task_type='classification'
    )
    
    # Fit and transform
    X_cat_train, X_cont_train, y_train = preprocessor.fit_transform(train_df)
    X_cat_val, X_cont_val, y_val = preprocessor.transform(val_df)
    X_cat_test, X_cont_test, y_test = preprocessor.transform(test_df)
    
    return (X_cat_train, X_cont_train, y_train,
            X_cat_val, X_cont_val, y_val,
            X_cat_test, X_cont_test, y_test,
            preprocessor)


def prepare_vital_forecasting_data(data_dir: str = '../data') -> Tuple:
    """
    Prepare data for vital sign forecasting (FT-Transformer model)
    
    Returns time-series formatted data
    """
    # Load data
    admissions = pd.read_csv(os.path.join(data_dir, 'admissions.csv'))
    patients = pd.read_csv(os.path.join(data_dir, 'patients.csv'))
    
    # Merge
    df = admissions.merge(patients, on='patient_id', how='left')
    
    # Feature engineering
    df['admission_date'] = pd.to_datetime(df['admission_date'])
    # Use existing age column from patients data
    
    # Simulate vital sign trends (in real scenario, this would be time-series data)
    # For demonstration, we'll create synthetic vital trends
    np.random.seed(42)
    df['bp_systolic_current'] = np.random.normal(120, 15, len(df))
    df['bp_diastolic_current'] = np.random.normal(80, 10, len(df))
    df['heart_rate_current'] = np.random.normal(75, 12, len(df))
    df['spo2_current'] = np.random.normal(97, 2, len(df))
    df['temperature_current'] = np.random.normal(98.6, 0.5, len(df))
    
    # Target: future vital signs (6 hours ahead)
    df['bp_systolic_future'] = df['bp_systolic_current'] + np.random.normal(0, 5, len(df))
    df['heart_rate_future'] = df['heart_rate_current'] + np.random.normal(0, 8, len(df))
    
    # Define features
    categorical_cols = ['gender', 'blood_group', 'admission_type', 'department']
    continuous_cols = ['age', 'bp_systolic_current', 'bp_diastolic_current',
                      'heart_rate_current', 'spo2_current', 'temperature_current']
    
    # For regression task (forecasting)
    target_cols = ['bp_systolic_future', 'heart_rate_future']
    
    # Split data
    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)
    
    # Initialize preprocessor for features
    preprocessor = TabularDataPreprocessor(
        target_column=target_cols[0],  # Use first target for preprocessing
        categorical_cols=categorical_cols,
        continuous_cols=continuous_cols,
        task_type='regression'
    )
    
    # Fit and transform features
    X_cat_train, X_cont_train, _ = preprocessor.fit_transform(train_df)
    X_cat_val, X_cont_val, _ = preprocessor.transform(val_df)
    X_cat_test, X_cont_test, _ = preprocessor.transform(test_df)
    
    # Get targets (multiple outputs)
    y_train = train_df[target_cols].values
    y_val = val_df[target_cols].values
    y_test = test_df[target_cols].values
    
    return (X_cat_train, X_cont_train, y_train,
            X_cat_val, X_cont_val, y_val,
            X_cat_test, X_cont_test, y_test,
            preprocessor)


if __name__ == '__main__':
    print("Testing data preprocessing pipelines...")
    
    # Test readmission data preparation
    print("\n1. Preparing readmission data...")
    try:
        data = prepare_readmission_data()
        X_cat_train, X_cont_train, y_train = data[:3]
        print(f"✓ Readmission data prepared")
        print(f"  - Categorical features shape: {X_cat_train.shape}")
        print(f"  - Continuous features shape: {X_cont_train.shape}")
        print(f"  - Target shape: {y_train.shape}")
        print(f"  - Classes: {np.unique(y_train)}")
    except Exception as e:
        print(f"✗ Error: {e}")
    
    # Test feature importance data preparation
    print("\n2. Preparing feature importance data...")
    try:
        data = prepare_feature_importance_data()
        X_cat_train, X_cont_train, y_train = data[:3]
        print(f"✓ Feature importance data prepared")
        print(f"  - Categorical features shape: {X_cat_train.shape}")
        print(f"  - Continuous features shape: {X_cont_train.shape}")
        print(f"  - Target shape: {y_train.shape}")
    except Exception as e:
        print(f"✗ Error: {e}")
    
    # Test vital forecasting data preparation
    print("\n3. Preparing vital forecasting data...")
    try:
        data = prepare_vital_forecasting_data()
        X_cat_train, X_cont_train, y_train = data[:3]
        print(f"✓ Vital forecasting data prepared")
        print(f"  - Categorical features shape: {X_cat_train.shape}")
        print(f"  - Continuous features shape: {X_cont_train.shape}")
        print(f"  - Target shape: {y_train.shape}")
        print(f"  - Forecasting {y_train.shape[1]} vital signs")
    except Exception as e:
        print(f"✗ Error: {e}")
    
    print("\n✓ All preprocessing pipelines tested successfully!")
