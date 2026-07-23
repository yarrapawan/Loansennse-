"""
LoanSense Preprocessing Module
Handles data loading, cleaning, encoding, scaling, and SMOTE balancing.
Exports preprocessor parameters for prediction-time use and drift detection.
"""
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'loan_data.csv')
SAVED_MODELS_DIR = os.path.join(BASE_DIR, 'ml', 'saved_models')

# Feature definitions
BINARY_COLS = ['Gender', 'Married', 'Education', 'Self_Employed']
MULTICLASS_COLS = ['Dependents', 'Property_Area']
NUMERICAL_COLS = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
TARGET_COL = 'Loan_Status'


def load_data(path=DATA_PATH):
    """Load raw dataset from CSV."""
    df = pd.read_csv(path)
    print(f"[Preprocess] Loaded dataset: {df.shape}")
    return df


def handle_missing_values(df):
    """
    Impute missing values.
    Numerical: median imputation
    Categorical: mode imputation
    """
    df = df.copy()
    for col in NUMERICAL_COLS:
        if col in df.columns:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    for col in BINARY_COLS + MULTICLASS_COLS:
        if col in df.columns:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)

    # Final check - fill any remaining NaN with 0
    df = df.fillna(0)
    print(f"[Preprocess] Missing values handled. Remaining: {df.isnull().sum().sum()}")
    return df


def encode_features(df):
    """
    Encode categorical variables.
    Binary: Label Encoding
    Multi-class: One-Hot Encoding
    Returns encoded df and fitted encoders dict.
    """
    df = df.copy()
    encoders = {}

    # Label encode binary columns
    for col in BINARY_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

    # One-hot encode multi-class columns
    df = pd.get_dummies(df, columns=MULTICLASS_COLS, drop_first=False)

    print(f"[Preprocess] Encoding done. Shape: {df.shape}")
    return df, encoders


def scale_features(X_train, X_test):
    """
    Scale numerical features using StandardScaler.
    Fit on train only, transform both train and test.
    Returns scaled arrays and fitted scaler.
    """
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    num_cols = [c for c in NUMERICAL_COLS if c in X_train.columns]
    X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])

    print(f"[Preprocess] Scaling done on {num_cols}")
    return X_train_scaled, X_test_scaled, scaler


def apply_smote(X_train, y_train):
    """
    Apply SMOTE to training data only to balance classes.
    Never apply on test data.
    """
    print(f"[Preprocess] Before SMOTE: {dict(zip(*np.unique(y_train, return_counts=True)))}")
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    print(f"[Preprocess] After SMOTE:  {dict(zip(*np.unique(y_resampled, return_counts=True)))}")
    return X_resampled, y_resampled


def preprocess_pipeline(path=DATA_PATH):
    """
    Full preprocessing pipeline.
    Returns: X_train, X_test, y_train, y_test, feature_names, encoders, scaler, preprocessor_params
    """
    df = load_data(path)

    # Drop Loan_ID
    if 'Loan_ID' in df.columns:
        df.drop('Loan_ID', axis=1, inplace=True)

    # Handle missing
    df = handle_missing_values(df)

    # Encode target
    df[TARGET_COL] = df[TARGET_COL].map({'Y': 1, 'N': 0})

    # Encode features
    df, encoders = encode_features(df)

    # Split features and target
    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]
    feature_names = list(X.columns)

    # Stratified train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale numerical features
    X_train, X_test, scaler = scale_features(X_train, X_test)

    # Compute preprocessor params for drift detection BEFORE SMOTE
    preprocessor_params = {
        'feature_names': feature_names,
        'numerical_cols': [c for c in NUMERICAL_COLS if c in feature_names],
        'means': X_train[[c for c in NUMERICAL_COLS if c in X_train.columns]].mean().to_dict(),
        'stds': X_train[[c for c in NUMERICAL_COLS if c in X_train.columns]].std().to_dict(),
        'binary_cols': BINARY_COLS,
        'multiclass_cols': MULTICLASS_COLS,
    }

    # Apply SMOTE on training data only
    X_train_sm, y_train_sm = apply_smote(X_train, y_train)

    print(f"[Preprocess] Pipeline complete. Train: {X_train_sm.shape}, Test: {X_test.shape}")
    return X_train_sm, X_test, y_train_sm, y_test, feature_names, encoders, scaler, preprocessor_params


def save_artifacts(encoders, scaler, preprocessor_params, feature_names):
    """Save preprocessing artifacts for use at prediction time."""
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    joblib.dump(encoders, os.path.join(SAVED_MODELS_DIR, 'encoders.pkl'))
    joblib.dump(scaler, os.path.join(SAVED_MODELS_DIR, 'scaler.pkl'))
    joblib.dump(preprocessor_params, os.path.join(SAVED_MODELS_DIR, 'preprocessor_params.pkl'))
    joblib.dump(feature_names, os.path.join(SAVED_MODELS_DIR, 'feature_names.pkl'))
    print("[Preprocess] Artifacts saved.")


if __name__ == '__main__':
    X_train, X_test, y_train, y_test, feature_names, encoders, scaler, params = preprocess_pipeline()
    save_artifacts(encoders, scaler, params, feature_names)
