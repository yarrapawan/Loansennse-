"""
LoanSense Drift Monitor
Detects if incoming prediction inputs are outside training distribution.
Uses Z-score: if |z| > 3, the value is flagged as unusual.
"""
import numpy as np


def check_drift(input_dict, preprocessor_params):
    """
    Check each numerical feature against training distribution.
    Returns (has_drift: bool, drift_features: list of str)
    """
    means = preprocessor_params.get('means', {})
    stds = preprocessor_params.get('stds', {})
    numerical_cols = preprocessor_params.get('numerical_cols', [])
    drift_features = []

    for col in numerical_cols:
        if col not in input_dict:
            continue
        val = input_dict.get(col)
        if val is None:
            continue
        mean = means.get(col, 0)
        std = stds.get(col, 1)
        if std == 0:
            continue
        z = abs((float(val) - mean) / std)
        if z > 3:
            drift_features.append(col)

    has_drift = len(drift_features) > 0
    return has_drift, drift_features
