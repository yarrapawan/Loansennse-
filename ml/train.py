"""
LoanSense Training Module
Trains 5 classifiers with hyperparameter tuning, selects best by F1-rejection,
generates SHAP summary plots, and saves all artifacts.
"""
import os
import sys
import time
import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.preprocess import preprocess_pipeline, save_artifacts, DATA_PATH, SAVED_MODELS_DIR
from ml.evaluate import evaluate_model, select_best_model

# Output paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHAP_PLOT_PATH = os.path.join(BASE_DIR, 'app', 'static', 'plots', 'shap_summary.png')
os.makedirs(os.path.join(BASE_DIR, 'app', 'static', 'plots'), exist_ok=True)
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

# Model definitions with hyperparameter search spaces
MODELS = {
    'Logistic Regression': {
        'model': LogisticRegression(random_state=42, max_iter=1000),
        'params': {
            'C': [0.01, 0.1, 1, 10, 100],
            'solver': ['lbfgs', 'liblinear'],
            'penalty': ['l2']
        }
    },
    'Decision Tree': {
        'model': DecisionTreeClassifier(random_state=42),
        'params': {
            'max_depth': [3, 5, 7, 10, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'criterion': ['gini', 'entropy']
        }
    },
    'Random Forest': {
        'model': RandomForestClassifier(random_state=42),
        'params': {
            'n_estimators': [100, 200, 300],
            'max_depth': [5, 10, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2],
        }
    },
    'SVM': {
        'model': SVC(random_state=42, probability=True),
        'params': {
            'C': [0.1, 1, 10],
            'kernel': ['rbf', 'linear'],
            'gamma': ['scale', 'auto']
        }
    },
    'XGBoost': {
        'model': XGBClassifier(random_state=42, eval_metric='logloss', verbosity=0),
        'params': {
            'learning_rate': [0.01, 0.1, 0.2],
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7],
            'subsample': [0.8, 1.0],
        }
    }
}


def train_all_models(X_train, y_train, X_test, y_test):
    """
    Train all 5 models with RandomizedSearchCV and 5-fold stratified CV.
    Returns list of (model_name, best_estimator, metrics) tuples.
    """
    all_results = []
    trained_models = {}

    for name, config in MODELS.items():
        print(f"\n[Train] Tuning {name}...")
        t0 = time.time()

        search = RandomizedSearchCV(
            estimator=config['model'],
            param_distributions=config['params'],
            n_iter=10,
            cv=5,
            scoring='f1',
            random_state=42,
            n_jobs=-1,
            verbose=0
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_

        elapsed = round(time.time() - t0, 2)
        print(f"[Train] {name} tuned in {elapsed}s. Best params: {search.best_params_}")

        metrics = evaluate_model(best_model, X_test, y_test, model_name=name)
        metrics['training_time'] = elapsed

        all_results.append(metrics)
        trained_models[name] = best_model

    return all_results, trained_models


def generate_shap_summary(model, X_train, feature_names, model_name):
    """
    Generate global SHAP summary bar plot and save to static folder.
    Uses feature importances as fallback if SHAP fails.
    """
    try:
        import shap
        print(f"[SHAP] Generating summary plot for {model_name}...")

        X_sample = X_train[:100] if len(X_train) > 100 else X_train
        if hasattr(X_sample, 'values'):
            X_sample = X_sample.values
        X_sample = np.array(X_sample, dtype=float)

        mean_abs = None

        try:
            if model_name in ['Random Forest', 'Decision Tree', 'XGBoost']:
                explainer = shap.TreeExplainer(model)
                shap_out = explainer(X_sample)

                # New SHAP API returns Explanation object
                if hasattr(shap_out, 'values'):
                    sv = np.array(shap_out.values)
                    if sv.ndim == 3:
                        sv = sv[:, :, 1]   # class 1 (Approved)
                    elif sv.ndim == 1:
                        sv = sv.reshape(1, -1)
                    mean_abs = np.abs(sv).mean(axis=0)
                else:
                    sv = np.array(shap_out)
                    if sv.ndim == 3:
                        sv = sv[:, :, 1]
                    mean_abs = np.abs(sv).mean(axis=0)
            else:
                background = shap.kmeans(X_sample, min(10, len(X_sample)))
                explainer = shap.KernelExplainer(model.predict_proba, background)
                sv = np.array(explainer.shap_values(X_sample[:20], nsamples=50))
                if sv.ndim == 3:
                    sv = sv[:, :, 1]
                elif isinstance(sv, list):
                    sv = np.array(sv[1])
                mean_abs = np.abs(sv).mean(axis=0)
        except Exception as shap_err:
            print(f"[SHAP] SHAP computation failed ({shap_err}), using feature importances instead.")

        # Fallback: use built-in feature importances if available
        if mean_abs is None:
            if hasattr(model, 'feature_importances_'):
                mean_abs = model.feature_importances_
                print("[SHAP] Using feature_importances_ as fallback.")
            else:
                print("[SHAP] No importances available, skipping plot.")
                return False

        mean_abs = np.array(mean_abs, dtype=float)

        # Build plot
        feature_names_arr = np.array(feature_names)
        n_show = min(15, len(feature_names_arr))
        indices = np.argsort(mean_abs)[::-1][:n_show]
        top_features = list(feature_names_arr[indices])
        top_values = list(mean_abs[indices])

        bar_colors = ['#4361ee' if v > float(np.median(top_values)) else '#7209b7'
                      for v in top_values]

        fig, ax = plt.subplots(figsize=(10, 6))
        y_pos = list(range(len(top_features)))
        ax.barh(y_pos, top_values[::-1], color=bar_colors[::-1])
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_features[::-1], fontsize=10)
        ax.set_xlabel('Mean |SHAP Value| / Feature Importance', fontsize=12)
        ax.set_title(f'Feature Importance — {model_name}', fontsize=14, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        plt.savefig(SHAP_PLOT_PATH, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"[SHAP] Summary plot saved to {SHAP_PLOT_PATH}")
        return True

    except Exception as e:
        print(f"[SHAP] Warning: Could not generate summary plot: {e}")
        return False


def save_all_artifacts(best_model, best_model_name, all_results, encoders, scaler, preprocessor_params, feature_names):
    """Save best model and all preprocessing artifacts."""
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    joblib.dump(best_model, os.path.join(SAVED_MODELS_DIR, 'best_model.pkl'))
    joblib.dump({'model_name': best_model_name}, os.path.join(SAVED_MODELS_DIR, 'model_info.pkl'))
    joblib.dump(all_results, os.path.join(SAVED_MODELS_DIR, 'all_results.pkl'))
    save_artifacts(encoders, scaler, preprocessor_params, feature_names)
    print(f"[Train] All artifacts saved. Best model: {best_model_name}")


def run_training(data_path=DATA_PATH):
    """Main training entry point."""
    print("=" * 60)
    print("  LoanSense Model Training Pipeline")
    print("=" * 60)

    # Preprocess
    X_train, X_test, y_train, y_test, feature_names, encoders, scaler, params = preprocess_pipeline(data_path)

    # Train all models
    all_results, trained_models = train_all_models(X_train, y_train, X_test, y_test)

    # Select best
    best_result = select_best_model(all_results)
    best_model_name = best_result['model_name']
    best_model = trained_models[best_model_name]

    # Generate SHAP summary
    if hasattr(X_train, 'values'):
        X_for_shap = X_train.values
    else:
        X_for_shap = X_train
    generate_shap_summary(best_model, X_for_shap, feature_names, best_model_name)

    # Save everything
    save_all_artifacts(best_model, best_model_name, all_results, encoders, scaler, params, feature_names)

    print("\n" + "=" * 60)
    print(f"  Training Complete! Best Model: {best_model_name}")
    print(f"  F1-Rejection: {best_result['f1_rejection']:.4f}")
    print(f"  ROC-AUC: {best_result['roc_auc']:.4f}")
    print(f"  Business Cost: {best_result['business_cost']}")
    print("=" * 60)
    return all_results, best_model_name


if __name__ == '__main__':
    run_training()
