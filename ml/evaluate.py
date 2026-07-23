"""
LoanSense Evaluation Module
Computes all performance metrics including business cost score.
"""
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)


def compute_business_cost(y_true, y_pred, cost_false_approval=5, cost_false_rejection=1):
    """
    Compute business cost score.
    False Approval (approving a bad loan) = 5 units of risk
    False Rejection (rejecting a good loan) = 1 unit of lost opportunity
    Lower cost = better business model.
    """
    cm = confusion_matrix(y_true, y_pred)
    # cm[0][1] = False Positives (predicted approved, actually rejected) = False Approval
    # cm[1][0] = False Negatives (predicted rejected, actually approved) = False Rejection
    false_approvals = cm[0][1] if cm.shape == (2, 2) else 0
    false_rejections = cm[1][0] if cm.shape == (2, 2) else 0
    total_cost = (false_approvals * cost_false_approval) + (false_rejections * cost_false_rejection)
    return int(total_cost), int(false_approvals), int(false_rejections)


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Full evaluation of a trained model.
    Returns dict of all metrics including business cost.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    f1_rejection = f1_score(y_test, y_pred, pos_label=0, zero_division=0)
    roc = roc_auc_score(y_test, y_prob) if y_prob is not None else 0.0
    cm = confusion_matrix(y_test, y_pred).tolist()
    business_cost, fa, fr = compute_business_cost(y_test, y_pred)

    metrics = {
        'model_name': model_name,
        'accuracy': round(float(acc), 4),
        'precision': round(float(prec), 4),
        'recall': round(float(rec), 4),
        'f1_score': round(float(f1), 4),
        'f1_rejection': round(float(f1_rejection), 4),
        'roc_auc': round(float(roc), 4),
        'confusion_matrix': cm,
        'business_cost': business_cost,
        'false_approvals': fa,
        'false_rejections': fr,
    }

    print(f"[Evaluate] {model_name}: Acc={acc:.3f} F1={f1:.3f} F1_Rej={f1_rejection:.3f} "
          f"ROC={roc:.3f} BizCost={business_cost}")
    return metrics


def select_best_model(results):
    """
    Select best model by F1-Score on rejection class (minority).
    Approving bad loans costs more than rejecting good ones.
    """
    best = max(results, key=lambda x: x['f1_rejection'])
    print(f"[Evaluate] Best model selected: {best['model_name']} "
          f"(F1-Rejection={best['f1_rejection']:.4f})")
    return best
