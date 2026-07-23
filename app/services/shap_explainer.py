"""
LoanSense SHAP Explainer Service
Generates individual SHAP explanations and base64 bar charts for each prediction.
Uses cached explainer from app startup. Handles both old and new SHAP API formats.
"""
import numpy as np
import base64
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# Human-readable feature name mapping
FEATURE_LABELS = {
    'ApplicantIncome': 'Applicant Income',
    'CoapplicantIncome': 'Co-applicant Income',
    'LoanAmount': 'Loan Amount',
    'Loan_Amount_Term': 'Loan Term',
    'Credit_History': 'Credit History',
    'Gender': 'Gender',
    'Married': 'Marital Status',
    'Education': 'Education',
    'Self_Employed': 'Self Employed',
    'Dependents_0': 'Dependents: 0',
    'Dependents_1': 'Dependents: 1',
    'Dependents_2': 'Dependents: 2',
    'Dependents_3+': 'Dependents: 3+',
    'Property_Area_Urban': 'Property: Urban',
    'Property_Area_Semiurban': 'Property: Semiurban',
    'Property_Area_Rural': 'Property: Rural',
}


def _extract_shap_values(shap_out, class_idx=1):
    """
    Safely extract a 1D numpy array of SHAP values from any SHAP output format.
    Handles: list of arrays, Explanation objects, 2D/3D arrays.
    """
    # New SHAP API: Explanation object
    if hasattr(shap_out, 'values'):
        sv = np.array(shap_out.values)
    elif isinstance(shap_out, list):
        sv = np.array(shap_out[class_idx]) if len(shap_out) > class_idx else np.array(shap_out[0])
    else:
        sv = np.array(shap_out)

    # Shape handling
    if sv.ndim == 3:
        # (samples, features, classes)
        sv = sv[:, :, class_idx]
    if sv.ndim == 2:
        sv = sv[0]   # take first sample
    if sv.ndim == 0:
        sv = sv.reshape(1)

    return sv.astype(float)


def explain_prediction(input_array, explainer, feature_names, model_name, top_n=3):
    """
    Generate SHAP values for a single prediction.
    Returns (shap_chart_b64, explanation_text, top_features_list, shap_dict)
    """
    try:
        input_2d = np.array(input_array, dtype=float).reshape(1, -1)

        if model_name in ['Random Forest', 'Decision Tree', 'XGBoost']:
            try:
                # Try new SHAP Explanation object API first
                shap_out = explainer(input_2d)
                sv = _extract_shap_values(shap_out)
            except Exception:
                # Fallback to old API
                shap_out = explainer.shap_values(input_2d)
                sv = _extract_shap_values(shap_out)
        else:
            shap_out = explainer.shap_values(input_2d, nsamples=50)
            sv = _extract_shap_values(shap_out)

        # Ensure correct length
        if len(sv) != len(feature_names):
            # Try taking second half if doubled
            if len(sv) == len(feature_names) * 2:
                sv = sv[len(feature_names):]
            else:
                sv = sv[:len(feature_names)]

        # Get top N features by absolute SHAP value
        abs_sv = np.abs(sv)
        top_indices = np.argsort(abs_sv)[::-1][:top_n]
        top_features = [(feature_names[i], float(sv[i])) for i in top_indices]

        # Build SHAP dict for DB storage
        shap_dict = {feature_names[i]: float(sv[i]) for i in range(len(feature_names))}

        # Generate bar chart
        chart_b64 = _generate_shap_chart(top_features, feature_names)

        # Build plain-English explanation
        explanation = _build_explanation(top_features)

        return chart_b64, explanation, top_features, shap_dict

    except Exception as e:
        # Fallback: use feature importances if available
        try:
            model = explainer.model if hasattr(explainer, 'model') else None
            if model and hasattr(model, 'feature_importances_'):
                fi = model.feature_importances_
                top_indices = np.argsort(fi)[::-1][:top_n]
                top_features = [(feature_names[i], float(fi[i])) for i in top_indices]
                shap_dict = {feature_names[i]: float(fi[i]) for i in range(len(feature_names))}
                chart_b64 = _generate_shap_chart(top_features, feature_names)
                explanation = _build_explanation(top_features)
                return chart_b64, explanation, top_features, shap_dict
        except Exception:
            pass

        return None, f"Explanation unavailable: {str(e)[:100]}", [], {}


def _generate_shap_chart(top_features, feature_names):
    """Generate horizontal bar chart of SHAP values. Returns base64 PNG string."""
    try:
        if not top_features:
            return None

        labels = [FEATURE_LABELS.get(f[0], f[0]) for f in top_features]
        values = [float(f[1]) for f in top_features]
        colors = ['#22c55e' if v > 0 else '#ef4444' for v in values]

        fig, ax = plt.subplots(figsize=(7, max(3, len(top_features) * 0.8)))
        y_pos = list(range(len(labels)))
        ax.barh(y_pos, values[::-1], color=colors[::-1], height=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels[::-1], fontsize=9)
        ax.axvline(0, color='#374151', linewidth=0.8)
        ax.set_xlabel('Impact on Approval Probability', fontsize=9)
        ax.set_title('Top Factors Affecting Your Decision', fontsize=11,
                     fontweight='bold', pad=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Add value labels on bars
        for i, (v, y) in enumerate(zip(values[::-1], y_pos)):
            label = f"+{v:.3f}" if v > 0 else f"{v:.3f}"
            ax.text(v + (0.002 if v >= 0 else -0.002), y,
                    label, va='center',
                    ha='left' if v >= 0 else 'right', fontsize=8)

        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=120, bbox_inches='tight', facecolor='white')
        plt.close()
        buf.seek(0)
        return base64.b64encode(buf.read()).decode('utf-8')
    except Exception as e:
        return None


def _build_explanation(top_features):
    """Build plain English explanation from top SHAP features."""
    if not top_features:
        return "No explanation available."

    parts = []
    for fname, val in top_features:
        label = FEATURE_LABELS.get(fname, fname)
        direction = 'increased' if val > 0 else 'decreased'
        impact_pct = min(int(abs(val) * 100), 99)
        parts.append(f"{label} {direction} approval chance (impact: ~{impact_pct}%)")

    return "Key factors: " + "; ".join(parts) + "."
