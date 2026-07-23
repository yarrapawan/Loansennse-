"""
LoanSense API Routes
JWT-protected REST endpoints for prediction, history, and metrics.
"""
import json
import numpy as np
import pandas as pd
from datetime import datetime
from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import (
    create_access_token, jwt_required, get_jwt_identity
)
import bcrypt
from app import db, model_state, limiter, csrf
from app.models.models import User, Prediction, ModelMetric, AuditLog
from app.routes.prediction import preprocess_input, get_risk_level
from app.services.drift_monitor import check_drift

api_bp = Blueprint('api', __name__)


# Exempt API routes from CSRF (they use JWT instead)
@api_bp.before_request
def exempt_csrf():
    pass


# ─── Auth Endpoints ────────────────────────────────────────────────────────────

@api_bp.route('/auth/register', methods=['POST'])
@limiter.limit("5 per minute")
def api_register():
    """
    POST /api/auth/register
    Register a new user account.
    Body: { username, email, password }
    """
    data = request.get_json() or {}
    username = str(data.get('username', '')).strip()[:80]
    email = str(data.get('email', '')).strip()[:120]
    password = str(data.get('password', ''))

    if not username or not email or not password:
        return jsonify({'error': 'username, email, and password are required'}), 400

    if len(password) < 6:
        return jsonify({'error': 'Password must be at least 6 characters'}), 400

    if User.query.filter_by(username=username).first():
        return jsonify({'error': 'Username already taken'}), 409

    if User.query.filter_by(email=email).first():
        return jsonify({'error': 'Email already registered'}), 409

    pw_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    user = User(username=username, email=email, password_hash=pw_hash, role='user')
    db.session.add(user)
    db.session.commit()

    return jsonify({'message': 'Account created successfully', 'user_id': user.id}), 201


@api_bp.route('/auth/login', methods=['POST'])
@limiter.limit("5 per minute")
def api_login():
    """
    POST /api/auth/login
    Authenticate and receive a JWT token.
    Body: { email, password }
    Returns: { access_token, username, role }
    """
    data = request.get_json() or {}
    email = str(data.get('email', '')).strip()
    password = str(data.get('password', ''))

    user = User.query.filter_by(email=email).first()

    if not user or not bcrypt.checkpw(password.encode(), user.password_hash.encode()):
        return jsonify({'error': 'Invalid email or password'}), 401

    if not user.is_active:
        return jsonify({'error': 'Account deactivated'}), 403

    user.last_login = datetime.utcnow()
    log = AuditLog(user_id=user.id, action='API Login', ip_address=request.remote_addr)
    db.session.add(log)
    db.session.commit()

    token = create_access_token(identity=str(user.id))
    return jsonify({
        'access_token': token,
        'username': user.username,
        'role': user.role
    }), 200


# ─── Prediction Endpoint ───────────────────────────────────────────────────────

@api_bp.route('/predict', methods=['POST'])
@jwt_required()
@limiter.limit("30 per minute")
def api_predict():
    """
    POST /api/predict
    Submit loan application for prediction.
    Requires: Bearer JWT token in Authorization header.
    Body: {
        gender, married, dependents, education, self_employed,
        applicant_income, coapplicant_income, loan_amount,
        loan_term, credit_history, property_area
    }
    Returns: { result, probability, risk_level, explanation, model_used, drift_warning }
    """
    if not model_state['loaded']:
        return jsonify({'error': 'Model not loaded. Run ml/train.py first.'}), 503

    user_id = int(get_jwt_identity())
    user = User.query.get(user_id)
    if not user:
        return jsonify({'error': 'User not found'}), 404

    data = request.get_json() or {}

    # Validate required fields
    required = ['gender', 'married', 'dependents', 'education', 'self_employed',
                'applicant_income', 'coapplicant_income', 'loan_amount',
                'loan_term', 'credit_history', 'property_area']
    missing = [f for f in required if f not in data]
    if missing:
        return jsonify({'error': f'Missing fields: {missing}'}), 400

    # Preprocess
    feature_names = model_state['feature_names']
    try:
        input_array, raw_dict = preprocess_input(data, feature_names)
    except Exception as e:
        return jsonify({'error': f'Preprocessing failed: {str(e)}'}), 400

    # Business Rules Engine — checks before ML
    from app.services.business_rules import apply_business_rules
    forced_result, rule_reasons, rule_warnings, score_adj = apply_business_rules(data, {})

    # ML Prediction
    import pandas as pd
    model    = model_state['model']
    input_df = pd.DataFrame([dict(zip(feature_names, input_array))])
    ml_prob  = float(model.predict_proba(input_df)[0][1])

    # Combine: adjust ML probability with business rule score
    # Smart blend: when ML gives extreme 0% or 100% (due to synthetic data),
    # let business rules dominate the final decision
    ml_extreme = ml_prob < 0.05 or ml_prob > 0.95
    if ml_extreme:
        rule_base     = 0.5 + (score_adj * 1.4)
        adjusted_prob = max(0.01, min(0.99, rule_base * 0.7 + ml_prob * 0.3))
    else:
        adjusted_prob = max(0.01, min(0.99, ml_prob + score_adj))

    if forced_result == 'Rejected':
        prob   = min(adjusted_prob, 0.25)
        result = 'Rejected'
    elif forced_result == 'Approved':
        prob   = max(adjusted_prob, 0.75)
        result = 'Approved'
    else:
        prob   = adjusted_prob
        result = 'Approved' if prob >= 0.5 else 'Rejected'
    risk_level = get_risk_level(prob)

    # Drift check
    has_drift, drift_features = check_drift(raw_dict, model_state['preprocessor_params'])

    # SHAP explanation
    explanation = ''
    if model_state.get('shap_explainer'):
        from app.services.shap_explainer import explain_prediction
        _, explanation, _, shap_dict = explain_prediction(
            input_array, model_state['shap_explainer'],
            feature_names, model_state['model_name']
        )
    else:
        shap_dict = {}

    # Save to DB
    display_inputs = {k: str(v) for k, v in data.items()}
    pred = Prediction(
        user_id=user_id,
        input_features=json.dumps(display_inputs),
        prediction_result=result,
        probability=round(prob, 4),
        risk_level=risk_level,
        shap_values=json.dumps(shap_dict),
        model_used=model_state['model_name'],
        drift_warning=has_drift,
    )
    log = AuditLog(user_id=user_id, action=f'API Prediction: {result}',
                   ip_address=request.remote_addr)
    db.session.add(pred)
    db.session.add(log)
    db.session.commit()

    return jsonify({
        'prediction_id':  pred.id,
        'result':         result,
        'probability':    round(prob * 100, 2),
        'risk_level':     risk_level,
        'explanation':    explanation,
        'model_used':     model_state['model_name'],
        'drift_warning':  has_drift,
        'drift_features': drift_features,
        'rule_reasons':   rule_reasons,
        'rule_warnings':  rule_warnings,
        'ml_probability': round(ml_prob * 100, 2),
    }), 200


# ─── History Endpoint ──────────────────────────────────────────────────────────

@api_bp.route('/history', methods=['GET'])
@jwt_required()
def api_history():
    """
    GET /api/history
    Returns prediction history for the logged-in user.
    Query params: page (default 1), per_page (default 10)
    """
    user_id = int(get_jwt_identity())
    page = request.args.get('page', 1, type=int)
    per_page = min(request.args.get('per_page', 10, type=int), 50)

    preds = Prediction.query.filter_by(user_id=user_id)\
                            .order_by(Prediction.created_at.desc())\
                            .paginate(page=page, per_page=per_page)

    items = [{
        'id': p.id,
        'result': p.prediction_result,
        'probability': round(p.probability * 100, 2),
        'risk_level': p.risk_level,
        'model_used': p.model_used,
        'drift_warning': p.drift_warning,
        'created_at': p.created_at.strftime('%Y-%m-%d %H:%M'),
    } for p in preds.items]

    return jsonify({
        'predictions': items,
        'total': preds.total,
        'page': preds.page,
        'pages': preds.pages,
    }), 200


# ─── Metrics Endpoint ──────────────────────────────────────────────────────────

@api_bp.route('/public-metrics', methods=['GET'])
def api_public_metrics():
    """
    GET /api/public-metrics
    Returns model metrics without requiring JWT (for dashboard display).
    """
    metrics = ModelMetric.query.order_by(ModelMetric.trained_at.desc()).all()
    data = [{
        'model_name': m.model_name,
        'accuracy': m.accuracy,
        'precision': m.precision,
        'recall': m.recall,
        'f1_score': m.f1_score,
        'f1_rejection': m.f1_rejection,
        'roc_auc': m.roc_auc,
        'business_cost': m.business_cost,
        'false_approvals': m.false_approvals,
        'false_rejections': m.false_rejections,
        'training_time': m.training_time,
        'is_active': m.is_active,
        'trained_at': m.trained_at.strftime('%Y-%m-%d %H:%M') if m.trained_at else None,
    } for m in metrics]
    return jsonify({'models': data, 'count': len(data)}), 200
def api_metrics():
    """
    GET /api/metrics
    Returns all model performance metrics.
    """
    metrics = ModelMetric.query.order_by(ModelMetric.trained_at.desc()).all()
    data = [{
        'model_name': m.model_name,
        'accuracy': m.accuracy,
        'precision': m.precision,
        'recall': m.recall,
        'f1_score': m.f1_score,
        'f1_rejection': m.f1_rejection,
        'roc_auc': m.roc_auc,
        'business_cost': m.business_cost,
        'false_approvals': m.false_approvals,
        'false_rejections': m.false_rejections,
        'training_time': m.training_time,
        'is_active': m.is_active,
        'trained_at': m.trained_at.strftime('%Y-%m-%d %H:%M') if m.trained_at else None,
    } for m in metrics]

    return jsonify({'models': data, 'count': len(data)}), 200
