"""
LoanSense Flask Application Factory
Initializes all extensions and registers blueprints.
"""
import os
import json
import joblib
import logging
from datetime import datetime
from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager
from flask_jwt_extended import JWTManager
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_wtf.csrf import CSRFProtect

# Initialize extensions (without app)
db = SQLAlchemy()
login_manager = LoginManager()
jwt = JWTManager()
limiter = Limiter(key_func=get_remote_address)
csrf = CSRFProtect()

# Global model state
model_state = {
    'model': None,
    'scaler': None,
    'encoders': None,
    'preprocessor_params': None,
    'feature_names': None,
    'model_name': None,
    'shap_explainer': None,
    'loaded': False,
}

# Global retraining status
retrain_status = {
    'running': False,
    'stage': '',
    'progress': 0,
    'message': '',
    'error': None,
}


def create_app(config_name='default'):
    """Application factory pattern."""
    app = Flask(__name__)

    # Load config
    from config import config
    app.config.from_object(config[config_name])

    # Initialize extensions
    db.init_app(app)
    login_manager.init_app(app)
    jwt.init_app(app)
    limiter.init_app(app)
    csrf.init_app(app)

    # Login manager settings
    login_manager.login_view = 'auth.login'
    login_manager.login_message = 'Please log in to access this page.'
    login_manager.login_message_category = 'warning'

    # Register blueprints
    from app.routes.auth import auth_bp
    from app.routes.prediction import prediction_bp
    from app.routes.admin import admin_bp
    from app.routes.api import api_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(prediction_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(api_bp, url_prefix='/api/v1')

    # Register main routes
    from app.routes.main import main_bp
    app.register_blueprint(main_bp)

    # Create database tables
    with app.app_context():
        db.create_all()
        _seed_admin(app)
        _load_model(app)
        _load_metrics_to_db(app)

    # Register error handlers
    _register_error_handlers(app)

    return app


def _seed_admin(app):
    """Create default admin accounts if they do not exist."""
    from app.models.models import User
    import bcrypt

    # Define all admin accounts to seed
    admin_accounts = [
        {
            'username': 'pawan',
            'email':    'pawanyarra1234@gmail.com',
            'password': 'pawan123',
            'full_name': 'Pawan Yarra',
        },
        {
            'username': 'rahul',
            'email':    'rahul@loansense.com',
            'password': 'rahul123',
            'full_name': 'Rahul',
        },
        {
            'username': 'yogi',
            'email':    'yogi@loansense.com',
            'password': 'yogi123',
            'full_name': 'Yogi',
        },
    ]

    for acc in admin_accounts:
        existing = User.query.filter_by(username=acc['username']).first()
        if not existing:
            pw_hash = bcrypt.hashpw(
                acc['password'].encode('utf-8'), bcrypt.gensalt()
            ).decode('utf-8')
            user = User(
                username=acc['username'],
                email=acc['email'],
                password_hash=pw_hash,
                role='admin',
                is_active=True,
                full_name=acc.get('full_name', acc['username']),
            )
            db.session.add(user)
            app.logger.info(f"[Seed] Admin created: {acc['username']} ({acc['email']})")

    db.session.commit()


def _load_model(app):
    """Load ML model and preprocessors at startup. Gracefully handles missing files."""
    global model_state
    model_path = app.config['MODEL_PATH']

    if not os.path.exists(model_path):
        app.logger.warning(
            "[Model] best_model.pkl not found. Prediction page will be disabled. "
            "Please run: python ml/train.py"
        )
        model_state['loaded'] = False
        return

    try:
        model_state['model'] = joblib.load(model_path)
        model_state['scaler'] = joblib.load(app.config['SCALER_PATH'])
        model_state['encoders'] = joblib.load(app.config['ENCODERS_PATH'])
        model_state['preprocessor_params'] = joblib.load(app.config['PREPROCESSOR_PARAMS_PATH'])

        feature_names_path = os.path.join(os.path.dirname(model_path), 'feature_names.pkl')
        model_state['feature_names'] = joblib.load(feature_names_path)

        model_info_path = os.path.join(os.path.dirname(model_path), 'model_info.pkl')
        if os.path.exists(model_info_path):
            info = joblib.load(model_info_path)
            model_state['model_name'] = info.get('model_name', 'Unknown')

        model_state['loaded'] = True
        app.logger.info(f"[Model] Loaded: {model_state['model_name']}")

        # Cache SHAP explainer
        _cache_shap_explainer(app)

    except Exception as e:
        app.logger.error(f"[Model] Failed to load: {e}")
        model_state['loaded'] = False


def _cache_shap_explainer(app):
    """Cache SHAP explainer at startup to avoid rebuilding per request."""
    global model_state
    try:
        import shap
        import pandas as pd
        import numpy as np
        from ml.preprocess import preprocess_pipeline

        app.logger.info("[SHAP] Initializing SHAP explainer cache...")
        X_train, _, _, _, _, _, _, _ = preprocess_pipeline(app.config['DATA_PATH'])

        if hasattr(X_train, 'values'):
            X_bg = X_train.values[:50]
        else:
            X_bg = X_train[:50]

        model_name = model_state.get('model_name', '')
        model = model_state['model']

        if model_name in ['Random Forest', 'Decision Tree', 'XGBoost']:
            explainer = shap.TreeExplainer(model)
        else:
            background = shap.kmeans(X_bg, min(10, len(X_bg)))
            explainer = shap.KernelExplainer(model.predict_proba, background)

        model_state['shap_explainer'] = explainer
        model_state['shap_background'] = X_bg
        app.logger.info("[SHAP] Explainer cached successfully.")
    except Exception as e:
        app.logger.warning(f"[SHAP] Could not cache explainer: {e}")


def _load_metrics_to_db(app):
    """Load training metrics into DB if not already present."""
    from app.models.models import ModelMetric
    import joblib

    results_path = os.path.join(os.path.dirname(app.config['MODEL_PATH']), 'all_results.pkl')
    model_info_path = os.path.join(os.path.dirname(app.config['MODEL_PATH']), 'model_info.pkl')

    if not os.path.exists(results_path):
        return

    existing = ModelMetric.query.first()
    if existing:
        return

    try:
        all_results = joblib.load(results_path)
        best_name = joblib.load(model_info_path).get('model_name') if os.path.exists(model_info_path) else None

        for r in all_results:
            metric = ModelMetric(
                model_name=r['model_name'],
                accuracy=r['accuracy'],
                precision=r['precision'],
                recall=r['recall'],
                f1_score=r['f1_score'],
                f1_rejection=r['f1_rejection'],
                roc_auc=r['roc_auc'],
                business_cost=r['business_cost'],
                false_approvals=r['false_approvals'],
                false_rejections=r['false_rejections'],
                training_time=r.get('training_time', 0),
                confusion_matrix=json.dumps(r['confusion_matrix']),
                is_active=(r['model_name'] == best_name),
            )
            db.session.add(metric)
        db.session.commit()
        app.logger.info("[DB] Model metrics loaded into database.")
    except Exception as e:
        app.logger.warning(f"[DB] Could not load metrics: {e}")


def _register_error_handlers(app):
    """Register custom error pages."""
    from flask import render_template

    @app.errorhandler(404)
    def not_found(e):
        return render_template('404.html'), 404

    @app.errorhandler(500)
    def server_error(e):
        return render_template('500.html'), 500


@login_manager.user_loader
def load_user(user_id):
    from app.models.models import User
    return User.query.get(int(user_id))
