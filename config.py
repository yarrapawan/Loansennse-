"""
LoanSense Configuration Module
Loads all environment variables and application settings.
"""
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    """Base configuration class."""
    SECRET_KEY = os.environ.get('SECRET_KEY', 'loansense-default-secret')
    JWT_SECRET_KEY = os.environ.get('JWT_SECRET_KEY', 'loansense-jwt-default')
    SQLALCHEMY_DATABASE_URI = os.environ.get('DATABASE_URL', 'sqlite:///loansense.db')
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    WTF_CSRF_ENABLED = True
    JWT_ACCESS_TOKEN_EXPIRES = 3600  # 1 hour
    RATELIMIT_DEFAULT = "200 per day;50 per hour"
    RATELIMIT_STORAGE_URL = "memory://"

    # Admin seed credentials
    ADMIN_USERNAME = os.environ.get('ADMIN_USERNAME', 'admin')
    ADMIN_EMAIL = os.environ.get('ADMIN_EMAIL', 'admin@loansense.com')
    ADMIN_PASSWORD = os.environ.get('ADMIN_PASSWORD', 'AdminPass123!')

    # ML model paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, 'ml', 'saved_models', 'best_model.pkl')
    SCALER_PATH = os.path.join(BASE_DIR, 'ml', 'saved_models', 'scaler.pkl')
    ENCODERS_PATH = os.path.join(BASE_DIR, 'ml', 'saved_models', 'encoders.pkl')
    PREPROCESSOR_PARAMS_PATH = os.path.join(BASE_DIR, 'ml', 'saved_models', 'preprocessor_params.pkl')
    DATA_PATH = os.path.join(BASE_DIR, 'data', 'loan_data.csv')
    SHAP_PLOT_PATH = os.path.join(BASE_DIR, 'app', 'static', 'plots', 'shap_summary.png')

class DevelopmentConfig(Config):
    DEBUG = True

class ProductionConfig(Config):
    DEBUG = False
    WTF_CSRF_ENABLED = True

config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'default': DevelopmentConfig
}
