"""
LoanSense Database Models
SQLAlchemy ORM models for all database tables.
"""
from datetime import datetime
from flask_login import UserMixin
from app import db


class User(UserMixin, db.Model):
    """User accounts table with full KYC details."""
    __tablename__ = 'users'

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), default='user')

    # Personal KYC Details
    full_name = db.Column(db.String(150))
    pan_number = db.Column(db.String(10), unique=True)       # ABCDE1234F format
    aadhaar_number = db.Column(db.String(12))                 # 12-digit masked
    date_of_birth = db.Column(db.Date)
    gender = db.Column(db.String(10))
    marital_status = db.Column(db.String(20))
    nationality = db.Column(db.String(50), default='Indian')
    father_spouse_name = db.Column(db.String(150))
    mobile_number = db.Column(db.String(15))

    # Address Details
    current_address = db.Column(db.String(300))
    city = db.Column(db.String(100))
    state = db.Column(db.String(100))
    pin_code = db.Column(db.String(10))
    years_at_address = db.Column(db.Integer)
    residence_type = db.Column(db.String(30))   # Own/Rented/Family

    # Employment Details
    employment_type = db.Column(db.String(30))   # Salaried/Self-Employed/Business
    company_name = db.Column(db.String(200))
    designation = db.Column(db.String(100))
    years_employed = db.Column(db.Float)
    office_address = db.Column(db.String(300))

    # Income Details
    monthly_gross_income = db.Column(db.Float)
    monthly_net_income = db.Column(db.Float)
    annual_income_itr = db.Column(db.Float)
    other_income = db.Column(db.Float, default=0)

    # Financial Profile
    existing_loan_emi = db.Column(db.Float, default=0)
    existing_assets = db.Column(db.String(300))

    # Account Meta
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_login = db.Column(db.DateTime)
    is_active = db.Column(db.Boolean, default=True)
    profile_complete = db.Column(db.Boolean, default=False)

    predictions = db.relationship('Prediction', backref='user', lazy=True)
    audit_logs = db.relationship('AuditLog', backref='user', lazy=True)

    def __repr__(self):
        return f'<User {self.username}>'


class Prediction(db.Model):
    """Prediction history table."""
    __tablename__ = 'predictions'

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    input_features = db.Column(db.Text, nullable=False)   # JSON string
    prediction_result = db.Column(db.String(20))           # 'Approved' or 'Rejected'
    probability = db.Column(db.Float)
    risk_level = db.Column(db.String(20))                  # 'Low', 'Medium', 'High'
    shap_values = db.Column(db.Text)                       # JSON string
    model_used = db.Column(db.String(100))
    drift_warning = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f'<Prediction {self.id} {self.prediction_result}>'


class ModelMetric(db.Model):
    """Model performance metrics table."""
    __tablename__ = 'model_metrics'

    id = db.Column(db.Integer, primary_key=True)
    model_name = db.Column(db.String(100), nullable=False)
    accuracy = db.Column(db.Float)
    precision = db.Column(db.Float)
    recall = db.Column(db.Float)
    f1_score = db.Column(db.Float)
    f1_rejection = db.Column(db.Float)
    roc_auc = db.Column(db.Float)
    business_cost = db.Column(db.Integer)
    false_approvals = db.Column(db.Integer)
    false_rejections = db.Column(db.Integer)
    training_time = db.Column(db.Float)
    confusion_matrix = db.Column(db.Text)  # JSON string
    trained_at = db.Column(db.DateTime, default=datetime.utcnow)
    is_active = db.Column(db.Boolean, default=False)

    def __repr__(self):
        return f'<ModelMetric {self.model_name} active={self.is_active}>'


class AuditLog(db.Model):
    """Audit log table for all user actions."""
    __tablename__ = 'audit_logs'

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True)
    action = db.Column(db.String(255), nullable=False)
    ip_address = db.Column(db.String(50))
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f'<AuditLog {self.action}>'
