"""
LoanSense Admin Routes
User management, prediction logs, CSV export, model retraining.
"""
import os
import json
import csv
import io
import threading
from datetime import datetime
from flask import (Blueprint, render_template, request, redirect,
                   url_for, flash, send_file, jsonify, current_app)
from flask_login import login_required, current_user
from app import db, model_state, retrain_status
from app.models.models import User, Prediction, ModelMetric, AuditLog

admin_bp = Blueprint('admin', __name__, url_prefix='/admin')


def admin_required(f):
    """Decorator: restrict to admin users only."""
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if not current_user.is_authenticated or current_user.role != 'admin':
            flash('Admin access required.', 'danger')
            return redirect(url_for('main.home'))
        return f(*args, **kwargs)
    return decorated


@admin_bp.route('/')
@login_required
@admin_required
def dashboard():
    """Admin panel main page."""
    users = User.query.order_by(User.created_at.desc()).all()
    total_predictions = Prediction.query.count()
    total_users = User.query.count()
    active_model = ModelMetric.query.filter_by(is_active=True).first()
    recent_logs = AuditLog.query.order_by(AuditLog.timestamp.desc()).limit(20).all()

    # Prediction stats
    approved = Prediction.query.filter_by(prediction_result='Approved').count()
    rejected = Prediction.query.filter_by(prediction_result='Rejected').count()

    return render_template('admin.html',
                           users=users,
                           total_predictions=total_predictions,
                           total_users=total_users,
                           active_model=active_model,
                           recent_logs=recent_logs,
                           approved=approved,
                           rejected=rejected)


@admin_bp.route('/users/toggle/<int:user_id>', methods=['POST'])
@login_required
@admin_required
def toggle_user(user_id):
    """Activate or deactivate a user account."""
    user = User.query.get_or_404(user_id)
    if user.role == 'admin':
        flash('Cannot deactivate admin accounts.', 'warning')
        return redirect(url_for('admin.dashboard'))

    user.is_active = not user.is_active
    log = AuditLog(
        user_id=current_user.id,
        action=f"{'Activated' if user.is_active else 'Deactivated'} user: {user.username}",
        ip_address=request.remote_addr
    )
    db.session.add(log)
    db.session.commit()
    flash(f"User {user.username} {'activated' if user.is_active else 'deactivated'}.", 'success')
    return redirect(url_for('admin.dashboard'))


@admin_bp.route('/predictions')
@login_required
@admin_required
def predictions():
    """View all prediction logs with filtering."""
    page = request.args.get('page', 1, type=int)
    result_filter = request.args.get('result', '')
    risk_filter = request.args.get('risk', '')
    date_from = request.args.get('date_from', '')
    date_to = request.args.get('date_to', '')

    query = Prediction.query

    if result_filter:
        query = query.filter_by(prediction_result=result_filter)
    if risk_filter:
        query = query.filter_by(risk_level=risk_filter)
    if date_from:
        try:
            query = query.filter(Prediction.created_at >= datetime.strptime(date_from, '%Y-%m-%d'))
        except ValueError:
            pass
    if date_to:
        try:
            query = query.filter(Prediction.created_at <= datetime.strptime(date_to, '%Y-%m-%d'))
        except ValueError:
            pass

    preds = query.order_by(Prediction.created_at.desc()).paginate(page=page, per_page=20)
    return render_template('predictions_log.html', predictions=preds,
                           result_filter=result_filter, risk_filter=risk_filter)


@admin_bp.route('/export-csv')
@login_required
@admin_required
def export_csv():
    """Export all predictions to CSV."""
    predictions = Prediction.query.order_by(Prediction.created_at.desc()).all()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['ID', 'User ID', 'Result', 'Probability', 'Risk Level',
                     'Model', 'Drift Warning', 'Created At'])
    for p in predictions:
        writer.writerow([p.id, p.user_id, p.prediction_result,
                         f"{p.probability*100:.1f}%", p.risk_level,
                         p.model_used, p.drift_warning,
                         p.created_at.strftime('%Y-%m-%d %H:%M')])

    log = AuditLog(user_id=current_user.id, action='Exported predictions CSV',
                   ip_address=request.remote_addr)
    db.session.add(log)
    db.session.commit()

    output.seek(0)
    return send_file(io.BytesIO(output.getvalue().encode()),
                     mimetype='text/csv', as_attachment=True,
                     download_name=f'predictions_{datetime.now().strftime("%Y%m%d")}.csv')


@admin_bp.route('/retrain', methods=['POST'])
@login_required
@admin_required
def retrain():
    """Trigger model retraining from uploaded CSV."""
    global retrain_status

    if retrain_status['running']:
        flash('Retraining already in progress.', 'warning')
        return redirect(url_for('admin.dashboard'))

    file = request.files.get('dataset')
    if not file or not file.filename.endswith('.csv'):
        flash('Please upload a valid CSV file.', 'danger')
        return redirect(url_for('admin.dashboard'))

    # Save uploaded file
    upload_path = os.path.join(current_app.config['BASE_DIR'], 'data', 'uploaded_data.csv')
    file.save(upload_path)

    log = AuditLog(user_id=current_user.id, action='Started model retraining',
                   ip_address=request.remote_addr)
    db.session.add(log)
    db.session.commit()

    # Run retraining in background thread
    app = current_app._get_current_object()
    thread = threading.Thread(target=_run_retrain_background, args=(app, upload_path))
    thread.daemon = True
    thread.start()

    flash('Retraining started! Monitor progress below.', 'info')
    return redirect(url_for('admin.dashboard'))


def _run_retrain_background(app, data_path):
    """Background thread function for model retraining."""
    global retrain_status, model_state

    with app.app_context():
        retrain_status.update({'running': True, 'progress': 0, 'error': None, 'stage': 'Starting'})

        try:
            import sys
            sys.path.insert(0, app.config['BASE_DIR'])
            from ml.train import run_training
            from app import _load_model, _cache_shap_explainer

            retrain_status.update({'stage': 'Preprocessing', 'progress': 20})
            import time; time.sleep(0.5)

            retrain_status.update({'stage': 'Hyperparameter Tuning', 'progress': 40})
            all_results, best_name = run_training(data_path)

            retrain_status.update({'stage': 'Saving Metrics', 'progress': 80})

            # Update DB metrics
            ModelMetric.query.update({'is_active': False})
            db.session.commit()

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

            # Reload model in app
            _load_model(app)

            retrain_status.update({
                'running': False, 'progress': 100,
                'stage': 'Completed',
                'message': f'Best model: {best_name}'
            })

        except Exception as e:
            retrain_status.update({
                'running': False, 'progress': 0,
                'stage': 'Failed', 'error': str(e)
            })


@admin_bp.route('/retrain/status')
@login_required
@admin_required
def retrain_status_endpoint():
    """Polling endpoint for live retraining progress."""
    return jsonify(retrain_status)


@admin_bp.route('/audit-logs')
@login_required
@admin_required
def audit_logs():
    """View all audit logs."""
    page = request.args.get('page', 1, type=int)
    logs = AuditLog.query.order_by(AuditLog.timestamp.desc()).paginate(page=page, per_page=30)
    return render_template('audit_logs.html', logs=logs)
