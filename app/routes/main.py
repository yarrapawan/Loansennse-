"""
LoanSense Main Routes
Handles home, about, contact, performance, analytics, api_docs pages.
"""
from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import current_user
from app import db
from app.models.models import AuditLog, Prediction, User

main_bp = Blueprint('main', __name__)


@main_bp.route('/')
def home():
    """Homepage with statistics."""
    total_predictions = Prediction.query.count()
    total_users = User.query.count()
    approved = Prediction.query.filter_by(prediction_result='Approved').count()
    approval_rate = round((approved / total_predictions * 100), 1) if total_predictions > 0 else 0
    return render_template('home.html',
                           total_predictions=total_predictions,
                           total_users=total_users,
                           approval_rate=approval_rate)


@main_bp.route('/about')
def about():
    return render_template('about.html')


@main_bp.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()[:100]
        email = request.form.get('email', '').strip()[:120]
        message = request.form.get('message', '').strip()[:500]

        if not name or not email or not message:
            flash('All fields are required.', 'danger')
            return render_template('contact.html')

        user_id = current_user.id if current_user.is_authenticated else None
        log = AuditLog(
            user_id=user_id,
            action=f"Contact Form: {name} ({email}) - {message[:80]}",
            ip_address=request.remote_addr
        )
        db.session.add(log)
        db.session.commit()
        flash('Your message has been sent successfully!', 'success')
        return redirect(url_for('main.contact'))

    return render_template('contact.html')


@main_bp.route('/performance')
def performance():
    """Model performance comparison page."""
    return render_template('performance.html')


@main_bp.route('/dashboard')
def analytics():
    """Analytics dashboard page."""
    return render_template('dashboard.html')


@main_bp.route('/api/public-metrics')
def public_metrics():
    """Public model metrics endpoint (no auth required)."""
    from app.models.models import ModelMetric
    metrics = ModelMetric.query.order_by(ModelMetric.trained_at.desc()).all()
    data = [{
        'model_name': m.model_name,
        'accuracy': m.accuracy, 'precision': m.precision,
        'recall': m.recall, 'f1_score': m.f1_score,
        'f1_rejection': m.f1_rejection, 'roc_auc': m.roc_auc,
        'business_cost': m.business_cost,
        'false_approvals': m.false_approvals,
        'false_rejections': m.false_rejections,
        'training_time': m.training_time, 'is_active': m.is_active,
        'trained_at': m.trained_at.strftime('%Y-%m-%d %H:%M') if m.trained_at else None,
    } for m in metrics]
    from flask import jsonify
    return jsonify({'models': data, 'count': len(data)}), 200


@main_bp.route('/apidocs')
def api_docs():
    """API documentation page."""
    return render_template('api_docs.html')


@main_bp.route('/api/metrics')
def public_metrics_alias():
    """Alias — public metrics without JWT."""
    return public_metrics()
    """API documentation page."""
    return render_template('api_docs.html')
