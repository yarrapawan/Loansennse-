"""
LoanSense Prediction Routes
Full loan application with business rules + ML hybrid decision engine.
Business rules override ML when fundamental financial logic fails.
"""
import json
import numpy as np
import pandas as pd
from datetime import datetime
from flask import (Blueprint, render_template, request, redirect,
                   url_for, flash, send_file)
from flask_login import login_required, current_user
from app import db, model_state, limiter
from app.models.models import Prediction, AuditLog
from app.services.drift_monitor import check_drift
from app.services.shap_explainer import explain_prediction
from app.services.report_generator import generate_pdf_report
from app.services.business_rules import apply_business_rules, compute_foir_details
import io

prediction_bp = Blueprint('prediction', __name__)

GENDER_MAP    = {'Male': 1, 'Female': 0, 'Other': 0}
MARRIED_MAP   = {'Yes': 1, 'No': 0}
EDUCATION_MAP = {'Graduate': 0, 'Not Graduate': 1}
SELF_EMP_MAP  = {'Yes': 1, 'No': 0}


def get_risk_level(probability):
    if probability >= 0.75: return 'Low'
    elif probability >= 0.50: return 'Medium'
    else: return 'High'


def format_inr(amount):
    try:
        amt = int(float(amount))
        if amt >= 10000000: return f"Rs. {amt/10000000:.2f} Cr"
        elif amt >= 100000: return f"Rs. {amt/100000:.1f} L"
        elif amt > 0: return f"Rs. {amt:,}"
        else: return "Rs. 0"
    except: return str(amount)


def preprocess_input(form_data, feature_names):
    scaler         = model_state['scaler']
    params         = model_state['preprocessor_params']
    numerical_cols = params.get('numerical_cols', [])

    raw = {
        'Gender':            GENDER_MAP.get(form_data.get('gender', 'Male'), 1),
        'Married':           MARRIED_MAP.get(form_data.get('married', 'No'), 0),
        'Education':         EDUCATION_MAP.get(form_data.get('education', 'Graduate'), 0),
        'Self_Employed':     SELF_EMP_MAP.get(form_data.get('self_employed', 'No'), 0),
        'ApplicantIncome':   float(form_data.get('applicant_income', 0) or 0),
        'CoapplicantIncome': float(form_data.get('coapplicant_income', 0) or 0),
        'LoanAmount':        float(form_data.get('loan_amount', 0) or 0),
        'Loan_Amount_Term':  float(form_data.get('loan_term', 360) or 360),
        'Credit_History':    float(form_data.get('credit_history', 1) or 0),
    }

    dependents = form_data.get('dependents', '0')
    for d in ['0', '1', '2', '3+']:
        raw[f'Dependents_{d}'] = 1 if dependents == d else 0

    area = form_data.get('property_area', 'Urban')
    for a in ['Urban', 'Semiurban', 'Rural']:
        raw[f'Property_Area_{a}'] = 1 if area == a else 0

    row = pd.DataFrame([{f: raw.get(f, 0) for f in feature_names}])
    num_cols = [c for c in numerical_cols if c in row.columns]
    if num_cols:
        row[num_cols] = scaler.transform(row[num_cols])

    return row.iloc[0].values, raw


@prediction_bp.route('/predict', methods=['GET', 'POST'])
@login_required
@limiter.limit("30 per minute")
def predict():
    if not model_state['loaded']:
        flash('Model not trained. Run python ml/train.py first.', 'warning')
        return render_template('predict.html', model_not_ready=True, now=datetime.now())

    if request.method == 'GET':
        return render_template('predict.html', model_not_ready=False, now=datetime.now())

    form       = request.form
    features   = model_state['feature_names']
    model      = model_state['model']
    model_name = model_state['model_name']
    explainer  = model_state.get('shap_explainer')
    params     = model_state['preprocessor_params']

    # ── Step 1: Business Rules ──────────────────────────────────
    forced_result, rule_reasons, rule_warnings, score_adj = apply_business_rules(form, {})
    foir_info = compute_foir_details(form)

    # ── Step 2: ML Prediction ───────────────────────────────────
    input_array, raw_dict = preprocess_input(form, features)
    input_df = pd.DataFrame([dict(zip(features, input_array))])
    ml_prob  = float(model.predict_proba(input_df)[0][1])

    # ── Step 3: Combine Business Rules + ML ────────────────────
    # Clamp adjusted probability between 0.01 and 0.99
    adjusted_prob = max(0.01, min(0.99, ml_prob + score_adj))

    if forced_result == 'Rejected':
        # Hard rejection by business rules
        final_prob   = min(adjusted_prob, 0.25)
        final_result = 'Rejected'
    elif forced_result == 'Approved':
        final_prob   = max(adjusted_prob, 0.75)
        final_result = 'Approved'
    else:
        # ML decides with adjustment applied
        final_prob   = adjusted_prob
        final_result = 'Approved' if final_prob >= 0.5 else 'Rejected'

    risk = get_risk_level(final_prob)

    # ── Step 4: Drift Check ─────────────────────────────────────
    has_drift, drift_features = check_drift(raw_dict, params)

    # ── Step 5: SHAP Explanation ────────────────────────────────
    chart_b64, explanation, top_features, shap_dict = None, '', [], {}
    if explainer:
        chart_b64, explanation, top_features, shap_dict = explain_prediction(
            input_array, explainer, features, model_name
        )

    # ── Step 6: Build Display Summary ──────────────────────────
    emp_label_map = {
        'salaried':'Salaried (Private/MNC)', 'government':'Government Employee',
        'self_employed':'Self Employed', 'business':'Business Owner',
        'professional':'Professional (Doctor/CA/Lawyer)',
        'retired':'Retired', 'homemaker':'Homemaker',
        'student':'Student', 'agriculture':'Agriculture/Farmer',
        'unemployed':'Unemployed',
    }
    emp_status = form.get('employment_status', '')

    display_inputs = {
        'Full Name':            form.get('full_name',''),
        'PAN Number':           (form.get('pan_number','').upper()[:5] + 'XXXXX') if form.get('pan_number') else 'Not provided',
        'Aadhaar':              'XXXX XXXX ' + (form.get('aadhaar_number','').replace(' ','')[-4:] or 'XXXX'),
        'Date of Birth':        form.get('date_of_birth',''),
        'Gender':               form.get('gender',''),
        'Marital Status':       'Married' if form.get('married')=='Yes' else 'Unmarried',
        'Dependents':           form.get('dependents',''),
        'Mobile':               '+91 ' + form.get('mobile_number',''),
        'City / State':         f"{form.get('city','')}, {form.get('state','')}",
        'PIN Code':             form.get('pin_code',''),
        'Residence Type':       form.get('residence_type',''),
        'Property Area':        form.get('property_area',''),
        'Employment Status':    emp_label_map.get(emp_status, emp_status.title()),
        'Company / Organisation': form.get('company_name','—') or '—',
        'Designation':          form.get('designation','—') or '—',
        'Education':            form.get('education',''),
        'Monthly Gross Income': format_inr(form.get('applicant_income',0)),
        'Co-applicant Income':  format_inr(form.get('coapplicant_income',0)),
        'Existing EMIs':        format_inr(form.get('existing_loan_emi',0)),
        'Credit History':       'Good ✓' if form.get('credit_history')=='1' else 'Poor ✗',
        'Loan Type':            form.get('loan_type',''),
        'Loan Purpose':         form.get('loan_purpose',''),
        'Loan Amount':          format_inr(float(form.get('loan_amount',0) or 0)*1000),
        'Loan Tenure':          f"{form.get('loan_term','')} months",
        'Estimated Monthly EMI': f"Rs. {foir_info.get('monthly_emi',0):,}",
    }

    # ── Step 7: Save to DB ──────────────────────────────────────
    pred = Prediction(
        user_id=current_user.id,
        input_features=json.dumps(display_inputs),
        prediction_result=final_result,
        probability=round(final_prob, 4),
        risk_level=risk,
        shap_values=json.dumps(shap_dict),
        model_used=f"{model_name} + Rules",
        drift_warning=has_drift,
    )
    log = AuditLog(
        user_id=current_user.id,
        action=f"Loan Application: {final_result} ({final_prob*100:.1f}%) | "
               f"{emp_label_map.get(emp_status,'?')} | Income: {format_inr(form.get('applicant_income',0))} | "
               f"Loan: {format_inr(float(form.get('loan_amount',0) or 0)*1000)} | "
               f"FOIR: {foir_info.get('foir',0)}%",
        ip_address=request.remote_addr
    )
    db.session.add(pred)
    db.session.add(log)
    db.session.commit()

    return render_template('result.html',
        result=final_result,
        ml_result='Approved' if ml_prob >= 0.5 else 'Rejected',
        ml_prob=round(ml_prob*100,1),
        probability=round(final_prob*100, 1),
        risk_level=risk,
        explanation=explanation,
        chart_b64=chart_b64,
        top_features=top_features,
        display_inputs=display_inputs,
        model_name=model_name,
        has_drift=has_drift,
        drift_features=drift_features,
        prediction_id=pred.id,
        rule_reasons=rule_reasons,
        rule_warnings=rule_warnings,
        foir_info=foir_info,
        applicant_name=form.get('full_name', current_user.username),
        loan_type=form.get('loan_type',''),
        loan_amount=format_inr(float(form.get('loan_amount',0) or 0)*1000),
        score_adj=round(score_adj, 3),
    )


@prediction_bp.route('/download-report/<int:pred_id>')
@login_required
def download_report(pred_id):
    pred = Prediction.query.get_or_404(pred_id)
    if pred.user_id != current_user.id and current_user.role != 'admin':
        flash('Access denied.', 'danger')
        return redirect(url_for('prediction.predict'))

    inputs   = json.loads(pred.input_features)
    shap_raw = json.loads(pred.shap_values) if pred.shap_values else {}

    chart_b64 = None
    if shap_raw and model_state['loaded']:
        fn   = model_state['feature_names']
        vals = sorted([(f, shap_raw.get(f,0)) for f in fn], key=lambda x: abs(x[1]), reverse=True)
        from app.services.shap_explainer import _generate_shap_chart
        chart_b64 = _generate_shap_chart(vals[:3], fn)

    prob_val = pred.probability if pred.probability <= 1 else pred.probability/100

    pdf_bytes = generate_pdf_report({
        'inputs': inputs, 'result': pred.prediction_result,
        'probability': prob_val, 'risk_level': pred.risk_level,
        'explanation': f"Application submitted on {pred.created_at.strftime('%d %b %Y')}.",
        'model_name': pred.model_used, 'shap_chart_b64': chart_b64,
        'username': current_user.username,
    })

    return send_file(io.BytesIO(pdf_bytes), mimetype='application/pdf',
                     as_attachment=True,
                     download_name=f'loansense_report_{pred_id}.pdf')


@prediction_bp.route('/history')
@login_required
def history():
    page  = request.args.get('page', 1, type=int)
    preds = Prediction.query.filter_by(user_id=current_user.id)\
                            .order_by(Prediction.created_at.desc())\
                            .paginate(page=page, per_page=10)
    return render_template('history.html', predictions=preds)
