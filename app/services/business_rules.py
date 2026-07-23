"""
LoanSense Business Rules Engine
Applies real-world banking rules BEFORE the ML model prediction.
These rules override ML when fundamental financial logic fails.

Rules based on:
- RBI guidelines for retail lending
- Standard Indian bank loan eligibility criteria
- FOIR (Fixed Obligation to Income Ratio) norms
"""


def apply_business_rules(form_data, raw_dict):
    """
    Apply real banking business rules to the loan application.

    Returns:
        result (str): 'Approved', 'Rejected', or None (let ML decide)
        reasons (list): human-readable rejection/approval reasons
        warnings (list): advisory warnings even if approved
        score_adjustment (float): -ve to reduce ML prob, +ve to increase
    """
    reasons  = []
    warnings = []
    score_adjustment = 0.0

    applicant_income  = float(form_data.get('applicant_income', 0) or 0)
    co_income        = float(form_data.get('coapplicant_income', 0) or 0)
    total_income     = applicant_income + co_income
    loan_amount_k    = float(form_data.get('loan_amount', 0) or 0)
    loan_amount_rs   = loan_amount_k * 1000
    loan_term        = float(form_data.get('loan_term', 360) or 360)
    credit_history   = str(form_data.get('credit_history', '1'))
    emp_status       = form_data.get('employment_status', '')
    existing_emi     = float(form_data.get('existing_loan_emi', 0) or 0)
    dob              = form_data.get('date_of_birth', '')

    # ── Rule 1: Minimum Income Check ───────────────────────────
    MIN_INCOME = 15000  # Rs 15,000/month minimum for any loan
    if total_income < MIN_INCOME and total_income > 0:
        reasons.append(
            f"Total household income (Rs {total_income:,.0f}/month) is below the "
            f"minimum required income of Rs {MIN_INCOME:,}/month for loan eligibility."
        )
        score_adjustment -= 0.4

    if total_income == 0:
        reasons.append(
            "No income declared by applicant or co-applicant. "
            "Income proof is mandatory for loan approval."
        )
        return 'Rejected', reasons, warnings, -1.0

    # ── Rule 2: EMI Affordability (FOIR Check) ─────────────────
    if loan_amount_rs > 0 and loan_term > 0:
        R = 8.5 / 12 / 100  # assumed 8.5% annual rate
        monthly_emi = loan_amount_rs * R * (1+R)**loan_term / ((1+R)**loan_term - 1)
        total_obligations = monthly_emi + existing_emi
        foir = (total_obligations / total_income * 100) if total_income > 0 else 999

        if foir > 65:
            reasons.append(
                f"EMI affordability check failed. Your estimated monthly EMI would be "
                f"Rs {monthly_emi:,.0f}, which combined with existing EMIs of "
                f"Rs {existing_emi:,.0f} gives a FOIR of {foir:.1f}%. "
                f"Banks require FOIR below 50-55%. Your total income is Rs {total_income:,.0f}/month."
            )
            score_adjustment -= 0.5
        elif foir > 50:
            warnings.append(
                f"High FOIR of {foir:.1f}%. Estimated EMI of Rs {monthly_emi:,.0f}/month "
                f"is high relative to your income. Approval will depend on credit history and assets."
            )
            score_adjustment -= 0.2
        else:
            score_adjustment += 0.1  # Good FOIR

    # ── Rule 3: Employment Status Penalties ────────────────────
    HIGH_RISK_EMP = {
        'unemployed': (
            'Rejected',
            "Applicant is currently unemployed. Most banks require active employment "
            "or business income. A strong co-applicant with income may be considered.",
            -0.6
        ),
        'homemaker': (
            None,
            "Homemaker applicants require a co-applicant with verifiable income. "
            "Approval depends entirely on co-applicant income and credit history.",
            -0.3
        ),
        'student': (
            None,
            "Student applicants are only eligible for education loans. "
            "Co-applicant (parent/guardian) income and credit history will determine eligibility.",
            -0.2
        ),
    }

    if emp_status in HIGH_RISK_EMP:
        forced_result, emp_reason, adj = HIGH_RISK_EMP[emp_status]
        score_adjustment += adj
        if emp_status == 'unemployed' and co_income < MIN_INCOME:
            reasons.append(emp_reason)
            return 'Rejected', reasons, warnings, score_adjustment
        else:
            warnings.append(emp_reason)

    # ── Rule 4: Credit History Hard Rule ───────────────────────
    if credit_history == '0':
        reasons.append(
            "Poor credit history is a major negative factor. "
            "Banks typically reject applicants with defaults, settlements, or "
            "consistent late payments. Improving credit score before reapplying is advised."
        )
        score_adjustment -= 0.35
        if total_income < 25000:
            return 'Rejected', reasons, warnings, score_adjustment

    # ── Rule 5: Loan Amount vs Income Ratio ────────────────────
    if total_income > 0 and loan_amount_rs > 0:
        loan_to_income = loan_amount_rs / (total_income * 12)  # annual
        if loan_to_income > 10:
            reasons.append(
                f"Loan amount (Rs {loan_amount_rs:,.0f}) is {loan_to_income:.1f}x your "
                f"annual income (Rs {total_income*12:,.0f}). Banks typically allow up to "
                f"5-7x annual income. Consider applying for a lower loan amount."
            )
            score_adjustment -= 0.3
        elif loan_to_income > 6:
            warnings.append(
                f"Loan amount is {loan_to_income:.1f}x your annual income. "
                f"This is on the higher side. Strong credit history required."
            )
            score_adjustment -= 0.1

    # ── Rule 6: Age Check from DOB ─────────────────────────────
    if dob:
        try:
            from datetime import date
            birth = date.fromisoformat(dob)
            today = date.today()
            age = (today - birth).days // 365
            if age < 21:
                warnings.append(
                    f"Applicant age is {age} years. Most banks prefer applicants "
                    f"above 21 years. Minimum is 18 years."
                )
                score_adjustment -= 0.1
            elif age > 60:
                warnings.append(
                    f"Applicant age is {age} years. For long-tenure loans, banks "
                    f"prefer applicants under 60. Loan tenure may be restricted."
                )
                score_adjustment -= 0.1
        except:
            pass

    # ── Rule 7: Minimum Loan Amount ────────────────────────────
    if loan_amount_rs > 0 and loan_amount_rs < 10000:
        warnings.append(
            "Loan amount is very small. Personal loans below Rs 10,000 "
            "are rarely processed by banks due to administrative costs."
        )

    # ── Rule 8: Stable Employment Boost ───────────────────────
    stable_jobs = ['salaried','government','professional']
    if emp_status in stable_jobs and credit_history == '1':
        if not reasons:  # no rejection reasons
            score_adjustment += 0.25  # boost for stable employment + good credit
            warnings.append(
                f"Stable employment ({emp_status}) with good credit history — "
                f"positive factors noted."
            ) if not warnings else None

    return None, reasons, warnings, score_adjustment


def compute_foir_details(form_data):
    """Return EMI and FOIR details for display in result page."""
    try:
        income    = float(form_data.get('applicant_income', 0) or 0)
        co_income = float(form_data.get('coapplicant_income', 0) or 0)
        total     = income + co_income
        loan_k    = float(form_data.get('loan_amount', 0) or 0)
        loan_rs   = loan_k * 1000
        term      = float(form_data.get('loan_term', 360) or 360)
        exist_emi = float(form_data.get('existing_loan_emi', 0) or 0)

        R   = 8.5 / 12 / 100
        emi = loan_rs * R * (1+R)**term / ((1+R)**term - 1) if loan_rs > 0 and term > 0 else 0
        foir = ((emi + exist_emi) / total * 100) if total > 0 else 0

        return {
            'monthly_emi':    round(emi),
            'total_income':   round(total),
            'existing_emi':   round(exist_emi),
            'foir':           round(foir, 1),
            'foir_status':    'Good' if foir <= 40 else 'Acceptable' if foir <= 55 else 'High' if foir <= 65 else 'Critical',
            'foir_color':     'success' if foir <= 40 else 'warning' if foir <= 55 else 'danger',
        }
    except:
        return {}
