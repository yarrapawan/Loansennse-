/**
 * LoanSense Form Validation
 * Whitelist validation and field limit checks for prediction form.
 */

const ALLOWED_GENDER = ['Male', 'Female'];
const ALLOWED_MARRIED = ['Yes', 'No'];
const ALLOWED_DEPENDENTS = ['0', '1', '2', '3+'];
const ALLOWED_EDUCATION = ['Graduate', 'Not Graduate'];
const ALLOWED_SELF_EMPLOYED = ['Yes', 'No'];
const ALLOWED_PROPERTY = ['Urban', 'Semiurban', 'Rural'];
const ALLOWED_CREDIT = ['0', '1'];

/**
 * Validate prediction form before submission.
 * Returns true if valid, false otherwise.
 */
function validatePredictForm(form) {
  const data = new FormData(form);
  const errors = [];

  // Whitelist checks
  const gender = data.get('gender');
  if (!ALLOWED_GENDER.includes(gender)) errors.push('Invalid gender selection.');

  const married = data.get('married');
  if (!ALLOWED_MARRIED.includes(married)) errors.push('Invalid marital status.');

  const deps = data.get('dependents');
  if (!ALLOWED_DEPENDENTS.includes(deps)) errors.push('Invalid dependents value.');

  const edu = data.get('education');
  if (!ALLOWED_EDUCATION.includes(edu)) errors.push('Invalid education value.');

  const se = data.get('self_employed');
  if (!ALLOWED_SELF_EMPLOYED.includes(se)) errors.push('Invalid self-employed value.');

  const prop = data.get('property_area');
  if (!ALLOWED_PROPERTY.includes(prop)) errors.push('Invalid property area.');

  const credit = data.get('credit_history');
  if (!ALLOWED_CREDIT.includes(credit)) errors.push('Invalid credit history.');

  // Numeric range checks
  const appIncome = parseFloat(data.get('applicant_income'));
  if (isNaN(appIncome) || appIncome < 0 || appIncome > 9999999) {
    errors.push('Applicant income must be between 0 and 9,999,999.');
  }

  const coIncome = parseFloat(data.get('coapplicant_income'));
  if (isNaN(coIncome) || coIncome < 0 || coIncome > 9999999) {
    errors.push('Co-applicant income must be between 0 and 9,999,999.');
  }

  const loanAmt = parseFloat(data.get('loan_amount'));
  if (isNaN(loanAmt) || loanAmt < 1 || loanAmt > 99999) {
    errors.push('Loan amount must be between 1 and 99,999 (in thousands).');
  }

  if (errors.length > 0) {
    showValidationErrors(errors);
    return false;
  }
  return true;
}

function showValidationErrors(errors) {
  // Remove existing error box
  document.getElementById('validationErrors')?.remove();

  const box = document.createElement('div');
  box.id = 'validationErrors';
  box.className = 'alert alert-danger mt-3';
  box.innerHTML = '<strong>Please fix the following:</strong><ul class="mb-0 mt-1">' +
    errors.map(e => `<li>${e}</li>`).join('') + '</ul>';

  const form = document.getElementById('predictForm');
  form?.insertAdjacentElement('beforebegin', box);
  box.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

// Attach to predict form
document.addEventListener('DOMContentLoaded', () => {
  const form = document.getElementById('predictForm');
  if (form) {
    form.addEventListener('submit', function (e) {
      if (!validatePredictForm(this)) {
        e.preventDefault();
        // Reset submit button
        const btn = document.getElementById('submitBtn');
        if (btn) btn.disabled = false;
        const txt = document.getElementById('submitText');
        if (txt) txt.textContent = 'Predict Loan Approval';
        const sp = document.getElementById('submitSpinner');
        if (sp) sp.classList.add('d-none');
      }
    });
  }
});
