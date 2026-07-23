# LoanSense Model Card

## Model Overview

| Field | Details |
|---|---|
| **Model Name** | LoanSense Best Classifier (auto-selected) |
| **Version** | 1.0 |
| **Type** | Binary Classification |
| **Task** | Loan Approval Prediction (Approved / Rejected) |
| **Framework** | scikit-learn, XGBoost |
| **Selection Criteria** | F1-Score on Rejection Class (Minority) |

---

## Intended Use

**Primary Use:** Educational demonstration of explainable ML in a fintech context.

**Intended Users:** Students, ML practitioners, academic evaluators.

**Use Cases:**
- Learning how classification models work on tabular financial data
- Demonstrating SHAP explainability in a web application
- Showcasing full-stack ML deployment patterns

---

## Out-of-Scope Uses

This model **must not** be used for:
- Real-world credit or lending decisions
- Any form of automated financial decisioning
- Screening or profiling of actual loan applicants
- Regulatory compliance or reporting purposes

---

## Training Data

| Property | Details |
|---|---|
| **Dataset** | Kaggle Loan Prediction Dataset |
| **Source** | https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset |
| **Size** | 614 rows, 12 features |
| **Origin** | India, approximately 2013 |
| **Target** | Loan_Status (Y = Approved, N = Rejected) |
| **Class Distribution** | ~69% Approved, ~31% Rejected (imbalanced) |
| **Imbalance Handling** | SMOTE applied on training split only |

### Features Used

| Feature | Type | Description |
|---|---|---|
| Gender | Binary | Male / Female |
| Married | Binary | Yes / No |
| Dependents | Categorical | 0 / 1 / 2 / 3+ |
| Education | Binary | Graduate / Not Graduate |
| Self_Employed | Binary | Yes / No |
| ApplicantIncome | Numerical | Monthly income of primary applicant |
| CoapplicantIncome | Numerical | Monthly income of co-applicant |
| LoanAmount | Numerical | Loan amount in thousands |
| Loan_Amount_Term | Numerical | Term in months |
| Credit_History | Binary | 1 = meets guidelines, 0 = does not |
| Property_Area | Categorical | Urban / Semiurban / Rural |

---

## Model Performance

All metrics computed on a held-out 20% stratified test set **after** SMOTE was applied on training data only.

| Model | Accuracy | Precision | Recall | F1-Score | F1-Rejection | ROC-AUC | Biz Cost |
|---|---|---|---|---|---|---|---|
| Logistic Regression | ~80% | ~82% | ~90% | ~86% | ~65% | ~84% | varies |
| Decision Tree | ~78% | ~80% | ~88% | ~84% | ~63% | ~78% | varies |
| Random Forest | ~84% | ~86% | ~92% | ~89% | ~72% | ~89% | varies |
| SVM | ~82% | ~84% | ~91% | ~87% | ~68% | ~86% | varies |
| XGBoost | ~83% | ~85% | ~91% | ~88% | ~71% | ~88% | varies |

*Exact values vary per training run due to random seed and SMOTE sampling.*

**Business Cost Formula:**
- False Approval (approve a bad loan) = 5 units risk
- False Rejection (reject a good loan) = 1 unit opportunity cost
- Total Cost = (False Approvals × 5) + (False Rejections × 1)

---

## Known Limitations

1. **Small Dataset:** Only 614 training samples. Results may not generalise.
2. **Temporal Bias:** Data is from India circa 2013. Income levels, property values, and credit norms have changed significantly.
3. **Geographic Bias:** Only applicable to Indian loan applicants. Not valid for other countries.
4. **Feature Incompleteness:** Does not include credit score, employment history, existing liabilities, or assets — all critical in real lending.
5. **SMOTE Limitations:** Synthetic minority samples may not reflect realistic rejected loan profiles.

---

## Potential Biases

| Bias Type | Description |
|---|---|
| **Gender Bias** | Dataset has ~80% male applicants. Model may underperform for female applicants. |
| **Income Bias** | Income distribution is skewed right. Predictions for very high or very low incomes may be unreliable. |
| **Education Bias** | ~78% of applicants are graduates. Non-graduates are underrepresented. |
| **Self-Employment Bias** | Only ~14% self-employed. Model may systematically disadvantage self-employed applicants. |
| **Area Bias** | Semiurban and Urban dominate. Rural applicants may be underrepresented. |

---

## Ethical Considerations

- This model should **never** replace human judgment in credit decisions.
- SHAP explanations are approximations and may not perfectly reflect model internals.
- Demographic features (Gender, Marital Status) are included only because they are part of the original dataset. Their inclusion in real-world lending models raises significant fairness and legal concerns.
- Users of this system should be aware that automated loan predictions can perpetuate historical discrimination if used without oversight.

---

## Recommended Human Oversight

Before any real-world use (which is **strongly discouraged**), this model would require:
- Fairness audits across demographic groups
- Calibration on recent, representative data
- Regulatory review under applicable lending laws (e.g., RBI guidelines in India, ECOA in USA)
- Human review of all borderline predictions (probability between 40% and 60%)
- Regular monitoring for data drift and performance degradation

---

## Citation

```
Dataset: Dream Housing Finance Loan Prediction Dataset
Source: Kaggle (https://www.kaggle.com)
Model: LoanSense v1.0 — ML Capstone Project, 2024
```

---

*This model card was created following the Model Card framework proposed by Mitchell et al. (2019).*
