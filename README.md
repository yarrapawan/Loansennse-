# LoanSense 🏦

**An Explainable ML-Powered Loan Risk Assessment System with Full-Stack Deployment**

> ⚠️ **Disclaimer:** This project is for educational and demonstration purposes only. It does not constitute financial advice and must not be used for real credit decisions.

---

## 📸 Screenshots

| Home | Prediction | Result | Admin |
|---|---|---|---|
| *(screenshot)* | *(screenshot)* | *(screenshot)* | *(screenshot)* |

---

## 🚀 Features

- **5 ML Models** — Logistic Regression, Decision Tree, Random Forest, SVM, XGBoost
- **Hyperparameter Tuning** — RandomizedSearchCV with 5-fold stratified cross-validation
- **SMOTE** — Handles class imbalance on training data
- **SHAP Explainability** — Every prediction explained with top contributing factors
- **Business Cost Matrix** — Models evaluated on financial risk impact, not just accuracy
- **Data Drift Detection** — Z-score monitoring flags unusual inputs
- **PDF Reports** — Downloadable prediction reports with SHAP charts
- **JWT API** — REST API with token-based authentication
- **Admin Panel** — User management, CSV export, live model retraining
- **Dark Mode** — Persistent theme toggle
- **Mobile Responsive** — Tested at 375px viewport

---

## 📁 Project Structure

```
loansense/
├── ml/
│   ├── preprocess.py         # Data cleaning, encoding, SMOTE
│   ├── train.py              # Model training, tuning, selection
│   ├── evaluate.py           # Metrics and business cost
│   └── saved_models/         # Trained model artifacts (auto-generated)
├── app/
│   ├── __init__.py           # Flask app factory
│   ├── models/models.py      # SQLAlchemy DB models
│   ├── routes/
│   │   ├── auth.py           # Login, register, logout
│   │   ├── prediction.py     # Prediction form and results
│   │   ├── admin.py          # Admin panel and retraining
│   │   ├── api.py            # JWT-protected REST API
│   │   └── main.py           # Home, about, contact
│   ├── services/
│   │   ├── drift_monitor.py  # Z-score drift detection
│   │   ├── shap_explainer.py # SHAP explanation generation
│   │   └── report_generator.py # PDF report generation
│   ├── static/
│   │   ├── css/styles.css    # Custom styles with dark mode
│   │   └── js/               # darkmode, validation, api, charts
│   └── templates/            # 14 Jinja2 HTML templates
├── data/loan_data.csv        # Training dataset
├── config.py                 # Configuration and env vars
├── run.py                    # App entry point
├── requirements.txt          # Pinned dependencies
├── Procfile                  # Deployment entry point
├── .env.example              # Environment variables template
├── model_card.md             # Model documentation
└── README.md
```

---

## ⚙️ Local Setup

### Prerequisites
- Python 3.9+
- pip

### Step 1 — Clone and Navigate
```bash
git clone https://github.com/your-username/loansense.git
cd loansense
```

### Step 2 — Create Virtual Environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Configure Environment Variables
```bash
cp .env.example .env
# Edit .env with your values
```

### Step 5 — Download Dataset
Download the Kaggle Loan Prediction Dataset and place it at:
```
data/loan_data.csv
```
Link: https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset

### Step 6 — Train the Models
```bash
python ml/train.py
```
This will:
- Preprocess data and apply SMOTE
- Train all 5 classifiers with hyperparameter tuning
- Select best model by F1-Rejection score
- Save model artifacts to `ml/saved_models/`
- Generate SHAP summary plot

### Step 7 — Run the Application
```bash
python run.py
```

Open your browser at: **http://localhost:5000**

### Default Admin Login
```
Email:    admin@loansense.com
Password: AdminPass123!
```

---

## 🌍 Environment Variables

| Variable | Description | Default |
|---|---|---|
| `SECRET_KEY` | Flask session secret | *(required)* |
| `JWT_SECRET_KEY` | JWT signing key | *(required)* |
| `DATABASE_URL` | SQLite DB path | `sqlite:///loansense.db` |
| `FLASK_ENV` | `development` or `production` | `development` |
| `DEBUG` | Enable debug mode | `True` |
| `ADMIN_USERNAME` | Default admin username | `admin` |
| `ADMIN_EMAIL` | Default admin email | `admin@loansense.com` |
| `ADMIN_PASSWORD` | Default admin password | `AdminPass123!` |

---

## 🔌 API Reference

All API endpoints are under `/api`. Protected routes require:
```
Authorization: Bearer <access_token>
```

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| POST | `/api/auth/register` | None | Register new user |
| POST | `/api/auth/login` | None | Login and get JWT token |
| POST | `/api/predict` | JWT | Submit loan for prediction |
| GET | `/api/history` | JWT | Get prediction history |
| GET | `/api/metrics` | JWT | Get model performance metrics |

Full documentation available at `/api/docs`.

---

## 📊 Model Performance Summary

| Model | Accuracy | F1-Score | F1-Rejection | ROC-AUC | Biz Cost |
|---|---|---|---|---|---|
| Logistic Regression | ~80% | ~86% | ~65% | ~84% | varies |
| Decision Tree | ~78% | ~84% | ~63% | ~78% | varies |
| **Random Forest** | **~84%** | **~89%** | **~72%** | **~89%** | lowest |
| SVM | ~82% | ~87% | ~68% | ~86% | varies |
| XGBoost | ~83% | ~88% | ~71% | ~88% | varies |

*Best model selected by F1-Rejection score. Exact values vary per run.*

---

## ⚠️ Known Limitations

- Dataset has only 614 rows — not production-scale
- Data is from India, circa 2013 — may be outdated
- Gender and marital status features raise fairness concerns
- Not validated for real-world lending decisions
- SHAP explanations are approximations

See `model_card.md` for full documentation.

---

## 🚀 Deployment on Render

1. Push to GitHub
2. Create new **Web Service** on [Render](https://render.com)
3. Set **Build Command:** `pip install -r requirements.txt && python ml/train.py`
4. Set **Start Command:** `gunicorn run:app`
5. Add all environment variables from `.env.example`
6. Deploy

---

## 🚀 Deployment on Railway

1. Push to GitHub
2. Create new project on [Railway](https://railway.app)
3. Connect repository
4. Add environment variables
5. Set start command: `gunicorn run:app`
6. Deploy

---

## 🛠️ Tech Stack

| Layer | Technologies |
|---|---|
| Backend | Flask, SQLAlchemy, Flask-Login, Flask-JWT-Extended |
| ML | scikit-learn, XGBoost, SHAP, imbalanced-learn |
| Database | SQLite |
| Frontend | Bootstrap 5, Chart.js, AOS.js |
| Security | bcrypt, Flask-WTF, Flask-Limiter |
| PDF | ReportLab |
| Deployment | Gunicorn, Render / Railway |

---

## 📄 License

This project is for educational purposes. Not licensed for commercial or production use.

---

*Built as an ML Capstone Project — 2024*
