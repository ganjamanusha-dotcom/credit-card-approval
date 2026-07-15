# 💳 Credit Card Approval Prediction System

> AI-powered credit card approval prediction using four machine learning classifiers with an interactive Flask web application.

---

## 🚀 Overview

Banks receive thousands of credit card applications daily. This project automates the approval decision using machine learning by training four classification algorithms on historical applicant data.

**Four classifiers evaluated:**

| Model | Library |
|---|---|
| Logistic Regression | scikit-learn |
| Decision Tree | scikit-learn |
| Random Forest | scikit-learn |
| XGBoost | xgboost |

The best-performing model (by ROC-AUC) is saved and served through a **Flask REST API** with a premium dark-mode web interface.

---

## 📁 Project Structure

```
credit card approval/
├── data/
│   └── credit_approval.csv          # UCI dataset (auto-downloaded)
├── models/
│   ├── best_model.pkl               # Best classifier
│   ├── scaler.pkl                   # StandardScaler
│   ├── label_encoders.pkl           # LabelEncoders for categoricals
│   ├── feature_cols.pkl             # Feature column order
│   ├── best_model_name.txt          # Name of best model
│   └── results.json                 # All model metrics
├── src/
│   ├── data_preprocessing.py        # Download, clean, encode, scale
│   ├── train_models.py              # Train 4 models with GridSearchCV
│   ├── evaluate_models.py           # Generate all evaluation plots
│   └── ibm_watson_deploy.py         # IBM Watson ML deployment
├── app/
│   ├── app.py                       # Flask API
│   ├── templates/
│   │   └── index.html               # Premium multi-step UI
│   └── static/
│       ├── css/style.css
│       ├── js/main.js
│       └── plots/                   # Auto-generated charts
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone / Open the project
```bash
cd "credit card approval"
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🧠 Training the Models

This single command downloads the dataset, trains all 4 models with hyperparameter tuning, evaluates them, and saves all charts:

```bash
python src/evaluate_models.py
```

What it does:
1. Downloads UCI Credit Approval dataset (or generates synthetic if unavailable)
2. Preprocesses data (missing values, encoding, scaling)
3. Trains 4 classifiers with GridSearchCV + 5-fold StratifiedKFold CV
4. Saves best model to `models/best_model.pkl`
5. Generates 4 plots to `app/static/plots/`

---

## 🌐 Running the Web Application

```bash
python app/app.py
```

Open your browser at: **http://localhost:5000**

### API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Web UI |
| `/predict` | POST | Run prediction (JSON body) |
| `/metrics` | GET | Model performance metrics |
| `/plots` | GET | List of available plot files |

### Example Prediction Request

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Gender": "b",
    "Age": 35,
    "Debt": 2.5,
    "Married": "u",
    "BankCustomer": "g",
    "EducationLevel": "w",
    "Ethnicity": "v",
    "YearsEmployed": 5.5,
    "PriorDefault": "t",
    "Employed": "t",
    "CreditScore": 680,
    "DriversLicense": "f",
    "Citizen": "g",
    "ZipCode": 10001,
    "Income": 45000
  }'
```

**Response:**
```json
{
  "approved": true,
  "label": "Approved ✓",
  "confidence": 91.4,
  "model_used": "Random Forest",
  "prediction": 1
}
```

---

## 📊 Dataset

**UCI Credit Approval Dataset** — `crx.data`
- **690 instances**, 15 features + 1 binary target
- Mix of categorical and numeric attributes
- Target: `+` (Approved) / `-` (Rejected)
- Features anonymized as A1–A15 (mapped to human-readable names in this project)

| Feature | Type | Description |
|---|---|---|
| Gender | Categorical | Applicant gender |
| Age | Numeric | Applicant age |
| Debt | Numeric | Total existing debt |
| Married | Categorical | Marital status |
| BankCustomer | Categorical | Existing bank relationship |
| EducationLevel | Categorical | Education attainment |
| Ethnicity | Categorical | Ethnicity code |
| YearsEmployed | Numeric | Employment duration |
| PriorDefault | Categorical | Prior default history |
| Employed | Categorical | Currently employed |
| CreditScore | Numeric | Credit score |
| DriversLicense | Categorical | Has driver's license |
| Citizen | Categorical | Citizenship status |
| ZipCode | Numeric | Zip code |
| Income | Numeric | Annual income |

---

## ☁️ IBM Watson ML Deployment

### Setup Environment Variables

Create a `.env` file in the project root:

```env
IBM_API_KEY=your_ibm_cloud_api_key
IBM_INSTANCE_ID=your_wml_instance_guid
IBM_URL=https://us-south.ml.cloud.ibm.com
IBM_SPACE_ID=your_deployment_space_id
```

### Deploy

```bash
python src/ibm_watson_deploy.py
```

This will:
1. Authenticate with IBM Cloud
2. Upload the best model to WML repository
3. Create an online deployment endpoint
4. Print the scoring URL for real-time predictions
5. Save deployment info to `models/deployment_info.json`

---

## 🧪 Use Cases

**Scenario 1 — Automated Screening**
A bank analyst enters an applicant's financial profile and receives an instant approval/rejection prediction.

**Scenario 2 — High-Risk Identification**
A compliance officer screens applicants with prior defaults using the binary risk label pipeline.

**Scenario 3 — Customer Self-Service**
A prospective customer checks their eligibility before submitting a formal application.

---

## 👥 Team

| Name | Role |
|---|---|
| Madina Jubeda | Team Lead |
| Ganjam Anusha | Member |
| Kumpatla Suresh | Member |
| Sai Charan | Member |
| Valluri Vinesh | Member |

---

## 🛠 Tech Stack

- **Python 3.8+**
- **scikit-learn** — Logistic Regression, Decision Tree, Random Forest
- **XGBoost** — Gradient Boosting classifier
- **Flask** — REST API and web server
- **Matplotlib / Seaborn** — Evaluation plots
- **IBM Watson ML** — Cloud deployment
- **HTML / CSS / JavaScript** — Premium web UI
