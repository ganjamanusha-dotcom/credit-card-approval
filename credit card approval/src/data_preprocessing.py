"""
data_preprocessing.py
---------------------
Downloads the UCI Credit Approval dataset, handles missing values,
encodes categorical features, scales numeric features, and saves
the preprocessor objects for use during inference.
"""

import os
import io
import requests
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(DATA_DIR,   exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

DATASET_URL  = "https://archive.ics.uci.edu/ml/machine-learning-databases/credit-screening/crx.data"
DATASET_PATH = os.path.join(DATA_DIR, "credit_approval.csv")

# ── Column definitions (UCI anonymised → human-readable) ─────────────────────
COLUMN_NAMES = [
    "Gender", "Age", "Debt", "Married", "BankCustomer",
    "EducationLevel", "Ethnicity", "YearsEmployed",
    "PriorDefault", "Employed", "CreditScore",
    "DriversLicense", "Citizen", "ZipCode", "Income", "Approved"
]

CATEGORICAL_COLS = [
    "Gender", "Married", "BankCustomer", "EducationLevel",
    "Ethnicity", "PriorDefault", "Employed",
    "DriversLicense", "Citizen"
]

NUMERIC_COLS = ["Age", "Debt", "YearsEmployed", "CreditScore", "ZipCode", "Income"]

TARGET_COL = "Approved"


def download_dataset():
    """Download the UCI Credit Approval dataset if not already present."""
    if os.path.exists(DATASET_PATH):
        print(f"[INFO] Dataset already exists at {DATASET_PATH}")
        return

    print("[INFO] Downloading UCI Credit Approval dataset...")
    try:
        response = requests.get(DATASET_URL, timeout=30)
        response.raise_for_status()
        df = pd.read_csv(io.StringIO(response.text), header=None, names=COLUMN_NAMES)
        df.to_csv(DATASET_PATH, index=False)
        print(f"[INFO] Dataset saved -> {DATASET_PATH}  ({len(df)} rows)")
    except Exception as e:
        print(f"[WARNING] Could not download from UCI: {e}")
        print("[INFO] Generating synthetic dataset for demonstration...")
        _generate_synthetic_dataset()


def _generate_synthetic_dataset():
    """Generate a realistic synthetic credit approval dataset (690 rows)."""
    np.random.seed(42)
    n = 690

    gender        = np.random.choice(["b", "a"], n, p=[0.55, 0.45])
    age           = np.round(np.random.uniform(18, 75, n), 2)
    debt          = np.round(np.random.exponential(5, n), 2)
    married       = np.random.choice(["u", "y", "l"], n, p=[0.5, 0.45, 0.05])
    bank_customer = np.random.choice(["g", "p", "gg"], n, p=[0.7, 0.2, 0.1])
    education     = np.random.choice(["w", "q", "m", "r", "cc", "k", "c", "d", "x", "i", "e", "aa", "ff"], n)
    ethnicity     = np.random.choice(["v", "h", "bb", "j", "n", "z", "dd", "ff", "o"], n)
    years_emp     = np.round(np.random.exponential(3, n), 2)
    prior_default = np.random.choice(["t", "f"], n, p=[0.85, 0.15])
    employed      = np.random.choice(["t", "f"], n, p=[0.6, 0.4])
    credit_score  = np.random.randint(0, 67, n)
    drivers_lic   = np.random.choice(["t", "f"], n, p=[0.25, 0.75])
    citizen       = np.random.choice(["g", "s", "p"], n, p=[0.8, 0.15, 0.05])
    zip_code      = np.random.randint(0, 30000, n)
    income        = np.random.randint(0, 100000, n)

    # Approval logic: correlated with credit score, income, prior default
    score  = (credit_score / 67) + (income / 100000) + (years_emp / 20)
    score += (prior_default == "t").astype(float) * 0.5
    score -= (debt / 30)
    prob   = 1 / (1 + np.exp(-2 * (score - 1.0)))
    approved = np.where(np.random.random(n) < prob, "+", "-")

    df = pd.DataFrame({
        "Gender": gender, "Age": age, "Debt": debt, "Married": married,
        "BankCustomer": bank_customer, "EducationLevel": education,
        "Ethnicity": ethnicity, "YearsEmployed": years_emp,
        "PriorDefault": prior_default, "Employed": employed,
        "CreditScore": credit_score, "DriversLicense": drivers_lic,
        "Citizen": citizen, "ZipCode": zip_code, "Income": income,
        "Approved": approved
    })
    df.to_csv(DATASET_PATH, index=False)
    print(f"[INFO] Synthetic dataset saved -> {DATASET_PATH}  ({len(df)} rows)")


def load_and_preprocess():
    """
    Full preprocessing pipeline.
    Returns X_train, X_test, y_train, y_test, feature_names.
    Also saves scaler and label encoders to models/.
    """
    download_dataset()
    df = pd.read_csv(DATASET_PATH)

    print(f"[INFO] Loaded dataset: {df.shape}")
    print(f"[INFO] Class distribution:\n{df[TARGET_COL].value_counts()}")

    # ── 1. Replace '?' with NaN ───────────────────────────────────────────────
    df.replace("?", np.nan, inplace=True)

    # ── 2. Fill missing numerics with median ─────────────────────────────────
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    # ── 3. Fill missing categoricals with mode ───────────────────────────────
    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna(df[col].mode()[0])

    # ── 4. Encode target: '+' → 1, '-' → 0 ──────────────────────────────────
    df[TARGET_COL] = (df[TARGET_COL] == "+").astype(int)

    # ── 5. Encode categorical features ───────────────────────────────────────
    label_encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    # ── 6. Scale numeric features ────────────────────────────────────────────
    scaler = StandardScaler()
    df[NUMERIC_COLS] = scaler.fit_transform(df[NUMERIC_COLS])

    # ── 7. Split ──────────────────────────────────────────────────────────────
    feature_cols = CATEGORICAL_COLS + NUMERIC_COLS
    X = df[feature_cols].values
    y = df[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── 8. Save preprocessors ────────────────────────────────────────────────
    joblib.dump(scaler,         os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(label_encoders, os.path.join(MODELS_DIR, "label_encoders.pkl"))
    joblib.dump(feature_cols,   os.path.join(MODELS_DIR, "feature_cols.pkl"))

    print(f"[INFO] Train size: {X_train.shape}  |  Test size: {X_test.shape}")
    print("[INFO] Preprocessors saved to models/")
    import sys; sys.stdout.flush()
    return X_train, X_test, y_train, y_test, feature_cols


if __name__ == "__main__":
    load_and_preprocess()
