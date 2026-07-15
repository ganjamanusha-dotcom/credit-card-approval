"""
ibm_watson_deploy.py
--------------------
IBM Watson Machine Learning deployment pipeline.
Reads credentials from environment variables or a .env file.

Environment variables required:
    IBM_API_KEY          - IBM Cloud API key
    IBM_INSTANCE_ID      - WML instance resource ID (GUID)
    IBM_URL              - WML service URL (e.g. https://us-south.ml.cloud.ibm.com)
    IBM_SPACE_ID         - Deployment space ID

Usage:
    python src/ibm_watson_deploy.py

After running, the script prints the scoring URL which can be used
for real-time predictions via HTTP POST requests.
"""

import os
import sys
import json
import joblib

# Load .env if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv()
    print("[INFO] Loaded .env file")
except ImportError:
    pass

# ── IBM WML SDK ───────────────────────────────────────────────────────────────
try:
    from ibm_watson_machine_learning import APIClient
except ImportError:
    print("[ERROR] ibm-watson-machine-learning not installed.")
    print("        Run: pip install ibm-watson-machine-learning")
    sys.exit(1)

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# ── Read credentials ──────────────────────────────────────────────────────────
IBM_API_KEY     = os.getenv("IBM_API_KEY",     "YOUR_IBM_API_KEY_HERE")
IBM_INSTANCE_ID = os.getenv("IBM_INSTANCE_ID", "YOUR_WML_INSTANCE_ID_HERE")
IBM_URL         = os.getenv("IBM_URL",         "https://us-south.ml.cloud.ibm.com")
IBM_SPACE_ID    = os.getenv("IBM_SPACE_ID",    "YOUR_DEPLOYMENT_SPACE_ID_HERE")

WML_CREDENTIALS = {
    "apikey":  IBM_API_KEY,
    "url":     IBM_URL,
    "instance_id": IBM_INSTANCE_ID
}

MODEL_NAME      = "CreditCardApproval_BestModel"
DEPLOYMENT_NAME = "credit-card-approval-online"


def deploy_model():
    print("=" * 60)
    print("  IBM Watson ML — Deployment Pipeline")
    print("=" * 60)

    if "YOUR_IBM_API_KEY_HERE" in IBM_API_KEY:
        print("\n[WARNING] IBM credentials not configured.")
        print("  Set environment variables:")
        print("    IBM_API_KEY, IBM_INSTANCE_ID, IBM_URL, IBM_SPACE_ID")
        print("\n  Or create a .env file in the project root:")
        print("    IBM_API_KEY=<your_key>")
        print("    IBM_INSTANCE_ID=<your_instance_id>")
        print("    IBM_URL=https://us-south.ml.cloud.ibm.com")
        print("    IBM_SPACE_ID=<your_space_id>")
        print("\n  Exiting without deployment.")
        return None

    # ── 1. Authenticate ───────────────────────────────────────────────────────
    print("\n[1/5] Authenticating with IBM Watson ML...")
    client = APIClient(WML_CREDENTIALS)
    client.set.default_space(IBM_SPACE_ID)
    print(f"      ✓ Connected to: {IBM_URL}")

    # ── 2. Load best model ────────────────────────────────────────────────────
    print("\n[2/5] Loading best model from disk...")
    model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    best_model = joblib.load(model_path)
    best_name_path = os.path.join(MODELS_DIR, "best_model_name.txt")
    with open(best_name_path) as f:
        best_name = f.read().strip()
    print(f"      ✓ Loaded: {best_name}")

    # ── 3. Store model in WML repository ─────────────────────────────────────
    print("\n[3/5] Uploading model to Watson ML repository...")
    sofware_spec_uid = client.software_specifications.get_id_by_name("runtime-23.1-py3.10")

    model_meta = {
        client.repository.ModelMetaNames.NAME: MODEL_NAME,
        client.repository.ModelMetaNames.TYPE: "scikit-learn_1.1",
        client.repository.ModelMetaNames.SOFTWARE_SPEC_UID: sofware_spec_uid
    }

    model_artifact = client.repository.store_model(
        model=best_model,
        meta_props=model_meta,
        training_data=None,
        training_target=None
    )
    model_uid = client.repository.get_model_id(model_artifact)
    print(f"      ✓ Model UID: {model_uid}")

    # ── 4. Create online deployment ───────────────────────────────────────────
    print("\n[4/5] Creating online deployment endpoint...")
    deployment_meta = {
        client.deployments.ConfigurationMetaNames.NAME: DEPLOYMENT_NAME,
        client.deployments.ConfigurationMetaNames.ONLINE: {}
    }
    deployment = client.deployments.create(model_uid, meta_props=deployment_meta)
    deployment_uid = client.deployments.get_id(deployment)
    print(f"      ✓ Deployment UID: {deployment_uid}")

    # ── 5. Get scoring URL ────────────────────────────────────────────────────
    print("\n[5/5] Retrieving scoring endpoint...")
    scoring_url = client.deployments.get_scoring_href(deployment)
    print(f"\n{'=' * 60}")
    print(f"  ✓ Deployment successful!")
    print(f"  Scoring URL : {scoring_url}")
    print(f"{'=' * 60}")

    # Save deployment info
    deploy_info = {
        "model_name":      MODEL_NAME,
        "model_uid":       model_uid,
        "deployment_uid":  deployment_uid,
        "deployment_name": DEPLOYMENT_NAME,
        "scoring_url":     scoring_url
    }
    info_path = os.path.join(MODELS_DIR, "deployment_info.json")
    with open(info_path, "w") as f:
        json.dump(deploy_info, f, indent=2)
    print(f"\n  Deployment info saved → {info_path}")

    # ── Example scoring request ───────────────────────────────────────────────
    print("\n  Example scoring request:")
    print("""
  import requests, json

  scoring_url = "<your_scoring_url>"
  token       = "<your_iam_token>"

  payload = {
      "input_data": [{
          "fields": ["Gender","Age","Debt","Married","BankCustomer",
                     "EducationLevel","Ethnicity","YearsEmployed",
                     "PriorDefault","Employed","CreditScore",
                     "DriversLicense","Citizen","ZipCode","Income"],
          "values": [[1, 35.0, 2.5, 1, 0, 3, 4, 5.0, 1, 1, 25, 0, 0, 12000, 45000]]
      }]
  }

  headers = {
      "Authorization": f"Bearer {token}",
      "Content-Type":  "application/json"
  }

  response = requests.post(scoring_url, headers=headers, json=payload)
  print(response.json())
  """)

    return scoring_url


if __name__ == "__main__":
    deploy_model()
