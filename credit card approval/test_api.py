import requests, json

payload = {
    "Gender": "b", "Age": 35, "Debt": 2.5, "Married": "u",
    "BankCustomer": "g", "EducationLevel": "w", "Ethnicity": "v",
    "YearsEmployed": 5.5, "PriorDefault": "t", "Employed": "t",
    "CreditScore": 680, "DriversLicense": "f", "Citizen": "g",
    "ZipCode": 10001, "Income": 45000
}

r = requests.post("http://localhost:5000/predict",
    headers={"Content-Type": "application/json"},
    json=payload, timeout=10)
print("Status:", r.status_code)
print("Response:", json.dumps(r.json(), indent=2))

r2 = requests.get("http://localhost:5000/metrics", timeout=10)
metrics = r2.json()
print("\n--- Model Metrics Summary ---")
for name, m in metrics.items():
    print(f"{name}: Acc={m['accuracy']:.3f} | F1={m['f1']:.3f} | ROC-AUC={m['roc_auc']:.3f}")
