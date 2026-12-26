"""Latih ulang model XGBoost di komputer sendiri (parameter hasil tuning di notebook)."""
import json
import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBClassifier

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.loc[df.tenure == 0, "TotalCharges"] = 0

LAYANAN = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
df["AvgCharges"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
df["JumlahLayanan"] = (df[LAYANAN] == "Yes").sum(axis=1)

X = df.drop(columns=["customerID", "Churn"])
y = (df["Churn"] == "Yes").astype(int)
num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "AvgCharges", "JumlahLayanan"]
cat_cols = [c for c in X.columns if c not in num_cols]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat_cols),
])
model = ImbPipeline([("prep", prep), ("smote", SMOTE(random_state=42)),
                     ("model", XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.02,
                                             eval_metric="logloss", random_state=42, n_jobs=1))])
model.fit(X_train, y_train)

p, pr = model.predict(X_test), model.predict_proba(X_test)[:, 1]
metrik = {"accuracy": accuracy_score(y_test, p), "precision": precision_score(y_test, p),
          "recall": recall_score(y_test, p), "f1": f1_score(y_test, p), "roc_auc": roc_auc_score(y_test, pr)}
metrik = {k: round(float(v), 3) for k, v in metrik.items()}

joblib.dump(model, "model_churn.pkl")
with open("model_meta.json", "w") as f:
    json.dump({"model": "XGBoost", "metrik": metrik}, f, indent=2)
joblib.load("model_churn.pkl")  # pastikan bisa dibuka lagi
print("Berhasil:", metrik)
