import os, warnings, joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

BASE = r"C:\Users\acer\OneDrive\Desktop\AI_ML_022"
SRC = os.path.join(BASE, "Source_Code")
CHARTS = os.path.join(BASE, "Charts_for_Report")
os.makedirs(CHARTS, exist_ok=True)

csv_path = os.path.join(SRC, "kidney_disease.csv")
assert os.path.exists(csv_path), "kidney_disease.csv illa!"

df = pd.read_csv(csv_path)
df.columns = [c.strip().lower() for c in df.columns]
if "id" in df.columns:
    df = df.drop(columns=["id"])

CAT_MAP = {
    "rbc": {"normal": 1, "abnormal": 0},
    "pc": {"normal": 1, "abnormal": 0},
    "pcc": {"present": 1, "notpresent": 0},
    "ba": {"present": 1, "notpresent": 0},
    "htn": {"yes": 1, "no": 0},
    "dm": {"yes": 1, "no": 0},
    "cad": {"yes": 1, "no": 0},
    "appet": {"good": 1, "poor": 0},
    "pe": {"yes": 1, "no": 0},
    "ane": {"yes": 1, "no": 0},
}

target_col = "classification" if "classification" in df.columns else df.columns[-1]
df[target_col] = df[target_col].astype(str).str.strip().str.lower().str.replace("\t", "", regex=False)
df["target"] = df[target_col].map({"ckd": 1, "notckd": 0})
df = df.dropna(subset=["target"]).copy()
df["target"] = df["target"].astype(int)
df = df.drop(columns=[target_col])

for col in df.columns:
    if col == "target":
        continue
    df[col] = df[col].astype(str).str.strip().str.lower().str.replace("\t", "", regex=False)
    df[col] = df[col].replace({"?": np.nan, "": np.nan, "nan": np.nan})
    if col in CAT_MAP:
        df[col] = df[col].map(CAT_MAP[col])
    else:
        df[col] = pd.to_numeric(df[col], errors="coerce")

if "bu" in df.columns and "sc" in df.columns:
    df["kidney_function_score"] = df["bu"] / (df["sc"].replace(0, np.nan) + 1e-5)
if all(c in df.columns for c in ["sc", "hemo", "pcv", "bu"]):
    sc_n = (df["sc"] - df["sc"].min()) / (df["sc"].max() - df["sc"].min() + 1e-5)
    bu_n = (df["bu"] - df["bu"].min()) / (df["bu"].max() - df["bu"].min() + 1e-5)
    hemo_n = 1.0 - (df["hemo"] - df["hemo"].min()) / (df["hemo"].max() - df["hemo"].min() + 1e-5)
    df["combined_risk_index"] = (sc_n.fillna(0.5) * 0.45) + (bu_n.fillna(0.5) * 0.25) + (hemo_n.fillna(0.5) * 0.30)

feature_cols = [c for c in df.columns if c != "target"]
X = df[feature_cols].copy()
y = df["target"].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Random Forest": ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("smote", SMOTE(random_state=42)),
        ("clf", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1))
    ]),
    "XGBoost": ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("smote", SMOTE(random_state=42)),
        ("clf", XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                              eval_metric="logloss", random_state=42, n_jobs=-1))
    ]),
    "Logistic Regression": ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=42)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}
roc_data = {}

for name, pipe in models.items():
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    prob = pipe.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred)
    rec = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    auc = roc_auc_score(y_test, prob)
    cm = confusion_matrix(y_test, pred)
    results[name] = {
        "cv_auc_mean": float(cv_auc.mean()), "cv_auc_std": float(cv_auc.std()),
        "acc": float(acc), "prec": float(prec), "rec": float(rec), "f1": float(f1), "auc": float(auc), "cm": cm
    }
    fpr, tpr, _ = roc_curve(y_test, prob)
    roc_data[name] = (fpr, tpr, auc)
    print(f"=== {name} ===")
    print(f"5-Fold CV ROC-AUC: {cv_auc.mean():.4f} +/- {cv_auc.std():.4f}")
    print(f"Test Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f} | ROC-AUC={auc:.4f}")
    print("CM:\n", cm)

names = list(results.keys())

plt.figure(figsize=(6.5, 4))
plt.bar(names, [results[n]["acc"] for n in names], color=["#1d4ed8", "#059669", "#7c3aed"])
plt.ylim(0.75, 1.02)
plt.title("Accuracy Comparison (All 3 Models)")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS, "01_accuracy_comparison.png"), dpi=160)
plt.close()

x = np.arange(len(names))
w = 0.25
plt.figure(figsize=(7.2, 4.2))
plt.bar(x - w, [results[n]["prec"] for n in names], w, label="Precision")
plt.bar(x,     [results[n]["rec"]  for n in names], w, label="Recall (Sensitivity)")
plt.bar(x + w, [results[n]["f1"]   for n in names], w, label="F1-Score")
plt.xticks(x, names)
plt.ylim(0.75, 1.02)
plt.legend()
plt.title("Precision, Recall & F1-Score Comparison")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS, "02_prf1_comparison.png"), dpi=160)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, name in zip(axes, names):
    sns.heatmap(results[name]["cm"], annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Not CKD", "CKD"], yticklabels=["Not CKD", "CKD"])
    ax.set_title(name)
plt.tight_layout()
plt.savefig(os.path.join(CHARTS, "03_confusion_matrices.png"), dpi=160)
plt.close()

plt.figure(figsize=(6.5, 4.5))
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves (All 3 Models)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(CHARTS, "04_roc_curves.png"), dpi=160)
plt.close()

rf_pipe = models["Random Forest"]
imps = rf_pipe.named_steps["clf"].feature_importances_
idx = np.argsort(imps)[-15:]
plt.figure(figsize=(7.5, 5))
plt.barh([feature_cols[i] for i in idx], imps[idx], color="#1d4ed8")
plt.title("Top 15 Feature Importances (Random Forest)")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS, "05_feature_importance.png"), dpi=160)
plt.close()

joblib.dump(models["Random Forest"], os.path.join(SRC, "rf_pipeline.joblib"))
joblib.dump(models["XGBoost"], os.path.join(SRC, "xgb_pipeline.joblib"))
joblib.dump(models["Logistic Regression"], os.path.join(SRC, "lr_pipeline.joblib"))
joblib.dump({"features": feature_cols, "cat_map": CAT_MAP, "results": results}, os.path.join(SRC, "meta_022.joblib"))
print("DONE! Saved 3 pipelines, metadata & 5 charts.")
