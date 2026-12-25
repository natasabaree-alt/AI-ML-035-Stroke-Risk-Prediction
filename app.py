import io, os, joblib
import numpy as np
import pandas as pd
from flask import Flask, request, render_template, Response

app = Flask(__name__)
BASE = os.path.dirname(os.path.abspath(__file__))

rf = joblib.load(os.path.join(BASE, "rf_pipeline.joblib"))
xgb = joblib.load(os.path.join(BASE, "xgb_pipeline.joblib"))
lr = joblib.load(os.path.join(BASE, "lr_pipeline.joblib"))
meta = joblib.load(os.path.join(BASE, "meta_022.joblib"))

FEATURES = meta["features"]
CAT_MAP = meta["cat_map"]
LAST_BATCH = []

MODELS = {
    "rf": ("Random Forest (Best)", rf),
    "xgb": ("XGBoost", xgb),
    "lr": ("Logistic Regression", lr),
}

def prep_df(df_in):
    df = df_in.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    for col in df.columns:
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
    for f in FEATURES:
        if f not in df.columns:
            df[f] = np.nan
    return df[FEATURES]

@app.route("/", methods=["GET", "POST"])
def index():
    global LAST_BATCH
    single = None
    batch_rows = LAST_BATCH
    model_key = "rf"

    form_vals = {
        "age": "48", "bp": "80", "sg": "1.020", "al": "1", "su": "0",
        "bgr": "121", "bu": "36", "sc": "1.2", "sod": "138", "pot": "4.4",
        "hemo": "15.4", "pcv": "44", "wc": "7800", "rc": "5.2",
        "htn": "no", "dm": "no", "cad": "no", "appet": "good", "pe": "no", "ane": "no"
    }

    if request.method == "POST":
        action = request.form.get("action", "single")
        model_key = request.form.get("model_key", "rf")
        m_name, pipe = MODELS.get(model_key, MODELS["rf"])

        if action == "single":
            for k in form_vals:
                form_vals[k] = request.form.get(k, form_vals[k]).strip()
            X_one = prep_df(pd.DataFrame([form_vals]))
            prob = float(pipe.predict_proba(X_one)[0, 1])
            pred = 1 if prob >= 0.5 else 0
            single = {
                "model": m_name,
                "label": "CKD (High Risk)" if pred == 1 else "Not CKD (Low Risk)",
                "prob": round(prob * 100, 2),
                "kfs": round(float(X_one["kidney_function_score"].iloc[0]), 2) if "kidney_function_score" in X_one.columns and pd.notna(X_one["kidney_function_score"].iloc[0]) else "N/A",
                "cri": round(float(X_one["combined_risk_index"].iloc[0]), 3) if "combined_risk_index" in X_one.columns and pd.notna(X_one["combined_risk_index"].iloc[0]) else "N/A",
            }
        elif action == "batch":
            f = request.files.get("csv_file")
            if f and f.filename:
                raw_df = pd.read_csv(io.BytesIO(f.read()))
                X_b = prep_df(raw_df.head(100))
                probs = pipe.predict_proba(X_b)[:, 1]
                rows = []
                for i, p in enumerate(probs):
                    rows.append({
                        "row": i + 1,
                        "label": "CKD" if p >= 0.5 else "Not CKD",
                        "prob": round(float(p) * 100, 2),
                        "sc": raw_df.iloc[i].get("sc", raw_df.iloc[i].get("SC", "-")),
                        "hemo": raw_df.iloc[i].get("hemo", raw_df.iloc[i].get("HEMO", "-")),
                    })
                batch_rows = rows
                LAST_BATCH = rows

    return render_template("index.html", single=single, batch_rows=batch_rows, model_key=model_key, vals=form_vals)

@app.route("/download/<fmt>")
def download(fmt):
    if fmt == "txt":
        lines = ["AI-ML-022 CKD Batch Prediction Report", "=" * 45]
        for r in LAST_BATCH:
            lines.append(f"Row {r['row']}: {r['label']} ({r['prob']}%) | SC={r['sc']} | Hemo={r['hemo']}")
        return Response("\n".join(lines), mimetype="text/plain",
                        headers={"Content-Disposition": "attachment; filename=ckd_report.txt"})
    trs = "".join(f"<tr><td>{r['row']}</td><td>{r['label']}</td><td>{r['prob']}%</td><td>{r['sc']}</td><td>{r['hemo']}</td></tr>" for r in LAST_BATCH)
    doc = f"<html><body><h2>AI-ML-022 CKD Report</h2><table border='1' cellpadding='6'><tr><th>Row</th><th>Prediction</th><th>Risk %</th><th>SC</th><th>Hemo</th></tr>{trs}</table></body></html>"
    return Response(doc, mimetype="text/html",
                    headers={"Content-Disposition": "attachment; filename=ckd_report.html"})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
