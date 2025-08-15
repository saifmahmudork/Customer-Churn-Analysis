
# app.py — Flask API for Customer Churn (SVM) + CLV placeholder
# Compatible with:
#   - model.pkl  : your trained classifier (SVC or Pipeline)
#   - scaler.pkl : optional StandardScaler for numeric columns
#   - customer_churn_data.csv (optional): for inferring categorical levels
#
# Endpoints:
#   GET  /health        -> load status
#   GET  /schema        -> expected fields + categories
#   POST /predict       -> JSON payload for single/batch
#   POST /score-csv     -> upload CSV, returns scored CSV (churn + proba)
#
# Run:  pip install flask pandas scikit-learn joblib
#       python app.py
from __future__ import annotations

import os, io, json, math, datetime as dt, traceback
from typing import Dict, List, Any, Optional

import pandas as pd
from flask import Flask, request, jsonify, send_file

# Optional, if present we'll use them
try:
    import joblib
except Exception:
    joblib = None

# ---------- Configuration ----------
MODELS_DIR = os.getenv("MODELS_DIR", ".")
DATA_DIR = os.getenv("DATA_DIR", "data")
UPLOADS_DIR = os.path.join(DATA_DIR, "uploads")
OUTPUTS_DIR = os.path.join(DATA_DIR, "outputs")
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
RAW_DATA_SAMPLE = os.path.join(MODELS_DIR, "customer_churn_data.csv")
FEATURE_SCHEMA_PATH = os.path.join(MODELS_DIR, "feature_schema.json")  # optional saved schema

# Core columns seen in your dataset
NUM_COLS = ["Age", "Tenure", "MonthlyCharges", "TotalCharges"]
CAT_COLS = ["Gender", "ContractType", "InternetService", "TechSupport"]
OPTIONAL_ID = ["CustomerID"]

TARGET_COL = "Churn"

def now_iso() -> str:
    return dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"

def _safe_lower(x):
    try:
        return str(x).strip()
    except Exception:
        return x

# ---------- App Factory ----------
def create_app() -> Flask:
    app = Flask(__name__)

    # Load artifacts
    app.model = None
    app.scaler = None
    app.schema = {
        "numeric": NUM_COLS[:],
        "categorical": {c: [] for c in CAT_COLS},
        "id": OPTIONAL_ID[:],
        "target": TARGET_COL,
        "feature_order": None,  # filled if we can derive exact order
    }

    # Try loading model and scaler
    if joblib and os.path.exists(MODEL_PATH):
        try:
            app.model = joblib.load(MODEL_PATH)
        except Exception as e:
            app.logger.error(f"Failed to load model.pkl: {e}")
    if joblib and os.path.exists(SCALER_PATH):
        try:
            app.scaler = joblib.load(SCALER_PATH)
        except Exception as e:
            app.logger.error(f"Failed to load scaler.pkl: {e}")

    # Load schema if provided
    if os.path.exists(FEATURE_SCHEMA_PATH):
        try:
            with open(FEATURE_SCHEMA_PATH, "r") as f:
                saved = json.load(f)
            # Simple validation
            if "numeric" in saved and "categorical" in saved:
                app.schema.update(saved)
        except Exception as e:
            app.logger.warning(f"Could not load feature_schema.json: {e}")

    # If we have a sample raw dataset, infer category levels (useful for one-hot alignment)
    if os.path.exists(RAW_DATA_SAMPLE):
        try:
            df = pd.read_csv(RAW_DATA_SAMPLE)
            for c in CAT_COLS:
                if c in df.columns:
                    # preserve frequent/meaningful order
                    vals = [v for v in df[c].dropna().astype(str).unique().tolist() if v != ""]
                    app.schema["categorical"][c] = vals
        except Exception as e:
            app.logger.warning(f"Could not infer categories from customer_churn_data.csv: {e}")

    # If model exposes feature names, capture them for strict alignment
    try:
        if hasattr(app.model, "feature_names_in_"):
            app.schema["feature_order"] = list(app.model.feature_names_in_)
    except Exception:
        pass

    # --------- Helpers ---------
    def preprocess(df_in: pd.DataFrame) -> pd.DataFrame:
        """Build model-ready matrix.
        Strategy:
          1) Ensure required columns exist (fill missing with NA / defaults)
          2) One-hot encode categoricals using schema['categorical'] levels
          3) Scale numeric with loaded scaler if available
          4) Reindex to model.feature_names_in_ if provided, else concatenate in stable order
        """
        df = df_in.copy()

        # Normalize column names
        df.columns = [c.strip() for c in df.columns]

        # Ensure required columns
        for c in NUM_COLS + CAT_COLS:
            if c not in df:
                df[c] = None

        # Type cast numeric
        for c in NUM_COLS:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        # Clean categoricals to consistent strings
        for c in CAT_COLS:
            df[c] = df[c].astype(str).str.strip()

        # Build one-hot for categoricals using known levels (handle_unknown='ignore')
        cat_frames = []
        for c in CAT_COLS:
            levels = app.schema["categorical"].get(c, [])
            if not levels:  # if we have no levels, derive from data for this batch
                levels = sorted([v for v in df[c].dropna().astype(str).unique().tolist() if v != ""])
            # Create columns for each level
            base = pd.DataFrame(0, index=df.index, columns=[f"{c}_{lv}" for lv in levels], dtype=float)
            for lv in levels:
                base[f"{c}_{lv}"] = (df[c].astype(str) == str(lv)).astype(float)
            cat_frames.append(base)

        X_cat = pd.concat(cat_frames, axis=1) if cat_frames else pd.DataFrame(index=df.index)

        # Numeric frame
        X_num = df[NUM_COLS].copy()

        # Scale numeric if scaler provided; else pass-through
        if app.scaler is not None:
            try:
                # If scaler has feature_names_in_, align and only transform those
                if hasattr(app.scaler, "feature_names_in_"):
                    needed = list(app.scaler.feature_names_in_)
                    Xn = X_num.reindex(columns=needed)
                else:
                    Xn = X_num
                Xn_scaled = app.scaler.transform(Xn)
                Xn_scaled = pd.DataFrame(Xn_scaled, index=Xn.index, columns=Xn.columns)
            except Exception as e:
                raise RuntimeError(f"Scaling failed: {e}")
        else:
            Xn_scaled = X_num

        # Combine
        X = pd.concat([Xn_scaled, X_cat], axis=1)

        # If model defines strict feature order, enforce it
        if app.schema.get("feature_order"):
            # Reindex to known order, fill missing with 0
            X = X.reindex(columns=app.schema["feature_order"], fill_value=0.0)
        else:
            # Otherwise maintain deterministic order: numeric then categorical one-hots
            pass

        # Replace any remaining NaNs with 0
        X = X.fillna(0.0)

        return X

    def predict_proba_with_fallback(X: pd.DataFrame):
        """Return churn probability for class '1' or 'Yes' depending on model classes."""
        m = app.model
        if m is None:
            # Dummy fallback: based on tenure + monthly charges (lower tenure + higher charges -> higher risk)
            # This is only to keep UI working if model failed to load.
            s = 1 / (1 + pd.np.exp(-(0.03*(X.get("MonthlyCharges", 0)) - 0.05*(X.get("Tenure", 0)))))
            return s.clip(0.01, 0.99).values

        # Preferred: predict_proba
        if hasattr(m, "predict_proba"):
            try:
                p = m.predict_proba(X)
                # Find index for positive class
                classes = list(getattr(m, "classes_", [1]))
                pos_idx = 0
                # Try to detect positive class label
                for i, c in enumerate(classes):
                    if str(c).lower() in ("1", "yes", "true", "churn", "churned"):
                        pos_idx = i
                # If 'Yes'/'No' present, assume 'Yes' is positive
                if "Yes" in classes:
                    pos_idx = classes.index("Yes")
                return p[:, pos_idx]
            except Exception:
                pass

        # Fallback: decision_function -> logistic squashing
        if hasattr(m, "decision_function"):
            try:
                df = m.decision_function(X)
                return 1 / (1 + pd.np.exp(-df))
            except Exception:
                pass

        # Last resort: predict (0/1) -> convert to probs 0.0/1.0
        try:
            y = m.predict(X)
            return (pd.Series(y).astype(str).str.lower().isin(["1", "yes", "true"])).astype(float).values
        except Exception as e:
            raise RuntimeError(f"Model prediction failed: {e}")

    # --------- Routes ---------
    @app.route("/health", methods=["GET"])
    def health():
        status = {
            "ok": True,
            "model_loaded": app.model is not None,
            "scaler_loaded": app.scaler is not None,
            "schema_ready": app.schema is not None,
            "timestamp": now_iso(),
        }
        return jsonify(status), 200

    @app.route("/schema", methods=["GET"])
    def schema():
        return jsonify(app.schema), 200

    @app.route("/predict", methods=["POST"])
    def predict():
        payload = request.get_json(silent=True) or {}
        rows: List[Dict[str, Any]] = []
        if isinstance(payload, dict) and "features" in payload:
            rows = [payload["features"]]
        elif isinstance(payload, dict) and "rows" in payload and isinstance(payload["rows"], list):
            rows = payload["rows"]
        else:
            return jsonify({"error": "Provide JSON with 'features': {...} or 'rows': [{...}, ...]."}), 400

        input_df = pd.DataFrame(rows)

        # Keep a copy of CustomerID if provided
        id_series = None
        for key in OPTIONAL_ID:
            if key in input_df.columns:
                id_series = input_df[key]

        # Preprocess
        try:
            X = preprocess(input_df)
        except Exception as e:
            return jsonify({"error": f"Preprocessing failed: {e}"}), 500

        # Predict probabilities
        try:
            proba = predict_proba_with_fallback(X)
        except Exception as e:
            return jsonify({"error": f"Prediction failed: {e}"}), 500

        # Convert to labels
        preds = (proba >= 0.5).astype(int)
        labels = ["Yes" if p == 1 else "No" for p in preds]

        results = []
        for i in range(len(input_df)):
            item = {
                "index": i,
                "churn_probability": float(round(proba[i], 6)),
                "predicted_churn_label": labels[i],
                "predicted_churn": int(preds[i]),
            }
            if id_series is not None:
                item["CustomerID"] = id_series.iloc[i]
            # Placeholder CLV (optional): CLV ~ AvgMonthly * tenure horizon * (1 - churn_prob)
            # If you don't want CLV here, remove the next 3 lines.
            avg_monthly = float(input_df.get("MonthlyCharges", pd.Series([0]*len(input_df))).iloc[i] or 0)
            horizon = 12  # months
            item["clv_estimate"] = round(avg_monthly * horizon * (1 - float(proba[i])), 2)
            results.append(item)

        return jsonify({"count": len(results), "results": results}), 200

    @app.route("/score-csv", methods=["POST"])
    def score_csv():
        if "file" not in request.files:
            return jsonify({"error": "Upload a file as form-data with key 'file'."}), 400
        f = request.files["file"]
        if not f or f.filename == "":
            return jsonify({"error": "Empty filename."}), 400

        try:
            df = pd.read_csv(f)
        except Exception:
            # try excel
            f.stream.seek(0)
            try:
                df = pd.read_excel(f)
            except Exception as e:
                return jsonify({"error": f"Could not read file: {e}"}), 400

        # Preserve ID if exists
        keep_cols = [c for c in OPTIONAL_ID if c in df.columns]

        # Preprocess + Predict
        try:
            X = preprocess(df)
            proba = predict_proba_with_fallback(X)
        except Exception as e:
            return jsonify({"error": f"Scoring failed: {e}"}), 500

        preds = (proba >= 0.5).astype(int)
        labels = ["Yes" if p == 1 else "No" for p in preds]

        out = df.copy()
        out["PredictedChurn"] = preds
        out["ChurnProbability"] = proba
        out["ChurnLabel"] = labels

        # Save to outputs
        ts = dt.datetime.utcnow().strftime("%Y%m%d-%H%M%S")
        base = os.path.splitext(f.filename)[0]
        out_name = f"{base}_scored_{ts}.csv"
        out_path = os.path.join(OUTPUTS_DIR, out_name)
        out.to_csv(out_path, index=False)

        # Stream back to client
        buf = io.BytesIO()
        out.to_csv(buf, index=False)
        buf.seek(0)
        return send_file(
            buf,
            as_attachment=True,
            download_name=out_name,
            mimetype="text/csv"
        )

    @app.errorhandler(Exception)
    def handle_exception(e):
        app.logger.error("Unhandled error: %s", traceback.format_exc())
        return jsonify({"error": str(e)}), 500

    return app

app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=True)
