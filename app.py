# Endpoint:
#   GET  /health     -> status model
#   GET  /features   -> daftar fitur yang diharapkan
#   POST /predict    -> prediksi untuk 1/banyak instance
#   POST /eval       -> evaluasi akurasi di test CSV (pakai data/golf_dataset_testingV2.csv secara default)

import os
import csv
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
from flask import Flask, request, jsonify
import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Konfigurasi path
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

# Default lokasi artefak
DEFAULT_MODEL_PATH = MODELS_DIR / "id3_entropy_pipeline.joblib"
DEFAULT_TEST_CSV   = DATA_DIR / "golf_dataset_testingV2.csv"
DEFAULT_TRAIN_CSV  = DATA_DIR / "golf_dataset_trainingV2.csv"  # dipakai untuk validasi urutan fitur

# Bisa override via environment variable kalau mau
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
TEST_CSV   = Path(os.getenv("TEST_CSV",   str(DEFAULT_TEST_CSV)))
TRAIN_CSV  = Path(os.getenv("TRAIN_CSV",  str(DEFAULT_TRAIN_CSV)))

app = Flask(__name__)

# Helper I/O CSV (tanpa pandas)
def load_csv_as_np(path: Path):
    """Return (headers: List[str], data: np.ndarray[str] with shape (n_rows, n_cols))."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = next(reader)
    headers = [h.strip() for h in headers]

    data = np.genfromtxt(
        path,
        delimiter=",",
        dtype=str,
        encoding="utf-8",
        skip_header=1
    )
    if data.ndim == 1:  # jika hanya 1 baris
        data = data.reshape(1, -1)
    # normalisasi string
    data = np.vectorize(lambda x: "" if x is None else str(x).strip())(data)
    return headers, data

def col_index(headers: List[str], name: str) -> int:
    try:
        return headers.index(name)
    except ValueError:
        raise ValueError(f"Kolom '{name}' tidak ditemukan. Header: {headers}")

# Load model saat startup
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}. Jalankan trainer terlebih dahulu.")

model = joblib.load(MODEL_PATH)
loaded_at = time.strftime("%Y-%m-%d %H:%M:%S")

# Coba deteksi daftar fitur mentah (sebelum one-hot) dari train CSV agar konsisten
if not TRAIN_CSV.exists():
    raise FileNotFoundError(f"TRAIN_CSV tidak ditemukan: {TRAIN_CSV}. Dibutuhkan untuk validasi fitur.")
train_headers, _train_data = load_csv_as_np(TRAIN_CSV)

TARGET = "Play" if "Play" in train_headers else train_headers[-1]
FEATURES = [h for h in train_headers if h != TARGET]

# Validasi pipeline yang dimuat minimal punya step ['prep','tree']
try:
    _ = model.named_steps["prep"]
    _ = model.named_steps["tree"]
except Exception:
    # fallback
    pass

# API
@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "model_path": str(MODEL_PATH),
        "loaded_at": loaded_at,
        "features_expected": FEATURES
    })

@app.get("/features")
def features():
    return jsonify({"features": FEATURES, "target": TARGET})

@app.post("/predict")
def predict():
    """
    Response: predictions + (opsional) probabilities per class
    """
    payload = request.get_json(silent=True) or {}
    instances: List[Dict[str, Any]]

    if "instances" in payload and isinstance(payload["instances"], list):
        instances = payload["instances"]
    elif isinstance(payload, dict):
        # asumsikan single dict = single instance
        instances = [payload]
    else:
        return jsonify({"error": "Invalid JSON format."}), 400

    # Bangun matriks X_str sesuai urutan FEATURES
    try:
        X_list = []
        for inst in instances:
            row = [str(inst.get(f, "")).strip() for f in FEATURES]
            X_list.append(row)
        X_str = np.array(X_list, dtype=str)
    except Exception as e:
        return jsonify({"error": f"Gagal menyiapkan fitur: {e}"}), 400

    # Prediksi
    try:
        y_pred = model.predict(X_str)
        # Probabilities 
        probs = None
        if hasattr(model, "predict_proba"):
            prob_arr = model.predict_proba(X_str)  # list of arrays per class
            # dapatkan kelas dari estimator terakhir
            try:
                classes = list(model.named_steps["tree"].classes_)
            except Exception:
                # fallback; ambil dari predict_proba shape
                classes = [str(c) for c in range(prob_arr.shape[1])]
            probs = [{str(classes[j]): float(prob_arr[i, j]) for j in range(len(classes))}
                     for i in range(len(X_str))]
    except Exception as e:
        return jsonify({"error": f"Gagal melakukan prediksi: {e}"}), 500

    out = {"predictions": [str(p) for p in y_pred]}
    if probs is not None:
        out["probabilities"] = probs
    return jsonify(out)

@app.post("/eval")
def eval_test():
    """
    Evaluasi 
    contoh body curl :
      { "test_csv": "data/golf_dataset_testingV2.csv" }
    """
    body = request.get_json(silent=True) or {}
    test_path = Path(body.get("test_csv", str(TEST_CSV)))

    if not test_path.exists():
        return jsonify({"error": f"File test tidak ditemukan: {test_path}"}), 400

    try:
        test_headers, test_data = load_csv_as_np(test_path)
        if TARGET not in test_headers:
            return jsonify({"error": f"Kolom target '{TARGET}' tidak ada di {test_path}"}), 400

        # cek fitur
        test_features = [h for h in test_headers if h != TARGET]
        if test_features != FEATURES:
            return jsonify({
                "error": "Skema fitur test berbeda dari train.",
                "train_features": FEATURES,
                "test_features": test_features
            }), 400

        # ambil X, y
        X_test = test_data[:, [col_index(test_headers, f) for f in FEATURES]]
        y_test = test_data[:, col_index(test_headers, TARGET)]

        y_pred = model.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        labels = sorted(list(set(y_test)))
        cm = confusion_matrix(y_test, y_pred, labels=labels).tolist()
        report = classification_report(y_test, y_pred, zero_division=0, output_dict=True)

        return jsonify({
            "test_csv": str(test_path),
            "accuracy": acc,
            "labels": labels,
            "confusion_matrix": cm,
            "classification_report": report
        })
    except Exception as e:
        return jsonify({"error": f"Gagal evaluasi: {e}"}), 500

# Main
if __name__ == "__main__":
    
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "1") == "1"
    app.run(host=host, port=port, debug=debug)
