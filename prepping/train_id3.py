# prepping/train_id3.py

import os
import csv
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib  

# Paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TRAIN_CSV = DATA_DIR / "golf_dataset_trainingV2.csv"
TEST_CSV  = DATA_DIR / "golf_dataset_testingV2.csv"

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Utils: load CSV as numpy (strings)
def load_csv_as_np(path: Path):
    # read header
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
    header = [h.strip() for h in header]

    # read data (skip header)
    data = np.genfromtxt(
        path,
        delimiter=",",
        dtype=str,
        encoding="utf-8",
        skip_header=1
    )
    if data.ndim == 1:  
        data = data.reshape(1, -1)

    # normalisasi string
    data = np.vectorize(lambda x: "" if x is None else str(x).strip())(data)
    return header, data

def col_index(headers, name):
    try:
        return headers.index(name)
    except ValueError:
        raise ValueError(f"Kolom '{name}' tidak ditemukan di header: {headers}")

# Load data
train_headers, train_data = load_csv_as_np(TRAIN_CSV)
test_headers,  test_data  = load_csv_as_np(TEST_CSV)

# Tentukan target
TARGET = "Play" if "Play" in train_headers else train_headers[-1]
y_tr_idx = col_index(train_headers, TARGET)
y_te_idx = col_index(test_headers, TARGET)

# Fitur = semua kolom selain target (
feature_names = [h for h in train_headers if h != TARGET]

# Validasi skema fitur test sama
test_feature_names = [h for h in test_headers if h != TARGET]
if feature_names != test_feature_names:
    raise ValueError(
        f"Skema fitur berbeda.\nTrain: {feature_names}\nTest : {test_feature_names}"
    )

# Ambil X/y
X_train_str = train_data[:, [col_index(train_headers, h) for h in feature_names]]
y_train     = train_data[:, y_tr_idx]

X_test_str  = test_data[:,  [col_index(test_headers,  h) for h in feature_names]]
y_test      = test_data[:, y_te_idx]

print("Target     :", TARGET)
print("Features   :", feature_names)
print("Train shape:", X_train_str.shape, y_train.shape)
print("Test  shape:", X_test_str.shape,  y_test.shape)

# Build pipeline)
preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         list(range(X_train_str.shape[1])))
    ],
    remainder="drop",
    verbose_feature_names_out=False
)

clf = DecisionTreeClassifier(
    criterion="entropy",  # information gain (mendekati ID3)
    random_state=42,
)

model = Pipeline(steps=[
    ("prep", preprocess),
    ("tree", clf),
])

# Fit
model.fit(X_train_str, y_train)

# Evaluate
y_pred = model.predict(X_test_str)
acc = accuracy_score(y_test, y_pred)
cm  = confusion_matrix(y_test, y_pred, labels=np.unique(y_train))
print("\n=== Evaluation on TEST ===")
print("Accuracy:", acc)
print("Labels  :", list(np.unique(y_train)))
print("Confusion matrix (rows=true, cols=pred):\n", cm)
print("\nClassification report:\n", classification_report(y_test, y_pred, zero_division=0))

# Inspect tree (text)
ohe: OneHotEncoder = model.named_steps["prep"].named_transformers_["cat"]
ohe_feature_names = list(ohe.get_feature_names_out(feature_names))
tree: DecisionTreeClassifier = model.named_steps["tree"]

print("\n=== Tree (textual) ===")
print(export_text(tree, feature_names=ohe_feature_names, show_weights=False))

# Save model
MODEL_PATH = MODELS_DIR / "id3_entropy_pipeline.joblib"
joblib.dump(model, MODEL_PATH)
print(f"\nModel saved to: {MODEL_PATH}")
