import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.impute import SimpleImputer
import numpy as np
import joblib
import os
import shap # <-- NEW

print("--- Starting Real CKD Model Training ---")

# --- 1. Load Data ---
DATA_FILE = 'kidney_disease.csv'
MODEL_DIR = 'models'
MODEL_FILE = 'ckd_model.pkl'
EXPLAINER_FILE = 'ckd_explainer.pkl' # <-- NEW

if not os.path.exists(DATA_FILE):
    print(f"ERROR: {DATA_FILE} not found.")
    exit()

data = pd.read_csv(DATA_FILE)

# --- 2. Preprocess ---
feature_columns = ['age', 'bp', 'sg', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba', 'bgr', 'bu', 'sc']
target_column = 'classification'

data = data.replace(['?', '\t'], np.nan)
data['rbc'] = data['rbc'].map({'normal': 0, 'abnormal': 1})
data['pc'] = data['pc'].map({'normal': 0, 'abnormal': 1})
data['pcc'] = data['pcc'].map({'notpresent': 0, 'present': 1})
data['ba'] = data['ba'].map({'notpresent': 0, 'present': 1})
data[target_column] = data[target_column].map({'ckd': 1, 'notckd': 0, 'ckd\t': 1})

for col in feature_columns:
    if col in data.columns:
        data[col] = pd.to_numeric(data[col], errors='coerce')

data = data.dropna(subset=[target_column])
data[target_column] = data[target_column].astype(int)

# Impute
imputer = SimpleImputer(strategy='mean')
X = data[feature_columns]
y = data[target_column]
X_imputed = imputer.fit_transform(X)
X = pd.DataFrame(X_imputed, columns=feature_columns)

# --- 3. Split & Train ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Training RandomForestClassifier...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# --- 4. Evaluate ---
print(f"Accuracy: {accuracy_score(y_test, model.predict(X_test)) * 100:.2f}%")

# --- 5. NEW: Create Explainer ---
print("Creating SHAP Explainer...")
explainer = shap.TreeExplainer(model)

# --- 6. Save ---
if not os.path.exists(MODEL_DIR): os.makedirs(MODEL_DIR)
joblib.dump(model, os.path.join(MODEL_DIR, MODEL_FILE))
joblib.dump(explainer, os.path.join(MODEL_DIR, EXPLAINER_FILE)) # <-- NEW

print(f"\n--- SUCCESS! ---")
print(f"Files saved: {MODEL_FILE}, {EXPLAINER_FILE}")