import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib
import os
import shap 

print("--- Starting Real Lung Cancer Model Training ---")

# --- 1. Load Data ---
DATA_FILE = 'lung_cancer.csv'
MODEL_DIR = 'models'
MODEL_FILE = 'lung_cancer_model.pkl'
EXPLAINER_FILE = 'lung_cancer_explainer.pkl'

if not os.path.exists(DATA_FILE):
    print(f"ERROR: Data file not found: {DATA_FILE}")
    print("Please download the lung cancer dataset.")
    exit()

try:
    data = pd.read_csv(DATA_FILE)
except Exception as e:
    print(f"Error reading data file: {e}")
    exit()

print("Data loaded successfully.")

# --- 2. Preprocess Data ---
# Clean column names: Uppercase and remove spaces
data.columns = data.columns.str.strip().str.upper()

print(f"DEBUG: Columns found in CSV: {data.columns.tolist()}")

# Handle common variations in target column name
if 'LEVEL' in data.columns:
    print("NOTE: Found 'LEVEL' column. Renaming to 'LUNG_CANCER'.")
    data.rename(columns={'LEVEL': 'LUNG_CANCER'}, inplace=True)
elif 'RESULT' in data.columns:
    print("NOTE: Found 'RESULT' column. Renaming to 'LUNG_CANCER'.")
    data.rename(columns={'RESULT': 'LUNG_CANCER'}, inplace=True)

le = LabelEncoder()
if 'GENDER' in data.columns:
     data['GENDER'] = le.fit_transform(data['GENDER'])

# Now check for the target
if 'LUNG_CANCER' in data.columns:
    data['LUNG_CANCER'] = le.fit_transform(data['LUNG_CANCER'])
else:
    print("\nCRITICAL ERROR: Target column 'LUNG_CANCER' not found.")
    print("Please check the 'DEBUG: Columns found' list above.")
    print("You may need to rename the target column in your CSV file manually.")
    exit()

# Features expected by the frontend
feature_columns = ['AGE', 'SMOKING', 'YELLOW_FINGERS', 'ANXIETY', 'PEER_PRESSURE', 'CHRONIC DISEASE', 'FATIGUE', 'ALLERGY', 'WHEEZING', 'COUGHING']

# --- 3. Define Features (X) and Target (y) ---
try:
    X = data[feature_columns]
    y = data['LUNG_CANCER']
except KeyError as e:
    print(f"ERROR: A required feature column is missing: {e}")
    print(f"Available columns: {data.columns.tolist()}")
    exit()

# --- 4. Split Data ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 5. Train the Model ---
print("Training RandomForestClassifier...")
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

# --- 6. Evaluate ---
predictions = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")

# --- 7. NEW: Create Explainer ---
print("Creating SHAP Explainer...")
explainer = shap.TreeExplainer(model)

# --- 8. Save Model & Explainer ---
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)
    
joblib.dump(model, os.path.join(MODEL_DIR, MODEL_FILE))
joblib.dump(explainer, os.path.join(MODEL_DIR, EXPLAINER_FILE))

print(f"\n--- SUCCESS! ---")
print(f"Files saved: {MODEL_FILE}, {EXPLAINER_FILE}")