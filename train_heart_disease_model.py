import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os
import shap # <-- NEW: Import SHAP

print("--- Starting Real Heart Disease Model Training ---")

# --- 1. Define Constants and Paths ---
DATA_FILE = 'heart.csv'
MODEL_DIR = 'models'
MODEL_FILE = 'heart_disease_model.pkl'
EXPLAINER_FILE = 'heart_disease_explainer.pkl' # <-- NEW: Explainer file

# Check if data file exists
if not os.path.exists(DATA_FILE):
    print(f"ERROR: Data file not found: {DATA_FILE}")
    print("Please download the 'heart.csv' dataset and save it in the project folder.")
    exit()

# --- 2. Load Data ---
try:
    data = pd.read_csv(DATA_FILE)
except Exception as e:
    print(f"Error reading data file: {e}")
    exit()

print("Data loaded successfully.")

# --- 3. Define Features (X) and Target (y) ---
try:
    feature_columns = data.columns[:-1].tolist()
    target_column = data.columns[-1]

    X = data[feature_columns]
    y = data[target_column]
    print("Features and target defined.")
except IndexError:
    print("ERROR: Could not define features. Is the 'heart.csv' file correct?")
    exit()

# --- 4. Split Data for Training and Testing ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Data split: {len(X_train)} training samples, {len(X_test)} test samples.")

# --- 5. Train the Model ---
print("Training RandomForestClassifier...")
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

# --- 6. Evaluate the Model ---
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model training complete. Test Accuracy: {accuracy * 100:.2f}%")

# --- 7. NEW: Create and Save SHAP Explainer ---
print("Creating SHAP TreeExplainer...")
# TreeExplainer is optimized for Random Forests
explainer = shap.TreeExplainer(model)
print("Explainer created.")

# --- 8. Save the Model AND Explainer ---
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)
    
model_path = os.path.join(MODEL_DIR, MODEL_FILE)
explainer_path = os.path.join(MODEL_DIR, EXPLAINER_FILE) # <-- NEW

joblib.dump(model, model_path)
joblib.dump(explainer, explainer_path) # <-- NEW

print(f"\n--- SUCCESS! ---")
print(f"Real heart disease model saved to: {model_path}")
print(f"SHAP explainer saved to: {explainer_path}")
print("You can now restart 'app.py'.")