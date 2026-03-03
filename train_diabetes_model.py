import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os
import shap  # <-- Import shap

print("--- Starting Real Diabetes Model Training ---")

# --- 1. Load Data ---
DATA_FILE = 'diabetes.csv'
MODEL_DIR = 'models'
MODEL_FILE = 'diabetes_model.pkl'
EXPLAINER_FILE = 'diabetes_explainer.pkl'  # <-- Define explainer filename

if not os.path.exists(DATA_FILE):
    print(f"ERROR: Data file not found: {DATA_FILE}")
    print("Please download the PIMA Diabetes dataset and save it as 'diabetes.csv' in the same folder.")
    exit()

try:
    data = pd.read_csv(DATA_FILE)
except Exception as e:
    print(f"Error reading data file: {e}")
    exit()

print("Data loaded successfully.")

# --- 2. Define Features (X) and Target (y) ---
# THIS SECTION WAS MISSING
feature_columns = data.columns[:-1].tolist() # All columns except the last one
target_column = data.columns[-1]           # The last column, 'Outcome'

X = data[feature_columns]
y = data[target_column]

# --- 3. Split Data for Training and Testing ---
# THIS SECTION WAS MISSING. This is where X_train is created.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Data split: {len(X_train)} training samples, {len(X_test)} test samples.")

# --- 4. Train the Model ---
print("Training RandomForestClassifier...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train) # <-- This will now work

# --- 5. Evaluate the Model ---
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model training complete. Test Accuracy: {accuracy * 100:.2f}%")

# --- 6. NEW: Create and Save SHAP Explainer ---
print("Creating SHAP TreeExplainer...")
# We use TreeExplainer for tree-based models like RandomForest
explainer = shap.TreeExplainer(model)
print("Explainer created.")

# --- 7. Save the Model AND the Explainer ---
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)
    
model_path = os.path.join(MODEL_DIR, MODEL_FILE)
explainer_path = os.path.join(MODEL_DIR, EXPLAINER_FILE)

# Save the model
joblib.dump(model, model_path)
# Save the explainer
joblib.dump(explainer, explainer_path)

print(f"\n--- SUCCESS! ---")
print(f"Real diabetes model saved to: {model_path}")
print(f"SHAP explainer saved to: {explainer_path}")
print("You can now restart 'app.py' to use this new, smarter model.")