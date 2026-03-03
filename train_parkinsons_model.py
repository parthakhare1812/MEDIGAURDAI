import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import os

print("--- Starting Real Parkinson's Disease Model Training ---")

# --- 1. Define Constants and Paths ---
DATA_FILE = 'parkinsons.data' # <-- CHANGED
MODEL_DIR = 'models'
MODEL_FILE = 'parkinsons_model.pkl'

# Check if data file exists
if not os.path.exists(DATA_FILE):
    print(f"ERROR: Data file not found: {DATA_FILE}")
    print("Please download the 'parkinsons.data' dataset and save it in the project folder.") # <-- CHANGED
    exit()

# --- 2. Load Data ---
try:
    data = pd.read_csv(DATA_FILE)
except Exception as e:
    print(f"Error reading data file: {e}")
    exit()

print("Data loaded successfully.")

# --- 3. Preprocess Data ---
# Drop the 'name' column as it's just an identifier
if 'name' in data.columns:
    data = data.drop('name', axis=1)

# --- 4. Define Features (X) and Target (y) ---
# The target is the 'status' column. All others are features.
try:
    target_column = 'status'
    feature_columns = [col for col in data.columns if col != target_column]

    X = data[feature_columns]
    y = data[target_column]
    print(f"Features and target defined. Using {len(feature_columns)} features.")
except Exception as e:
    print(f"ERROR: Could not define features. {e}")
    exit()

# --- 5. Split Data for Training and Testing ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Data split: {len(X_train)} training samples, {len(X_test)} test samples.")

# --- 6. Create a Model Pipeline ---
# This dataset's features are on very different scales, so scaling is important.
# We'll create a Pipeline that first scales the data, then trains the model.
print("Training RandomForestClassifier with a scaling pipeline...")
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'))
])

# Train the entire pipeline
pipeline.fit(X_train, y_train)

# --- 7. Evaluate the Model ---
predictions = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model training complete. Test Accuracy: {accuracy * 100:.2f}%")

# --- 8. Save the Trained Pipeline ---
# We save the *entire pipeline* so it automatically scales new inputs
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)
    
model_path = os.path.join(MODEL_DIR, MODEL_FILE)
joblib.dump(pipeline, model_path)

print(f"\n--- SUCCESS! ---")
print(f"Real Parkinson's model pipeline saved to: {model_path}")
print("You can now restart 'app.py' to use this new, smarter model.")