import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib
import os

print("--- Starting Real Hepatitis Model Training ---")

# --- 1. Define Constants and Paths ---
DATA_FILE = 'hepatitis.csv'
MODEL_DIR = 'models'
MODEL_FILE = 'hepatitis_model.pkl'

# Check if data file exists
if not os.path.exists(DATA_FILE):
    print(f"ERROR: Data file not found: {DATA_FILE}")
    print("Please download the 'hepatitis.csv' dataset and save it in the project folder.")
    exit()

# --- 2. Load Data ---
try:
    # The dataset uses '?' for missing values
    data = pd.read_csv(DATA_FILE, na_values='?')
except Exception as e:
    print(f"Error reading data file: {e}")
    exit()

print("Data loaded successfully.")

# --- 3. Define Features (X) and Target (y) ---
# The target is 'class' (1=Die, 2=Live). We'll map it to 0 and 1.
# All other columns are features.
try:
    target_column = 'class'
    
    # --- HERE IS THE REAL FIX ---
    # My previous logic assumed the target 'class' column was numeric.
    # If it contains text ("DIE", "LIVE"), pd.to_numeric turns them all
    # to NaN, and the subsequent dropna() call deletes all data.
    # This new logic handles text OR numbers.

    # We will map text/numeric labels.
    # We strip whitespace and convert to lowercase to be safe.
    if data[target_column].dtype == 'object':
        data[target_column] = data[target_column].str.strip().str.lower()
    
    # Map all possible values (text and numbers) to our desired 0 or 1.
    # 1 -> 1 (Die), "die" -> 1
    # 2 -> 0 (Live), "live" -> 0
    class_map = {
        'die': 1,  1: 1,  1.0: 1,
        'live': 0, 2: 0,  2.0: 0
    }
    
    data[target_column] = data[target_column].map(class_map)
    
    # NOW, drop any rows that are *still* NaN (i.e., were not in our map)
    data = data.dropna(subset=[target_column]) 
    
    data[target_column] = data[target_column].astype(int)
    # --- END OF FIX ---

    X = data.drop(target_column, axis=1)
    y = data[target_column]
    
    # Get feature names for the pipeline
    feature_columns = X.columns.tolist()
    print(f"Features and target defined. Using {len(feature_columns)} features.")

except Exception as e:
    print(f"ERROR: Could not define features. {e}")
    exit()

# --- 4. Define Preprocessing Pipelines ---
# Identify numeric and categorical columns
numeric_features = [
    'age', 'bilirubin', 'alk_phosphate', 'sgot', 'albumin', 'protime'
]
categorical_features = [
    'sex', 'steroid', 'antivirals', 'fatigue', 'malaise', 'anorexia',
    'liver_big', 'liver_firm', 'spleen_palpable', 'spiders', 'ascites', 'varices', 'histology'
]

# Create a pipeline for numeric features
# 1. Impute missing values with the mean
# 2. Scale the data
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

# Create a pipeline for categorical features
# 1. Impute missing values with the most frequent value
# 2. One-hot encode the categories
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Combine these pipelines into a ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ],
    remainder='passthrough' # In case we missed any cols, though we shouldn't have
)

# --- 5. Create the Full Model Pipeline ---
# This pipeline will first preprocess the data, then feed it to the classifier
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'))
])

# --- 6. Split Data and Train ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Data split: {len(X_train)} training samples, {len(X_test)} test samples.")

print("Training full model pipeline...")
# We must train on X (raw data), not preprocessed data
model_pipeline.fit(X_train, y_train)

# --- 7. Evaluate the Model ---
predictions = model_pipeline.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model training complete. Test Accuracy: {accuracy * 100:.2f}%")

# --- 8. Save the Trained Pipeline ---
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)
    
model_path = os.path.join(MODEL_DIR, MODEL_FILE)
# We save the *entire pipeline*
joblib.dump(model_pipeline, model_path)

print(f"\n--- SUCCESS! ---")
print(f"Real Hepatitis model pipeline saved to: {model_path}")
print("You can now restart 'app.py' to use this new, smarter model.")