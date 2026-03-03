import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.impute import SimpleImputer
import joblib
import os
import shap # <-- NEW

print("--- Starting Real Stroke Prediction Model Training ---")

DATA_FILE = 'stroke.csv'
MODEL_DIR = 'models'
MODEL_FILE = 'stroke_model.pkl'
EXPLAINER_FILE = 'stroke_explainer.pkl' # <-- NEW

if not os.path.exists(DATA_FILE):
    print(f"ERROR: {DATA_FILE} not found.")
    exit()

data = pd.read_csv(DATA_FILE)
if 'id' in data.columns: data = data.drop('id', axis=1)

mappings = {
    'gender': {'Male': 1, 'Female': 0, 'Other': 2},
    'ever_married': {'Yes': 1, 'No': 0},
    'work_type': {'Private': 2, 'Self-employed': 3, 'Govt_job': 0, 'children': 4, 'Never_worked': 1},
    'Residence_type': {'Urban': 1, 'Rural': 0},
    'smoking_status': {'formerly smoked': 2, 'never smoked': 0, 'smokes': 1, 'Unknown': 3}
}

for col, mapping in mappings.items():
    if col in data.columns:
        data[col] = data[col].map(mapping).fillna(0)

imputer = SimpleImputer(strategy='mean')
cols_to_impute = ['bmi'] 
data[cols_to_impute] = imputer.fit_transform(data[cols_to_impute])

target_column = 'stroke'
X = data.drop(target_column, axis=1)
y = data[target_column]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training RandomForestClassifier...")
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

print(f"Accuracy: {accuracy_score(y_test, model.predict(X_test)) * 100:.2f}%")

print("Creating SHAP Explainer...")
explainer = shap.TreeExplainer(model)

if not os.path.exists(MODEL_DIR): os.makedirs(MODEL_DIR)
joblib.dump(model, os.path.join(MODEL_DIR, MODEL_FILE))
joblib.dump(explainer, os.path.join(MODEL_DIR, EXPLAINER_FILE)) # <-- NEW

print(f"\n--- SUCCESS! ---")
print(f"Files saved: {MODEL_FILE}, {EXPLAINER_FILE}")