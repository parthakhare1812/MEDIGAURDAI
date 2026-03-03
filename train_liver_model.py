import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
import joblib
import os
import shap # <-- NEW

print("--- Starting Real Liver Disease Model Training ---")

DATA_FILE = 'indian_liver_patient.csv'
MODEL_DIR = 'models'
MODEL_FILE = 'liver_disease_model.pkl'
EXPLAINER_FILE = 'liver_disease_explainer.pkl' # <-- NEW

if not os.path.exists(DATA_FILE):
    print(f"ERROR: {DATA_FILE} not found.")
    exit()

data = pd.read_csv(DATA_FILE)

if 'Gender' in data.columns:
    le = LabelEncoder()
    data['Gender'] = data['Gender'].fillna('Male')
    data['Gender'] = le.fit_transform(data['Gender'])

imputer = SimpleImputer(strategy='mean')
data_imputed = pd.DataFrame(imputer.fit_transform(data), columns=data.columns)

target_column = 'Dataset'
data_imputed[target_column] = data_imputed[target_column].map({1.0: 1, 2.0: 0})

X = data_imputed.drop(target_column, axis=1)
y = data_imputed[target_column]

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