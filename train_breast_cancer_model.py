import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib
import os
import shap # <-- NEW

print("--- Starting Real Breast Cancer Model Training ---")

DATA_FILE = 'breast_cancer.csv'
MODEL_DIR = 'models'
MODEL_FILE = 'breast_cancer_model.pkl'
EXPLAINER_FILE = 'breast_cancer_explainer.pkl' # <-- NEW

if not os.path.exists(DATA_FILE):
    print(f"ERROR: {DATA_FILE} not found.")
    exit()

data = pd.read_csv(DATA_FILE)
if 'id' in data.columns: data = data.drop('id', axis=1)
if 'Unnamed: 32' in data.columns: data = data.drop('Unnamed: 32', axis=1)

le = LabelEncoder()
data['diagnosis'] = le.fit_transform(data['diagnosis'])

target_column = 'diagnosis'
feature_columns = [col for col in data.columns if col != target_column]
X = data[feature_columns]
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