import flask
from flask import request, jsonify, render_template
from flask_cors import CORS
import joblib
import numpy as np
import os
import tensorflow as tf
from PIL import Image
import base64
import io
import shap
import sqlite3
import json
from datetime import datetime

# --- 1. Initialize App & Database ---
app = flask.Flask(__name__)
CORS(app)

DB_FILE = "mediguard.db"

def init_db():
    """Initialize the SQLite database with patients and history tables."""
    with sqlite3.connect(DB_FILE) as conn:
        cursor = conn.cursor()
        # Table: Patients
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                first_name TEXT NOT NULL,
                last_name TEXT NOT NULL,
                dob TEXT,
                gender TEXT,
                contact TEXT,
                history TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        # Table: Diagnosis History
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id INTEGER,
                disease_type TEXT,
                prediction_result TEXT,
                confidence_score REAL,
                risk_factors TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(patient_id) REFERENCES patients(id)
            )
        ''')
        conn.commit()

# Initialize DB on startup
init_db()

# --- 2. Load Models (Unchanged) ---
MODEL_DIR = 'models'
MODELS = {}
EXPLAINERS = {}

MODEL_CONFIG = {
    'diabetes': { 'model': 'diabetes_model.pkl', 'type': 'pkl', 'explainer': 'diabetes_explainer.pkl' },
    'lung_cancer': { 'model': 'lung_cancer_model.pkl', 'type': 'pkl', 'explainer': 'lung_cancer_explainer.pkl' },
    'ckd': { 'model': 'ckd_model.pkl', 'type': 'pkl', 'explainer': 'ckd_explainer.pkl' },
    'pneumonia': { 'model': 'pneumonia_model.h5', 'type': 'h5', 'explainer': None },
    'heart_disease': { 'model': 'heart_disease_model.pkl', 'type': 'pkl', 'explainer': 'heart_disease_explainer.pkl' },
    'breast_cancer': { 'model': 'breast_cancer_model.pkl', 'type': 'pkl', 'explainer': 'breast_cancer_explainer.pkl' },
    'parkinsons': { 'model': 'parkinsons_model.pkl', 'type': 'pkl', 'explainer': None },
    'hepatitis': { 'model': 'hepatitis_model.pkl', 'type': 'pkl', 'explainer': None },
    'liver_disease': { 'model': 'liver_disease_model.pkl', 'type': 'pkl', 'explainer': 'liver_disease_explainer.pkl' },
    'stroke': { 'model': 'stroke_model.pkl', 'type': 'pkl', 'explainer': 'stroke_explainer.pkl' }
}

# Feature names (Kept short for brevity, same as before)
FEATURE_NAMES = {
    'diabetes': ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'],
    'lung_cancer': ['AGE', 'SMOKING', 'YELLOW_FINGERS', 'ANXIETY', 'PEER_PRESSURE', 'CHRONIC DISEASE', 'FATIGUE', 'ALLERGY', 'WHEEZING', 'COUGHING'],
    'ckd': ['Age', 'BloodPressure', 'SpecificGravity', 'Albumin', 'Sugar', 'RedBloodCells', 'PusCell', 'PusCellClumps', 'Bacteria', 'BloodGlucoseRandom', 'BloodUrea', 'SerumCreatinine'],
    'heart_disease': ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'],
    'breast_cancer': ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean', 'compactness_mean', 'concavity_mean', 'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean', 'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se', 'compactness_se', 'concavity_se', 'concave points_se', 'symmetry_se', 'fractal_dimension_se', 'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst', 'smoothness_worst', 'compactness_worst', 'concavity_worst', 'concave points_worst', 'symmetry_worst', 'fractal_dimension_worst'],
    'parkinsons': ['MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)', 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP', 'MDVP:Shimmer', 'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR', 'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE'],
    'hepatitis': ['age', 'sex', 'steroid', 'antivirals', 'fatigue', 'malaise', 'anorexia', 'liver_big', 'liver_firm', 'spleen_palpable', 'spiders', 'ascites', 'varices', 'bilirubin', 'alk_phosphate', 'sgot', 'albumin', 'protime', 'histology'],
    'liver_disease': ['Age', 'Gender', 'Total_Bilirubin', 'Direct_Bilirubin', 'Alkaline_Phosphotase', 'Alamine_Aminotransferase', 'Aspartate_Aminotransferase', 'Total_Protiens', 'Albumin', 'Albumin_and_Globulin_Ratio'],
    'stroke': ['gender', 'age', 'hypertension', 'heart_disease', 'ever_married', 'work_type', 'Residence_type', 'avg_glucose_level', 'bmi', 'smoking_status']
}

print("--- Loading models... ---")
for key, config in MODEL_CONFIG.items():
    path = os.path.join(MODEL_DIR, config['model'])
    if os.path.exists(path):
        try:
            if config['type'] == 'pkl':
                MODELS[key] = joblib.load(path)
                if config['explainer']:
                    ex_path = os.path.join(MODEL_DIR, config['explainer'])
                    if os.path.exists(ex_path): EXPLAINERS[key] = joblib.load(ex_path)
            elif config['type'] == 'h5':
                MODELS[key] = tf.keras.models.load_model(path)
            print(f"Loaded: {key}")
        except Exception as e:
            print(f"Error loading {key}: {e}")
    else:
        print(f"Model missing: {key}")

# --- 3. Routes ---

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

# --- Database API ---

@app.route('/api/patients', methods=['GET'])
def get_patients():
    with sqlite3.connect(DB_FILE) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM patients ORDER BY id DESC")
        rows = cursor.fetchall()
        return jsonify([dict(row) for row in rows])

@app.route('/api/patients', methods=['POST'])
def add_patient():
    data = request.get_json()
    with sqlite3.connect(DB_FILE) as conn:
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO patients (first_name, last_name, dob, gender, contact, history)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (data['first_name'], data['last_name'], data['dob'], data['gender'], data['contact'], data['history']))
        conn.commit()
        return jsonify({"message": "Patient registered", "id": cursor.lastrowid})

@app.route('/api/history', methods=['POST'])
def save_history():
    data = request.get_json()
    with sqlite3.connect(DB_FILE) as conn:
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO history (patient_id, disease_type, prediction_result, confidence_score, risk_factors)
            VALUES (?, ?, ?, ?, ?)
        ''', (data.get('patient_id'), data['disease_type'], data['result'], data['confidence'], json.dumps(data.get('risk_factors', []))))
        conn.commit()
        return jsonify({"message": "History saved"})

@app.route('/api/history/<int:patient_id>', methods=['GET'])
def get_patient_history(patient_id):
    with sqlite3.connect(DB_FILE) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM history WHERE patient_id = ? ORDER BY timestamp DESC", (patient_id,))
        rows = cursor.fetchall()
        return jsonify([dict(row) for row in rows])

# --- Prediction API (Unchanged Logic) ---

@app.route('/predict', methods=['POST'])
def predict_disease():
    try:
        data = request.get_json()
        disease_key, features = data.get('disease_key'), data.get('features')
        
        if disease_key not in MODELS: return jsonify({"error": "Model not found"}), 404
        
        model = MODELS[disease_key]
        features_array = np.array(features).reshape(1, -1)
        
        prob = model.predict_proba(features_array)
        pred_class = model.predict(features_array)
        
        conf_score = float(prob[0][1])
        result = int(pred_class[0])
        
        # SHAP Logic
        risk_factors = []
        if disease_key in EXPLAINERS:
            try:
                explainer = EXPLAINERS[disease_key]
                shap_values = explainer.shap_values(features_array)
                if isinstance(shap_values, list): shap_values = shap_values[1][0]
                elif len(shap_values.shape) == 3: shap_values = shap_values[0][:, 1]
                else: shap_values = shap_values[0]
                
                f_names = FEATURE_NAMES.get(disease_key, [])
                for i in range(min(len(f_names), len(shap_values))):
                    if shap_values[i] > 0:
                        risk_factors.append({"feature": f_names[i], "value": features[i], "contribution": float(shap_values[i])})
                risk_factors.sort(key=lambda x: x['contribution'], reverse=True)
                risk_factors = risk_factors[:3]
            except Exception: pass

        return jsonify({
            'disease_predicted': disease_key,
            'prediction_class': result,
            'confidence_score': conf_score,
            'risk_factors': risk_factors
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/predict_image', methods=['POST'])
def predict_image_disease():
    try:
        data = request.get_json()
        disease_key, img_data = data.get('disease_key'), data.get('image_data')
        
        model = MODELS.get(disease_key)
        if not model: return jsonify({"error": "Model not found"}), 404

        _, encoded = img_data.split(',', 1)
        image = Image.open(io.BytesIO(base64.b64decode(encoded))).convert('RGB')
        image = image.resize((224, 224), Image.NEAREST)
        input_arr = tf.keras.preprocessing.image.img_to_array(image)
        input_arr = np.expand_dims(input_arr, axis=0)
        processed_image = tf.keras.applications.mobilenet_v2.preprocess_input(input_arr)

        pred = model.predict(processed_image)
        score = float(pred[0][0])
        result = 1 if score > 0.5 else 0
        if result == 0: score = 1.0 - score
        
        return jsonify({
            'disease_predicted': disease_key,
            'prediction_class': result,
            'confidence_score': score,
            'risk_factors': []
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)