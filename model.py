import os
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DIABETES_MODEL_PATH = os.path.join(MODEL_DIR, "diabetes_model.pkl")
CARDIO_MODEL_PATH = os.path.join(MODEL_DIR, "cardio_model.pkl")
ANEMIA_MODEL_PATH = os.path.join(MODEL_DIR, "anemia_model.pkl")

def calculate_age(dob):
    """
    Helper function to calculate age in years from DOB (string, date, or datetime).
    """
    if not dob:
        return 35.0
        
    try:
        if isinstance(dob, str):
            dob_date = datetime.strptime(dob.strip(), "%Y-%m-%d").date()
        elif hasattr(dob, "date"):
            dob_date = dob.date()
        else:
            dob_date = dob
            
        today = datetime.today().date()
        age = today.year - dob_date.year - ((today.month, today.day) < (dob_date.month, dob_date.day))
        return float(max(0, age))
    except Exception:
        return 35.0  # Fallback to standard median age if date parsing fails

def generate_synthetic_data(samples=1200):
    """
    Generates a highly realistic synthetic clinical dataset of blood metrics and patient features
    representing five distinct health cohorts.
    """
    np.random.seed(42)
    
    # Empty lists for data
    data = []
    
    # Cohort 1: Healthy Controls (35%)
    n_healthy = int(samples * 0.35)
    for _ in range(n_healthy):
        age = np.random.normal(32, 10)
        glucose = np.random.normal(84, 8)
        hb = np.random.normal(14.2, 1.2)
        chol = np.random.normal(172, 18)
        data.append([age, glucose, hb, chol])
        
    # Cohort 2: Diabetic Risk (20%)
    n_diabetic = int(samples * 0.20)
    for _ in range(n_diabetic):
        age = np.random.normal(55, 12)
        glucose = np.random.normal(185, 45) # elevated fasting glucose
        hb = np.random.normal(13.6, 1.4)
        chol = np.random.normal(225, 30) # elevated cholesterol
        data.append([age, glucose, hb, chol])
        
    # Cohort 3: Cardiovascular Risk (20%)
    n_cardio = int(samples * 0.20)
    for _ in range(n_cardio):
        age = np.random.normal(62, 8)
        glucose = np.random.normal(95, 12)
        hb = np.random.normal(13.8, 1.3)
        chol = np.random.normal(268, 35) # high cholesterol
        data.append([age, glucose, hb, chol])
        
    # Cohort 4: Anemia Risk (15%)
    n_anemia = int(samples * 0.15)
    for _ in range(n_anemia):
        age = np.random.normal(30, 8)
        glucose = np.random.normal(85, 10)
        hb = np.random.normal(9.2, 1.1) # low haemoglobin
        chol = np.random.normal(170, 20)
        data.append([age, glucose, hb, chol])
        
    # Cohort 5: Multi-Biometric Metabolic Risk (10%)
    n_multi = int(samples - len(data))
    for _ in range(n_multi):
        age = np.random.normal(58, 10)
        glucose = np.random.normal(140, 25) # borderline high
        hb = np.random.normal(10.5, 0.8) # borderline low
        chol = np.random.normal(250, 30) # high
        data.append([age, glucose, hb, chol])

    # Convert to DataFrame
    df = pd.DataFrame(data, columns=['age', 'glucose', 'haemoglobin', 'cholesterol'])
    
    # Clip parameters to realistic absolute human biological minimums/maximums
    df['age'] = df['age'].clip(0, 110)
    df['glucose'] = df['glucose'].clip(25, 550)
    df['haemoglobin'] = df['haemoglobin'].clip(3, 24)
    df['cholesterol'] = df['cholesterol'].clip(60, 550)
    
    # Programmatic targets mapping with a small amount of logical noise
    # Diabetes: 0=Normal (<100), 1=Prediabetic (100-125), 2=Diabetic (>=126)
    df['diabetes_class'] = df['glucose'].apply(lambda x: 0 if x < 100.0 else (1 if x < 126.0 else 2))
    
    # Cardio: 0=Normal (<200), 1=Borderline High (200-239), 2=High (>=240)
    df['cardio_class'] = df['cholesterol'].apply(lambda x: 0 if x < 200.0 else (1 if x < 240.0 else 2))
    
    # Anemia: 0=Normal (>=12.0), 1=Anemic (<12.0)
    df['anemia_class'] = df['haemoglobin'].apply(lambda x: 1 if x < 12.0 else 0)
    
    return df

def train_and_cache_models():
    """
    Trains the three Random Forest Classifiers and saves them as pickle files.
    """
    print("Generating synthetic clinical dataset...")
    df = generate_synthetic_data()
    
    features = ['age', 'glucose', 'haemoglobin', 'cholesterol']
    X = df[features]
    
    # 1. Diabetes Classifier
    y_diab = df['diabetes_class']
    X_train, X_test, y_train, y_test = train_test_split(X, y_diab, test_size=0.2, random_state=42)
    diab_model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    diab_model.fit(X_train, y_train)
    diab_acc = diab_model.score(X_test, y_test)
    
    # 2. Cardiovascular Classifier
    y_card = df['cardio_class']
    X_train, X_test, y_train, y_test = train_test_split(X, y_card, test_size=0.2, random_state=42)
    card_model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    card_model.fit(X_train, y_train)
    card_acc = card_model.score(X_test, y_test)
    
    # 3. Anemia Classifier
    y_anem = df['anemia_class']
    X_train, X_test, y_train, y_test = train_test_split(X, y_anem, test_size=0.2, random_state=42)
    anem_model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    anem_model.fit(X_train, y_train)
    anem_acc = anem_model.score(X_test, y_test)
    
    # Save models
    with open(DIABETES_MODEL_PATH, "wb") as f:
        pickle.dump(diab_model, f)
    with open(CARDIO_MODEL_PATH, "wb") as f:
        pickle.dump(card_model, f)
    with open(ANEMIA_MODEL_PATH, "wb") as f:
        pickle.dump(anem_model, f)
        
    print(f"ML Models trained and cached successfully.")
    print(f"Diabetes Model Accuracy: {diab_acc*100:.2f}%")
    print(f"Cardio Model Accuracy: {card_acc*100:.2f}%")
    print(f"Anemia Model Accuracy: {anem_acc*100:.2f}%")
    
    return {
        "diabetes_acc": diab_acc,
        "cardio_acc": card_acc,
        "anemia_acc": anem_acc
    }

def get_loaded_models():
    """
    Loads models from disk or triggers training if they do not exist.
    """
    if not (os.path.exists(DIABETES_MODEL_PATH) and 
            os.path.exists(CARDIO_MODEL_PATH) and 
            os.path.exists(ANEMIA_MODEL_PATH)):
        train_and_cache_models()
        
    with open(DIABETES_MODEL_PATH, "rb") as f:
        diab_model = pickle.load(f)
    with open(CARDIO_MODEL_PATH, "rb") as f:
        card_model = pickle.load(f)
    with open(ANEMIA_MODEL_PATH, "rb") as f:
        anem_model = pickle.load(f)
        
    return diab_model, card_model, anem_model

def get_model_metrics():
    """
    Returns simple training accuracies for display in the Model Studio.
    """
    df = generate_synthetic_data()
    features = ['age', 'glucose', 'haemoglobin', 'cholesterol']
    X = df[features]
    
    diab_model, card_model, anem_model = get_loaded_models()
    
    diab_acc = diab_model.score(X, df['diabetes_class'])
    card_acc = card_model.score(X, df['cardio_class'])
    anem_acc = anem_model.score(X, df['anemia_class'])
    
    return {
        "diabetes_acc": diab_acc,
        "cardio_acc": card_acc,
        "anemia_acc": anem_acc,
        "features": features,
        "importances": {
            "diabetes": diab_model.feature_importances_.tolist(),
            "cardio": card_model.feature_importances_.tolist(),
            "anemia": anem_model.feature_importances_.tolist()
        }
    }

def generate_remarks(dob_str, glucose, haemoglobin, cholesterol):
    """
    AI/ML Health API Inference Engine.
    Executes trained Random Forest models to predict risk scores, confidence, 
    and constructs a highly polished clinical remark stored in the database.
    """
    age = calculate_age(dob_str)
    
    try:
        diab_model, card_model, anem_model = get_loaded_models()
    except Exception as e:
        return f"Error loading clinical ML models: {str(e)}"
        
    # Standardize input for model inference: [age, glucose, haemoglobin, cholesterol]
    features_input = pd.DataFrame([[age, float(glucose), float(haemoglobin), float(cholesterol)]], 
                                  columns=['age', 'glucose', 'haemoglobin', 'cholesterol'])
    
    # 1. Diabetes Predictor
    diab_pred = int(diab_model.predict(features_input)[0])
    diab_probs = diab_model.predict_proba(features_input)[0]
    diab_conf = diab_probs[diab_pred] * 100
    
    # 2. Cardiovascular Predictor
    card_pred = int(card_model.predict(features_input)[0])
    card_probs = card_model.predict_proba(features_input)[0]
    card_conf = card_probs[card_pred] * 100
    
    # 3. Anemia Predictor
    anem_pred = int(anem_model.predict(features_input)[0])
    anem_probs = anem_model.predict_proba(features_input)[0]
    anem_conf = anem_probs[anem_pred] * 100

    # Build predictions segments
    findings = []
    recommendations = []
    
    # Evaluate Critical / Borderline biological indicators directly for immediate safety warnings
    is_hypo = float(glucose) < 70.0
    is_hyper = float(glucose) > 250.0
    
    # Diabetes risk segment
    if is_hypo:
        findings.append("CRITICAL: Hypoglycemia (glucose < 70 mg/dL)")
        recommendations.append("Consume fast-acting carbohydrates immediately and consult an emergency care professional.")
    elif diab_pred == 2:
        findings.append(f"Diabetes Risk: High Risk (ML Confidence: {diab_conf:.1f}%)")
        recommendations.append("Follow up with a primary care practitioner (PCP) to run a standard venous HbA1c test. Adopt a low-glycemic-index, high-fiber dietary plan.")
    elif diab_pred == 1:
        findings.append(f"Diabetes Risk: Prediabetic/Borderline (ML Confidence: {diab_conf:.1f}%)")
        recommendations.append("Engage in regular aerobic physical activities (150 mins/week) and manage carbohydrate portion sizes to improve insulin sensitivity.")
    else:
        findings.append(f"Diabetes Risk: Normal Range (ML Confidence: {diab_conf:.1f}%)")
        
    # Cardiovascular Risk segment
    if card_pred == 2:
        findings.append(f"Cardiovascular Risk: High Cholesterol (ML Confidence: {card_conf:.1f}%)")
        recommendations.append("Establish a lipid fraction panel check. Minimize saturated fat and trans-fat intake; integrate omega-3 fatty acids and soluble plant sterols.")
    elif card_pred == 1:
        findings.append(f"Cardiovascular Risk: Borderline Elevated (ML Confidence: {card_conf:.1f}%)")
        recommendations.append("Focus on cardiovascular health with high-density fiber, healthy monounsaturated lipids (olive oil, avocados), and routine blood pressure monitoring.")
    else:
        findings.append(f"Cardiovascular Risk: Desirable Range (ML Confidence: {card_conf:.1f}%)")
        
    # Anemia Risk segment
    if anem_pred == 1:
        findings.append(f"Hematological Risk: Anemia Detected (ML Confidence: {anem_conf:.1f}%)")
        recommendations.append("Obtain a complete blood count (CBC) and serum ferritin test. Focus on iron-rich nutritional intake (lean meats, legumes, spinach) coupled with Vitamin C to optimize absorption.")
    else:
        findings.append(f"Hematological Risk: Normal Haemoglobin (ML Confidence: {anem_conf:.1f}%)")
        
    # Additional high haemoglobin check
    if float(haemoglobin) > 17.5:
        findings.append("Hematological Risk: Elevated Haemoglobin (Erythrocytosis)")
        recommendations.append("Monitor hydration levels. Elevated red cell concentrations should be evaluated by a practitioner to rule out secondary polycythemia.")

    # Formulate highly structured report string
    remarks_str = "ML DIAGNOSTICS FINDINGS:\n"
    for i, finding in enumerate(findings, 1):
        remarks_str += f"{i}. {finding}\n"
        
    remarks_str += "\nCLINICAL RECOMMENDATIONS:\n"
    if recommendations:
        for i, rec in enumerate(recommendations, 1):
            remarks_str += f"- {rec}\n"
    else:
        remarks_str += "- General wellness parameters are in excellent ranges. Continue standard annual physical checkups and maintain active, balanced lifestyle patterns."
        
    return remarks_str
