# Aetheris MD — Flask Backend Server
# Created by Arnav Roy
# ──────────────────────────────────

import os
import yaml
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
from joblib import load

app = Flask(__name__)

# Load config
try:
    with open('./config.yaml', 'r') as f:
        config = yaml.safe_load(f)
except Exception as e:
    config = {
        'model_save_path': './saved_model/',
        'dataset': {
            'training_data_path': './dataset/training_data.csv'
        }
    }

MODEL_SAVE_PATH = config.get('model_save_path', './saved_model/')

# List of 132 symptoms used by the model
SYMPTOMS_LIST = [
    'itching', 'skin_rash', 'nodal_skin_eruptions', 'continuous_sneezing', 'shivering', 
    'chills', 'joint_pain', 'stomach_pain', 'acidity', 'ulcers_on_tongue', 
    'muscle_wasting', 'vomiting', 'burning_micturition', 'spotting_ urination', 'fatigue', 
    'weight_gain', 'anxiety', 'cold_hands_and_feets', 'mood_swings', 'weight_loss', 
    'restlessness', 'lethargy', 'patches_in_throat', 'irregular_sugar_level', 'cough', 
    'high_fever', 'sunken_eyes', 'breathlessness', 'sweating', 'dehydration', 
    'indigestion', 'headache', 'yellowish_skin', 'dark_urine', 'nausea', 
    'loss_of_appetite', 'pain_behind_the_eyes', 'back_pain', 'constipation', 'abdominal_pain', 
    'diarrhoea', 'mild_fever', 'yellow_urine', 'yellowing_of_eyes', 'acute_liver_failure', 
    'fluid_overload', 'swelling_of_stomach', 'swelled_lymph_nodes', 'malaise', 
    'blurred_and_distorted_vision', 'phlegm', 'throat_irritation', 'redness_of_eyes', 
    'sinus_pressure', 'runny_nose', 'congestion', 'chest_pain', 'weakness_in_limbs', 
    'fast_heart_rate', 'pain_during_bowel_movements', 'pain_in_anal_region', 'bloody_stool', 
    'irritation_in_anus', 'neck_pain', 'dizziness', 'cramps', 'bruising', 
    'obesity', 'swollen_legs', 'swollen_blood_vessels', 'puffy_face_and_eyes', 
    'enlarged_thyroid', 'brittle_nails', 'swollen_extremeties', 'excessive_hunger', 
    'extra_marital_contacts', 'drying_and_tingling_lips', 'slurred_speech', 'knee_pain', 
    'hip_joint_pain', 'muscle_weakness', 'stiff_neck', 'swelling_joints', 'movement_stiffness', 
    'spinning_movements', 'loss_of_balance', 'unsteadiness', 'weakness_of_one_body_side', 
    'loss_of_smell', 'bladder_discomfort', 'foul_smell_of urine', 'continuous_feel_of_urine', 
    'passage_of_gases', 'internal_itching', 'toxic_look_(typhos)', 'depression', 
    'irritability', 'muscle_pain', 'altered_sensorium', 'red_spots_over_body', 'belly_pain', 
    'abnormal_menstruation', 'dischromic _patches', 'watering_from_eyes', 'increased_appetite', 
    'polyuria', 'family_history', 'mucoid_sputum', 'rusty_sputum', 'lack_of_concentration', 
    'visual_disturbances', 'receiving_blood_transfusion', 'receiving_unsterile_injections', 
    'coma', 'stomach_bleeding', 'distention_of_abdomen', 'history_of_alcohol_consumption', 
    'fluid_overload.1', 'blood_in_sputum', 'prominent_veins_on_calf', 'palpitations', 
    'painful_walking', 'pus_filled_pimples', 'blackheads', 'scurring', 
    'skin_peeling', 'silver_like_dusting', 'small_dents_in_nails', 'inflammatory_nails', 
    'blister', 'red_sore_around_nose', 'yellow_crust_ooze'
]

# Map of clean symptom names for frontend display
def get_clean_symptoms():
    clean_symptoms = []
    for symptom in SYMPTOMS_LIST:
        # Format the name cleanly for presentation
        clean_name = symptom.replace('_', ' ').replace(' .', '.').replace('  ', ' ').strip().title()
        # Clean specific anomalies
        if clean_name.endswith('.1'):
            clean_name = clean_name[:-2] + " (secondary)"
        clean_symptoms.append({
            'key': symptom,
            'display': clean_name
        })
    return clean_symptoms

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/symptoms', methods=['GET'])
def get_symptoms():
    return jsonify(get_clean_symptoms())

@app.route('/api/models', methods=['GET'])
def get_models():
    return jsonify([
        {'key': 'random_forest', 'name': 'Random Forest Classifier (Recommended)'},
        {'key': 'decision_tree', 'name': 'Decision Tree Classifier'},
        {'key': 'mnb', 'name': 'Naive Bayes Classifier'},
        {'key': 'gradient_boost', 'name': 'Gradient Boosting Classifier'}
    ])

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json or {}
        selected_symptoms = data.get('symptoms', [])
        model_name = data.get('model', 'random_forest')
        
        # Load the selected model
        model_file = os.path.join(MODEL_SAVE_PATH, f"{model_name}.joblib")
        if not os.path.exists(model_file):
            return jsonify({
                'error': f"Model '{model_name}' not found. Please train models by running main.py first."
            }), 404
            
        clf = load(model_file)
        
        # Create input features vector (132 values, 1 for active symptom, 0 otherwise)
        symptoms_dict = {s: 0 for s in SYMPTOMS_LIST}
        for s in selected_symptoms:
            if s in symptoms_dict:
                symptoms_dict[s] = 1
        
        # Build DataFrame for prediction matching the training feature structure
        df_test = pd.DataFrame(columns=SYMPTOMS_LIST)
        df_test.loc[0] = np.array(list(symptoms_dict.values()))
        
        # Predict disease
        result = clf.predict(df_test)
        predicted_disease = str(result[0])
        
        # Generate some additional mock/educational info about the disease for a premium UI feel
        # Note: In a real app, this would be a database lookup
        disease_info = get_disease_details(predicted_disease)
        
        return jsonify({
            'success': True,
            'disease': predicted_disease,
            'description': disease_info['description'],
            'precautions': disease_info['precautions'],
            'severity': disease_info['severity']
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def get_disease_details(disease):
    # Educational database of general disease descriptions & precautions
    database = {
        'Fungal infection': {
            'description': 'A skin disease caused by a fungus. Common types include athlete\'s foot, jock itch, and ringworm.',
            'precautions': ['Keep skin clean and dry', 'Wear loose-fitting clothing', 'Do not scratch the affected area', 'Use antifungal cream as directed'],
            'severity': 'Mild'
        },
        'Allergy': {
            'description': 'A condition in which the immune system reacts abnormally to a foreign substance.',
            'precautions': ['Identify and avoid allergens', 'Keep windows closed during high pollen seasons', 'Take antihistamines if prescribed', 'Use air purifiers'],
            'severity': 'Mild to Moderate'
        },
        'GERD': {
            'description': 'Gastroesophageal reflux disease is a digestive disorder that occurs when acidic stomach juices back up into the esophagus.',
            'precautions': ['Avoid trigger foods (spicy, fatty)', 'Eat smaller meals', 'Do not lie down immediately after eating', 'Elevate the head of your bed'],
            'severity': 'Moderate'
        },
        'Chronic cholestasis': {
            'description': 'A condition where the flow of bile from the liver is slowed or blocked over a long period.',
            'precautions': ['Follow a low-fat diet', 'Avoid alcohol completely', 'Consult a gastroenterologist', 'Monitor liver enzyme levels'],
            'severity': 'Severe'
        },
        'Drug Reaction': {
            'description': 'An adverse, unintended reaction to a medication or drug.',
            'precautions': ['Stop taking the suspected drug immediately', 'Contact your healthcare provider', 'Seek emergency care for breathing difficulties', 'Keep a list of known drug allergies'],
            'severity': 'Moderate to Severe'
        },
        'Peptic ulcer disease': {
            'description': 'Sores that develop on the lining of the stomach, lower esophagus, or small intestine.',
            'precautions': ['Avoid NSAID painkillers like ibuprofen', 'Limit caffeine and alcohol', 'Eat smaller, frequent meals', 'Reduce stress levels'],
            'severity': 'Moderate'
        },
        'AIDS': {
            'description': 'Acquired immunodeficiency syndrome is a chronic, potentially life-threatening condition caused by HIV.',
            'precautions': ['Adhere strictly to Antiretroviral Therapy (ART)', 'Practice safe physical precautions', 'Prevent opportunistic infections', 'Maintain regular medical consults'],
            'severity': 'Critical'
        },
        'Diabetes': {
            'description': 'A chronic disease that occurs when the pancreas does not produce enough insulin or when the body cannot effectively use it.',
            'precautions': ['Monitor blood glucose levels regularly', 'Maintain a low-sugar, high-fiber diet', 'Engage in regular physical activity', 'Take insulin or medication as prescribed'],
            'severity': 'Chronic'
        },
        'Gastroenteritis': {
            'description': 'An intestinal infection marked by diarrhea, cramps, nausea, vomiting, and fever (often called stomach flu).',
            'precautions': ['Stay well-hydrated with oral rehydration solutions', 'Eat bland foods (BRAT diet)', 'Wash hands frequently', 'Rest thoroughly'],
            'severity': 'Moderate'
        },
        'Bronchial Asthma': {
            'description': 'A condition in which a person\'s airways become inflamed, narrow and swelled, and produce extra mucus, making it difficult to breathe.',
            'precautions': ['Keep a rescue inhaler nearby at all times', 'Avoid known asthma triggers (smoke, dust)', 'Monitor lung function with a peak flow meter', 'Follow a long-term controller plan'],
            'severity': 'Moderate to Severe'
        },
        'Hypertension': {
            'description': 'A condition in which the force of the blood against the artery walls is too high (high blood pressure).',
            'precautions': ['Reduce sodium/salt intake', 'Exercise regularly (30 mins a day)', 'Manage stress through meditation/relaxation', 'Take antihypertensive drugs as prescribed'],
            'severity': 'Chronic / Moderate'
        },
        'Migraine': {
            'description': 'A neurological condition that can cause multiple symptoms, most notably intense, throbbing headaches on one side of the head.',
            'precautions': ['Rest in a quiet, dark room', 'Apply a cold compress to your forehead', 'Avoid trigger foods (caffeine, aged cheeses)', 'Maintain a consistent sleep schedule'],
            'severity': 'Moderate'
        },
        'Cervical spondylosis': {
            'description': 'Age-related wear and tear affecting the spinal disks in your neck.',
            'precautions': ['Maintain good posture', 'Do gentle neck exercises/stretches', 'Use an ergonomic chair and supportive pillow', 'Avoid carrying heavy loads on shoulders'],
            'severity': 'Chronic / Moderate'
        },
        'Paralysis (brain hemorrhage)': {
            'description': 'Loss of voluntary muscle function in one or more parts of the body, often caused by bleeding inside the brain.',
            'precautions': ['Seek immediate emergency medical attention', 'Monitor blood pressure strictly', 'Undergo physical therapy', 'Adopt a heart-healthy diet'],
            'severity': 'Critical'
        },
        'Jaundice': {
            'description': 'A yellow coloring of the skin and eyes caused by high levels of bilirubin in the blood.',
            'precautions': ['Get plenty of bed rest', 'Drink plenty of warm water', 'Avoid oily and heavy foods', 'Consult a physician immediately for liver function tests'],
            'severity': 'Moderate to Severe'
        },
        'Malaria': {
            'description': 'A disease caused by a plasmodium parasite, transmitted by the bite of infected mosquitoes.',
            'precautions': ['Take prescribed antimalarial medications', 'Use mosquito nets and insect repellent', 'Avoid water stagnation near home', 'Wear protective long-sleeve clothing'],
            'severity': 'Severe'
        },
        'Chicken pox': {
            'description': 'A highly contagious viral infection causing an itchy, blister-like rash on the skin.',
            'precautions': ['Do not scratch the blisters to prevent scarring/infection', 'Take cool baths with baking soda or colloidal oatmeal', 'Isolate from others until all spots crust over', 'Keep fingernails trimmed short'],
            'severity': 'Moderate'
        },
        'Dengue': {
            'description': 'A mosquito-borne viral disease occurring in tropical and subtropical areas, causing severe flu-like symptoms.',
            'precautions': ['Drink fluids to prevent dehydration', 'Take paracetamol for pain/fever (avoid aspirin/ibuprofen)', 'Rest completely', 'Use mosquito repellents and nets'],
            'severity': 'Severe'
        },
        'Typhoid': {
            'description': 'A bacterial infection caused by Salmonella typhi, spread through contaminated food and water.',
            'precautions': ['Complete the full course of prescribed antibiotics', 'Drink only boiled or bottled water', 'Eat hot, freshly cooked foods', 'Maintain rigorous personal hygiene'],
            'severity': 'Severe'
        },
        'hepatitis A': {
            'description': 'A highly contagious liver infection caused by the hepatitis A virus.',
            'precautions': ['Get adequate rest', 'Eat small, high-calorie meals', 'Avoid alcohol entirely', 'Practice thorough hand washing'],
            'severity': 'Moderate'
        },
        'Hepatitis B': {
            'description': 'A severe liver infection caused by the hepatitis B virus, which can become chronic.',
            'precautions': ['Consult a specialist for antiviral treatment', 'Do not share personal items (razors, toothbrushes)', 'Avoid alcohol and liver-taxing medications', 'Get vaccinated if not already infected'],
            'severity': 'Severe / Chronic'
        },
        'Hepatitis C': {
            'description': 'An infection caused by the hepatitis C virus that attacks the liver and leads to inflammation.',
            'precautions': ['Consult a physician for modern direct-acting antivirals', 'Avoid alcohol completely', 'Prevent blood-to-blood contact', 'Undergo regular liver health monitoring'],
            'severity': 'Severe / Chronic'
        },
        'Hepatitis D': {
            'description': 'A liver inflammation caused by the hepatitis D virus, which occurs only in people who are also infected with hepatitis B.',
            'precautions': ['Manage underlying Hepatitis B', 'Follow up regularly with a hepatologist', 'Avoid alcohol', 'Maintain a healthy lifestyle to support liver function'],
            'severity': 'Severe'
        },
        'Hepatitis E': {
            'description': 'A liver disease caused by the hepatitis E virus, usually transmitted through contaminated drinking water.',
            'precautions': ['Ensure access to safe, clean drinking water', 'Rest and allow the body to recover', 'Eat nutritious foods', 'Avoid alcohol'],
            'severity': 'Moderate'
        },
        'Alcoholic hepatitis': {
            'description': 'Liver inflammation caused by drinking excessive amounts of alcohol.',
            'precautions': ['Stop drinking alcohol completely and permanently', 'Follow a high-protein, nutrient-rich diet', 'Consult a hepatologist', 'Take prescribed vitamins and supplements'],
            'severity': 'Severe'
        },
        'Tuberculosis': {
            'description': 'A potentially serious infectious disease that mainly affects the lungs, caused by Mycobacterium tuberculosis.',
            'precautions': ['Complete the full 6-to-9 month course of antibiotics', 'Wear a mask to prevent spreading active TB', 'Ensure good ventilation in living spaces', 'Get adequate nutrition and rest'],
            'severity': 'Severe'
        },
        'Common Cold': {
            'description': 'A viral infection of your nose and throat (upper respiratory tract).',
            'precautions': ['Stay hydrated with warm fluids', 'Get plenty of rest', 'Use saline nasal drops', 'Wash hands frequently'],
            'severity': 'Mild'
        },
        'Pneumonia': {
            'description': 'An infection that inflames air sacs in one or both lungs, which may fill with fluid or pus.',
            'precautions': ['Take prescribed antibiotics or antivirals', 'Get plenty of bed rest', 'Drink fluids to help loosen chest mucus', 'Seek immediate care for chest pain or breathing difficulty'],
            'severity': 'Severe'
        },
        'Dimorphic hemmorhoids(piles)': {
            'description': 'Swollen veins in your anus and lower rectum, similar to varicose veins.',
            'precautions': ['Eat high-fiber foods (fruits, vegetables, grains)', 'Drink plenty of water daily', 'Avoid straining during bowel movements', 'Take warm sitz baths'],
            'severity': 'Moderate'
        },
        'Heart attack': {
            'description': 'A medical emergency where flow of blood to the heart is blocked, causing tissue damage.',
            'precautions': ['Seek immediate emergency medical care (call 911 / emergency line)', 'Take aspirin immediately if advised by emergency services', 'Adopt a low-fat, low-sodium diet long-term', 'Engage in monitored cardiac rehab'],
            'severity': 'Critical'
        },
        'Varicose veins': {
            'description': 'Gnarled, enlarged veins, most commonly appearing in the legs and feet.',
            'precautions': ['Avoid standing or sitting for long periods', 'Elevate legs when resting', 'Wear compression stockings', 'Exercise regularly to improve circulation'],
            'severity': 'Moderate'
        },
        'Hypothyroidism': {
            'description': 'A condition in which the thyroid gland doesn\'t produce enough thyroid hormone.',
            'precautions': ['Take daily thyroid hormone replacement medication', 'Get regular thyroid-stimulating hormone (TSH) tests', 'Maintain a balanced, nutrient-rich diet', 'Manage fatigue levels'],
            'severity': 'Chronic'
        },
        'Hyperthyroidism': {
            'description': 'The overproduction of a hormone by the butterfly-shaped gland in the neck (thyroid).',
            'precautions': ['Take prescribed antithyroid drugs or beta-blockers', 'Monitor thyroid hormone levels', 'Limit dietary iodine intake', 'Ensure adequate calcium and vitamin D intake'],
            'severity': 'Chronic / Moderate'
        },
        'Hypoglycemia': {
            'description': 'An abnormally low level of blood sugar (glucose), typically below 70 mg/dL.',
            'precautions': ['Consume 15 grams of fast-acting sugar immediately (e.g. juice, candy)', 'Recheck blood sugar in 15 minutes', 'Eat a balanced meal once sugar normalizes', 'Carry emergency glucose tablets'],
            'severity': 'Moderate to Severe'
        },
        'Osteoarthristis': {
            'description': 'A type of arthritis that occurs when flexible tissue at the ends of bones wears down.',
            'precautions': ['Engage in low-impact exercises (swimming, cycling)', 'Maintain a healthy weight to reduce joint stress', 'Apply hot or cold compresses', 'Use supportive joint braces'],
            'severity': 'Chronic'
        },
        'Arthritis': {
            'description': 'Inflammation of one or more joints, causing pain and stiffness that can worsen with age.',
            'precautions': ['Participate in physical therapy', 'Maintain an anti-inflammatory diet', 'Do gentle regular stretching', 'Take prescribed anti-inflammatory medications'],
            'severity': 'Chronic'
        },
        '(vertigo) Paroymsal  Positional Vertigo': {
            'description': 'A disorder of the inner ear characterized by episodes of feeling like you or your surroundings are spinning.',
            'precautions': ['Perform Canalith repositioning maneuvers (Epley maneuver)', 'Avoid sudden head movements', 'Sit down immediately when feeling dizzy', 'Avoid driving during episodes'],
            'severity': 'Moderate'
        },
        'Acne': {
            'description': 'A skin condition that occurs when hair follicles become plugged with oil and dead skin cells.',
            'precautions': ['Wash face gently twice a day with mild cleanser', 'Avoid touching or popping pimples', 'Use non-comedogenic cosmetics', 'Limit dairy and high-glycemic foods'],
            'severity': 'Mild'
        },
        'Urinary tract infection': {
            'description': 'An infection in any part of the urinary system, including kidneys, bladder, or urethra.',
            'precautions': ['Drink plenty of water to flush out bacteria', 'Urinate immediately after physical intercourse', 'Wipe from front to back', 'Take the full course of prescribed antibiotics'],
            'severity': 'Moderate'
        },
        'Psoriasis': {
            'description': 'A condition in which skin cells build up rapidly, forming itchy, dry patches and scales.',
            'precautions': ['Keep skin well-moisturized', 'Avoid known skin triggers (stress, skin injuries)', 'Get a safe amount of sunlight', 'Apply topical treatments as prescribed'],
            'severity': 'Chronic'
        },
        'Impetigo': {
            'description': 'A highly contagious skin infection that causes red sores, mainly on the face of infants and children.',
            'precautions': ['Apply topical antibiotic ointment', 'Gently wash infected areas with soap and water', 'Wash linens and towels of the infected person separately', 'Keep fingernails short'],
            'severity': 'Moderate'
        }
    }
    
    # Return matched disease details or a default structure
    return database.get(disease, {
        'description': 'A health condition requiring evaluation by a medical professional.',
        'precautions': ['Schedule an appointment with your primary care doctor', 'Keep track of all your symptoms', 'Rest and drink plenty of fluids', 'Seek emergency care if symptoms become severe'],
        'severity': 'Unknown - Consult Doctor'
    })

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
