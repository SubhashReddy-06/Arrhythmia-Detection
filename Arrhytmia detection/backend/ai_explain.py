from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

def explain_prediction(arrhythmia_type, confidence, all_predictions):
    """
    Use OpenAI to generate a detailed explanation of the arrhythmia prediction.
    """
    prompt = f"""
    You are a medical AI assistant specializing in cardiology. Explain the following ECG arrhythmia prediction in simple, understandable language for both medical professionals and patients.

    Prediction Details:
    - Detected Arrhythmia: {arrhythmia_type}
    - Confidence Level: {confidence:.2%}
    - All Probabilities: {all_predictions}

    Please provide:
    1. A brief explanation of what this arrhythmia means
    2. Potential symptoms a patient might experience
    3. Recommended next steps (consultation, monitoring, etc.)
    4. Risk level assessment
    5. Treatment suggestions including medications and procedures
    6. Any lifestyle modifications that might help

    IMPORTANT: Include specific drug names and treatment approaches commonly used for this condition. Always emphasize that this is general information and patients should consult healthcare professionals for personalized treatment plans.

    Keep the explanation professional, empathetic, and encouraging. Emphasize that this is AI analysis and should be confirmed by a healthcare professional.
    """

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful cardiology AI assistant."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=500,
            temperature=0.7
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        # Fallback explanation when OpenAI is unavailable
        return generate_fallback_explanation(arrhythmia_type, confidence, all_predictions)

def generate_health_report(predictions_history):
    """
    Generate a comprehensive health report based on multiple predictions.
    """
    prompt = f"""
    Based on the following ECG analysis history, generate a comprehensive health report:

    Prediction History:
    {predictions_history}

    Please structure the report with:
    1. Summary of findings
    2. Trends observed
    3. Recommendations
    4. When to seek immediate medical attention
    5. Preventive measures

    Make it patient-friendly and professional.
    """

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a cardiology report generator."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=800,
            temperature=0.6
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return "Unable to generate health report. Please consult a healthcare professional for comprehensive analysis."

def answer_medical_question(question, context=""):
    """
    Answer general questions about arrhythmias and heart health.
    """
    prompt = f"""
    Answer the following question about heart health and arrhythmias. Be informative, accurate, and emphasize consulting healthcare professionals.

    Question: {question}
    Context: {context}

    Provide a clear, concise answer.
    """

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a knowledgeable assistant for heart health questions."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=300,
            temperature=0.5
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return generate_fallback_answer(question)

def generate_fallback_explanation(arrhythmia_type, confidence, all_predictions):
    """
    Generate a basic explanation when AI service is unavailable
    """
    explanations = {
        "Normal Sinus Rhythm (N)": """
        **Normal Heart Rhythm Detected**

        Your ECG shows a normal sinus rhythm, which is the healthy, regular heartbeat pattern. This indicates your heart's electrical system is functioning properly.

        **What this means:** Regular heart rate between 60-100 BPM with consistent rhythm.
        **Symptoms:** Usually asymptomatic (no symptoms).
        **Next steps:** Continue healthy lifestyle. Regular check-ups recommended.
        **Risk level:** Low - this is normal heart function.
        **Treatment:** No specific treatment needed. Maintain healthy lifestyle.
        """,

        "Atrial Fibrillation (AF)": """
        **Atrial Fibrillation Detected**

        Your ECG shows irregular atrial contractions, a common heart rhythm disorder.

        **What this means:** The heart's upper chambers beat irregularly and sometimes rapidly.
        **Symptoms:** Palpitations, fatigue, shortness of breath, dizziness.
        **Next steps:** Consult cardiologist immediately. May need anticoagulation therapy.
        **Risk level:** Moderate to High - increases stroke risk.
        **Treatment Suggestions:**
        • Rate control: Beta-blockers (metoprolol, atenolol) or calcium channel blockers (diltiazem)
        • Rhythm control: Antiarrhythmic drugs (amiodarone, flecainide) if cardioversion needed
        • Anticoagulation: Blood thinners (warfarin, dabigatran, rivaroxaban) to prevent stroke
        • Lifestyle: Limit caffeine, alcohol, stress management
        """,

        "Supraventricular Tachycardia (SVT)": """
        **Supraventricular Tachycardia Detected**

        Your ECG indicates a fast heart rate originating above the heart's ventricles.

        **What this means:** Heart rate exceeds 100 BPM, originating from above the ventricles.
        **Symptoms:** Sudden rapid heartbeat, palpitations, chest discomfort.
        **Next steps:** Consult cardiologist. May require medication or ablation.
        **Risk level:** Moderate - usually not immediately life-threatening.
        **Treatment Suggestions:**
        • Acute episodes: Vagal maneuvers, adenosine injection
        • Prevention: Beta-blockers (propranolol, metoprolol) or calcium channel blockers
        • Antiarrhythmic: Flecainide or propafenone for recurrent episodes
        • Catheter ablation: Curative procedure for frequent episodes
        """,

        "Ventricular Tachycardia (VT)": """
        **Ventricular Tachycardia Detected**

        Your ECG shows a dangerous fast rhythm originating from the heart's ventricles.

        **What this means:** Very fast heart rate (over 100 BPM) from the lower chambers.
        **Symptoms:** Dizziness, fainting, chest pain, cardiac arrest risk.
        **Next steps:** SEEK IMMEDIATE MEDICAL ATTENTION. This is a medical emergency.
        **Risk level:** HIGH - can lead to cardiac arrest.
        **Treatment Suggestions (Emergency):**
        • Immediate: CPR if unconscious, defibrillation if available
        • Antiarrhythmic: Amiodarone or lidocaine for stabilization
        • Beta-blockers: For long-term prevention
        • ICD implantation: Implantable cardioverter-defibrillator for high-risk patients
        • Catheter ablation: To eliminate the arrhythmia source
        """,

        "Bradycardia (BR)": """
        **Bradycardia Detected**

        Your ECG shows an abnormally slow heart rate.

        **What this means:** Heart rate below 60 BPM.
        **Symptoms:** Fatigue, dizziness, fainting, shortness of breath.
        **Next steps:** Consult cardiologist. May need pacemaker if severe.
        **Risk level:** Moderate - depends on severity and symptoms.
        **Treatment Suggestions:**
        • Mild cases: Monitor only, no specific medication
        • Symptomatic: Atropine for acute episodes
        • Pacemaker: Permanent implantation for persistent symptomatic bradycardia
        • Address underlying causes: Thyroid issues, medications, sleep apnea
        • Avoid: Certain medications that slow heart rate (beta-blockers, calcium blockers)
        """
    }

    base_explanation = explanations.get(arrhythmia_type, f"**{arrhythmia_type} Detected**\n\nAI analysis indicates this arrhythmia pattern. Please consult a healthcare professional for proper diagnosis.")

    return f"""{base_explanation}

**AI Confidence:** {confidence:.1%}
**All Predictions:** {', '.join([f"{k}: {v:.1%}" for k, v in all_predictions.items()])}

*This is an AI-generated analysis for educational purposes. Always consult qualified healthcare professionals for medical advice and treatment.*"""

def generate_treatment_suggestions(arrhythmia_type, patient_info=None):
    """
    Generate treatment suggestions for a specific arrhythmia type
    """
    prompt = f"""
    Provide treatment suggestions for {arrhythmia_type} arrhythmia. Include:

    1. First-line medications with typical dosages
    2. Alternative medications if first-line fails
    3. Procedural interventions (ablation, device implantation)
    4. Lifestyle modifications
    5. Monitoring recommendations
    6. When to seek emergency care

    Patient context: {patient_info if patient_info else 'General adult patient'}

    Format as structured recommendations. Always include strong disclaimers about consulting healthcare professionals.
    """

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a cardiology treatment advisor providing evidence-based recommendations."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=600,
            temperature=0.3
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return generate_fallback_treatment_suggestions(arrhythmia_type)

def generate_fallback_treatment_suggestions(arrhythmia_type):
    """
    Generate basic treatment suggestions when AI service is unavailable
    """
    suggestions = {
        "Normal Sinus Rhythm (N)": """
        **Treatment for Normal Sinus Rhythm**

        No specific treatment is needed for normal heart rhythm. Focus on prevention:

        **Lifestyle Recommendations:**
        • Regular exercise (150 minutes moderate activity per week)
        • Heart-healthy diet (Mediterranean or DASH diet)
        • Maintain healthy weight
        • Don't smoke
        • Limit alcohol to moderate levels
        • Manage stress and get adequate sleep

        **Monitoring:**
        • Annual physical exams
        • Blood pressure checks
        • Cholesterol screening as recommended
        """,

        "Atrial Fibrillation (AF)": """
        **Treatment for Atrial Fibrillation**

        **Rate Control Medications:**
        • Beta-blockers: Metoprolol (25-100mg twice daily) or Atenolol (25-100mg daily)
        • Calcium channel blockers: Diltiazem (120-360mg daily)

        **Rhythm Control Medications:**
        • Flecainide (50-150mg twice daily) or Propafenone (150-300mg twice daily)
        • Amiodarone (200mg daily after loading dose)

        **Anticoagulation (Stroke Prevention):**
        • Direct oral anticoagulants: Apixaban (5mg twice daily) or Rivaroxaban (20mg daily)
        • Warfarin (dose adjusted by INR, typically 2.5-7.5mg daily)

        **Procedures:**
        • Electrical cardioversion
        • Catheter ablation
        • Left atrial appendage closure

        **Lifestyle:**
        • Limit caffeine and alcohol
        • Weight management
        • Sleep apnea treatment if present
        """,

        "Supraventricular Tachycardia (SVT)": """
        **Treatment for Supraventricular Tachycardia**

        **Acute Episode Management:**
        • Vagal maneuvers (Valsalva, carotid massage)
        • Adenosine (6mg IV bolus, repeat if needed)

        **Preventive Medications:**
        • Beta-blockers: Propranolol (10-40mg 3-4 times daily)
        • Calcium channel blockers: Verapamil (80-120mg 3 times daily)
        • Antiarrhythmics: Flecainide (50-150mg twice daily)

        **Procedures:**
        • Catheter ablation (cure rate >95%)

        **Lifestyle:**
        • Avoid triggers (caffeine, alcohol, stress)
        • Regular exercise
        • Stress management techniques
        """,

        "Ventricular Tachycardia (VT)": """
        **Treatment for Ventricular Tachycardia**

        **Emergency Treatment:**
        • CPR if unconscious
        • Defibrillation if pulseless
        • Antiarrhythmics: Amiodarone (150mg IV bolus) or Lidocaine (1-1.5mg/kg IV)

        **Long-term Prevention:**
        • Beta-blockers: Carvedililol (6.25-25mg twice daily)
        • Antiarrhythmics: Amiodarone (200mg daily) or Sotalol (80-160mg twice daily)

        **Device Therapy:**
        • Implantable cardioverter-defibrillator (ICD)
        • Cardiac resynchronization therapy (CRT) if heart failure present

        **Procedures:**
        • Catheter ablation
        • Coronary revascularization if ischemia present

        **Lifestyle:**
        • Avoid QT-prolonging medications
        • Treat underlying heart disease
        • Regular cardiology follow-up
        """,

        "Bradycardia (BR)": """
        **Treatment for Bradycardia**

        **Acute Treatment (Symptomatic):**
        • Atropine (0.5-1mg IV every 3-5 minutes)
        • Temporary pacing if unresponsive to atropine

        **Chronic Treatment:**
        • Permanent pacemaker implantation for symptomatic bradycardia
        • No medications typically needed for asymptomatic bradycardia

        **Address Underlying Causes:**
        • Thyroid hormone replacement if hypothyroidism
        • Discontinue offending medications (beta-blockers, calcium blockers)
        • Treat sleep apnea if present

        **Lifestyle:**
        • Regular exercise (avoid overtraining)
        • Adequate hydration
        • Monitor for symptoms
        """
    }

    return suggestions.get(arrhythmia_type, f"""
    **General Treatment Recommendations for {arrhythmia_type}**

    Please consult a cardiologist for specific treatment recommendations. Treatment depends on:
    • Severity of symptoms
    • Underlying heart conditions
    • Overall health status
    • Response to previous treatments

    **General Principles:**
    • Regular cardiology follow-up
    • Lifestyle modifications
    • Medication management
    • Possible procedures or device implantation

    Always seek immediate medical attention for concerning symptoms.
    """)