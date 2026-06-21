from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS
import numpy as np
from tensorflow.keras.models import load_model
import os
import json
from datetime import datetime
from model import get_arrhythmia_name, ARRHYTHMIA_CLASSES, detect_anomaly
from utils import normalize_signals
from ai_explain import explain_prediction, generate_health_report, answer_medical_question, generate_treatment_suggestions
import traceback

app = Flask(__name__, template_folder='../frontend', static_folder='../frontend', static_url_path='/static')
CORS(app)

# ---------------------------------------------------
# Global variables
# ---------------------------------------------------
model = None
model_loaded = False
autoencoder = None
autoencoder_loaded = False
TARGET_LENGTH = 1000
NUM_LEADS = 12


# ---------------------------------------------------
# Load model
# ---------------------------------------------------
def load_trained_model():
    global model, model_loaded, autoencoder, autoencoder_loaded

    try:
        model_path = os.path.join(os.path.dirname(__file__), 'arrhythmia_model.h5')
        autoencoder_path = os.path.join(os.path.dirname(__file__), 'autoencoder_model.h5')

        if os.path.exists(model_path):
            model = load_model(model_path)
            model_loaded = True
            print("✓ Arrhythmia model loaded successfully")
        else:
            print("✗ Arrhythmia model file not found:", model_path)

        if os.path.exists(autoencoder_path):
            autoencoder = load_model(autoencoder_path)
            autoencoder_loaded = True
            print("✓ Autoencoder model loaded successfully")
        else:
            print("✗ Autoencoder model file not found:", autoencoder_path)

        return model_loaded or autoencoder_loaded

    except Exception as e:
        print("✗ Error loading models:", e)
        return False


# ---------------------------------------------------
# ECG preprocessing helper
# ---------------------------------------------------
def preprocess_ecg_input(ecg_data):
    """
    Input expected shape:
    (12, seq_length)
    Converts to:
    (1, 1000, 12)
    """
    ecg_data = np.array(ecg_data, dtype=np.float32)

    # Validate leads
    if ecg_data.shape[0] != NUM_LEADS:
        raise ValueError(f"Expected {NUM_LEADS} leads, got {ecg_data.shape[0]}")

    # Convert (12, seq_len) → (seq_len, 12)
    ecg_data = ecg_data.T

    # Pad / truncate to TARGET_LENGTH
    if ecg_data.shape[0] < TARGET_LENGTH:
        pad_width = ((0, TARGET_LENGTH - ecg_data.shape[0]), (0, 0))
        ecg_data = np.pad(ecg_data, pad_width, mode='constant')
    else:
        ecg_data = ecg_data[:TARGET_LENGTH, :]

    # Add batch dimension
    ecg_data = np.expand_dims(ecg_data, axis=0)

    # Normalize
    ecg_data = normalize_signals(ecg_data)

    return ecg_data


# ---------------------------------------------------
# Health Check
# ---------------------------------------------------
@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_loaded,
        'autoencoder_loaded': autoencoder_loaded,
        'timestamp': datetime.now().isoformat()
    }), 200


# ---------------------------------------------------
# Model Info
# ---------------------------------------------------
@app.route('/api/model-info', methods=['GET'])
def get_model_info():
    return jsonify({
        'model_status': 'loaded' if model_loaded else 'not_loaded',
        'input_shape': (TARGET_LENGTH, NUM_LEADS),
        'output_classes': ARRHYTHMIA_CLASSES,
        'num_classes': len(ARRHYTHMIA_CLASSES)
    }), 200


# ---------------------------------------------------
# Single Prediction
# ---------------------------------------------------
@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        if not model_loaded:
            return jsonify({'error': 'Model not loaded'}), 503

        data = request.json

        if not data or 'ecg_data' not in data:
            return jsonify({'error': 'Missing ecg_data field'}), 400

        ecg_input = preprocess_ecg_input(data['ecg_data'])

        predictions = model.predict(ecg_input, verbose=0)
        pred_class = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][pred_class])

        # Anomaly detection
        anomaly_detected = False
        anomaly_score = 0.0
        if autoencoder_loaded:
            anomaly_detected, anomaly_score = detect_anomaly(ecg_input[0], autoencoder)

        # Generate AI explanation
        ai_explanation = explain_prediction(
            get_arrhythmia_name(pred_class),
            confidence,
            {get_arrhythmia_name(i): float(predictions[0][i]) for i in range(len(ARRHYTHMIA_CLASSES))}
        )

        response = {
            'predicted_class': pred_class,
            'predicted_arrhythmia': get_arrhythmia_name(pred_class),
            'confidence': confidence,
            'all_predictions': {
                get_arrhythmia_name(i): float(predictions[0][i])
                for i in range(len(ARRHYTHMIA_CLASSES))
            },
            'anomaly_detected': anomaly_detected,
            'anomaly_score': float(anomaly_score),
            'ai_explanation': ai_explanation,
            'timestamp': datetime.now().isoformat()
        }

        return jsonify(response), 200

    except Exception as e:
        print("Prediction error:", e)
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# ---------------------------------------------------
# Treatment Suggestions
# ---------------------------------------------------
@app.route('/api/treatment-suggestions', methods=['GET', 'POST'])
def handle_treatment_suggestions():
    try:
        data = request.json
        if not data or 'arrhythmia_type' not in data:
            return jsonify({'error': 'Missing arrhythmia_type field'}), 400

        arrhythmia_type = data['arrhythmia_type']
        patient_info = data.get('patient_info', {})

        suggestions = generate_treatment_suggestions(arrhythmia_type, patient_info)

        return jsonify({
            'arrhythmia_type': arrhythmia_type,
            'treatment_suggestions': suggestions,
            'disclaimer': 'This is general information only. Always consult a healthcare professional for personalized medical advice.',
            'timestamp': datetime.now().isoformat()
        }), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ---------------------------------------------------
# Batch Prediction
# ---------------------------------------------------
@app.route('/api/predict-batch', methods=['POST'])
def predict_batch():
    try:
        if not model_loaded:
            return jsonify({'error': 'Model not loaded'}), 503

        data = request.json

        if not data or 'samples' not in data:
            return jsonify({'error': 'Missing samples field'}), 400

        results = []

        for sample in data['samples']:
            try:
                ecg_input = preprocess_ecg_input(sample['ecg_data'])

                predictions = model.predict(ecg_input, verbose=0)
                pred_class = int(np.argmax(predictions[0]))
                confidence = float(predictions[0][pred_class])

                results.append({
                    'predicted_class': pred_class,
                    'predicted_arrhythmia': get_arrhythmia_name(pred_class),
                    'confidence': confidence,
                    'all_predictions': {
                        get_arrhythmia_name(i): float(predictions[0][i])
                        for i in range(len(ARRHYTHMIA_CLASSES))
                    }
                })

            except Exception as sample_error:
                results.append({'error': str(sample_error)})

        return jsonify({'results': results}), 200

    except Exception as e:
        print("Batch prediction error:", e)
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# ---------------------------------------------------
# AI Q&A
# ---------------------------------------------------
@app.route('/api/ask', methods=['POST'])
def ask_question():
    try:
        data = request.json
        if not data or 'question' not in data:
            return jsonify({'error': 'Missing question field'}), 400

        question = data['question']
        context = data.get('context', '')

        answer = answer_medical_question(question, context)

        return jsonify({
            'question': question,
            'answer': answer,
            'timestamp': datetime.now().isoformat()
        }), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ---------------------------------------------------
# Health Report
# ---------------------------------------------------
@app.route('/api/health-report', methods=['POST'])
def create_health_report():
    try:
        data = request.json
        if not data or 'predictions_history' not in data:
            return jsonify({'error': 'Missing predictions_history field'}), 400

        predictions_history = data['predictions_history']

        report = generate_health_report(predictions_history)

        return jsonify({
            'report': report,
            'timestamp': datetime.now().isoformat()
        }), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ---------------------------------------------------
# Training History
# ---------------------------------------------------
@app.route('/api/training-history', methods=['GET'])
def get_training_history():
    try:
        history_path = os.path.join(
            os.path.dirname(__file__),
            '..',
            'models',
            'training_history.json'
        )

        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                history = json.load(f)
            return jsonify(history), 200
        else:
            return jsonify({'error': 'Training history not found'}), 404

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ---------------------------------------------------
# Status
# ---------------------------------------------------
@app.route('/api/status', methods=['GET'])
def get_status():
    return jsonify({
        'api_status': 'running',
        'model_loaded': model_loaded,
        'timestamp': datetime.now().isoformat(),
        'arrhythmia_classes': ARRHYTHMIA_CLASSES
    }), 200


# ---------------------------------------------------
# Serve frontend
# ---------------------------------------------------
@app.route('/')
@app.route('/index.html')
def serve_index():
    return render_template('index.html')


# ---------------------------------------------------
# Error Handlers
# ---------------------------------------------------
@app.errorhandler(400)
def bad_request(error):
    return jsonify({'error': 'Bad request'}), 400


@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Not found'}), 404


@app.errorhandler(500)
def server_error(error):
    return jsonify({'error': 'Internal server error'}), 500


# ---------------------------------------------------
# Main
# ---------------------------------------------------
if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("ARRHYTHMIA DETECTION API - STARTING")
    print("=" * 70)

    print("\n[1/2] Loading model...")
    load_trained_model()

    print("\n[2/2] Starting Flask server...")
    print("API running at: http://127.0.0.1:5000")
    
    # Debug: Print all registered routes
    print("\nRegistered routes:")
    for rule in app.url_map.iter_rules():
        print(f"  {rule.rule} -> {rule.methods}")
    
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=False,
        threaded=True
    )