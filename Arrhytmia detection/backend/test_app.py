from flask import Flask, request, jsonify
from flask_cors import CORS
from datetime import datetime

app = Flask(__name__)
CORS(app)

@app.route('/api/treatment-suggestions', methods=['POST'])
def handle_treatment_suggestions():
    try:
        data = request.json
        if not data or 'arrhythmia_type' not in data:
            return jsonify({'error': 'Missing arrhythmia_type field'}), 400

        arrhythmia_type = data['arrhythmia_type']
        patient_info = data.get('patient_info', {})

        # Simple mock response
        suggestions = f"Mock treatment suggestions for {arrhythmia_type}"

        return jsonify({
            'arrhythmia_type': arrhythmia_type,
            'treatment_suggestions': suggestions,
            'disclaimer': 'This is general information only. Always consult a healthcare professional for personalized medical advice.',
            'timestamp': datetime.now().isoformat()
        }), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Registered routes:")
    for rule in app.url_map.iter_rules():
        print(f"  {rule.rule} -> {rule.methods}")
    app.run(host='0.0.0.0', port=5001, debug=True)