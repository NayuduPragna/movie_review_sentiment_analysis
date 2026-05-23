from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import os
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__, template_folder='../frontend')  # ← only ONE Flask line
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print("Loading model...")
model = joblib.load(os.path.join(BASE_DIR, 'model.pkl'))

print("Loading vectorizer...")
vectorizer = joblib.load(os.path.join(BASE_DIR, 'vectorizer.pkl'))

print("Everything loaded successfully")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    if not data or 'review' not in data:
        return jsonify({'error': 'Please provide a review field'}), 400

    review = data['review'].strip()

    sequence = vectorizer.texts_to_sequences([review])
    padded = pad_sequences(sequence, maxlen=200)
    prediction = model.predict(padded)[0][0]

    sentiment = "positive" if prediction > 0.5 else "negative"
    confidence = round(float(prediction if prediction > 0.5 else 1 - prediction), 2)

    return jsonify({
        'review': review,
        'sentiment': sentiment,
        'confidence': confidence,
        'confidence_percent': f"{int(confidence * 100)}%"
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)