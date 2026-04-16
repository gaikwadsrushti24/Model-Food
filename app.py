from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = Flask(__name__)
CORS(app)  # Allow React Native to call this API

# Load model + labels once at startup
model  = tf.keras.models.load_model('food_classifier.keras')
LABELS = open('labels.txt').read().strip().split('\n')
print("✅ Model loaded. Labels:", LABELS)

def preprocess(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB').resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    image_bytes = request.files['image'].read()
    input_tensor = preprocess(image_bytes)
    predictions  = model.predict(input_tensor)[0]

    # Top 3 results
    top3_idx = np.argsort(predictions)[::-1][:3]
    results  = [
        {'label': LABELS[i], 'confidence': round(float(predictions[i]) * 100, 2)}
        for i in top3_idx
    ]

    return jsonify({
        'prediction': LABELS[np.argmax(predictions)],
        'confidence': round(float(np.max(predictions)) * 100, 2),
        'top3': results
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'labels': LABELS})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)