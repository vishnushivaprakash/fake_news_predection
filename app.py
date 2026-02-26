import os
from flask import Flask, request, jsonify, render_template

# We will import our model loading logic or do it here
import string
import nltk
from nltk.corpus import stopwords
import joblib

# 2. Preprocess the text
def preprocess_text(text):
    if not isinstance(text, str):
        return ""
        
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    
    stop_words = set(stopwords.words('english'))
    words = text.split()
    text = " ".join([word for word in words if word not in stop_words])
    
    return text

app = Flask(__name__)

# Try loading the model and vectorizer
MODEL_PATH = 'fake_news_model.pkl'
VECTORIZER_PATH = 'fake_news_vectorizer.pkl'

try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    model_loaded = True
    print("Successfully loaded pre-trained ML Model from disk!")
except Exception as e:
    print(f"Warning: Model not found or error loading: {e}")
    print("Please run fake_news_detector.py first to train and save the model.")
    model_loaded = False
    model = None
    vectorizer = None

@app.route('/')
def home():
    return render_template('index.html', model_loaded=model_loaded)

@app.route('/predict', methods=['POST'])
def predict():
    if not model_loaded:
        return jsonify({'error': 'Model is not trained yet. Run the training script first.'})

    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided.'})
        
    text = data['text']
    
    if not text.strip():
        return jsonify({'error': 'Please enter some text.'})

    # 1. Preprocess
    clean_text = preprocess_text(text)
    
    # 2. Vectorize
    features = vectorizer.transform([clean_text])
    
    # 3. Predict
    prediction = model.predict(features)[0]
    
    return jsonify({
        'prediction': prediction,
        'status': 'success'
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
