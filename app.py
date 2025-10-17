from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from werkzeug.utils import secure_filename
import gdown   # new import

# Path & download logic
MODEL_PATH = 'animal_classifier_model.h5'
if not os.path.exists(MODEL_PATH):
    file_id = "1740BddXQRY-YuN_uGEQtqL3W_xzV10Ac"
    url = f"https://drive.google.com/uc?id={file_id}"
    print("📥 Downloading model from Google Drive...")
    gdown.download(url, MODEL_PATH, quiet=False)
    print("✅ Model downloaded.")

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load your trained model
model = load_model(MODEL_PATH)

# Define the classes your model predicts
classes = [
    "Bear", "Bird", "Cat", "Cow", "Deer", "Dog", "Dolphin",
    "Elephant", "Giraffe", "Horse", "Kangaroo", "Lion", "Panda", "Tiger", "Zebra"
]

def model_predict(img_path):
    """Preprocess image and predict class with confidence"""
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = x / 255.0
    preds = model.predict(x)
    pred_index = np.argmax(preds)
    pred_class = classes[pred_index]
    confidence = preds[0][pred_index] * 100  # percentage
    return pred_class, confidence

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def upload_and_predict():
    if 'file' not in request.files:
        return redirect(request.url)
    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    pred_class, confidence = model_predict(filepath)
    return render_template('result.html', prediction=pred_class,
                           confidence=confidence, filename=filename)

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
