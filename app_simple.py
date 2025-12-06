from flask import Flask, request, jsonify, render_template
import numpy as np
import tensorflow as tf
from PIL import Image
import os

# Configuration
IMAGE_SIZE = (128, 128)
MODEL_PATH = "simple_yoga_model.h5"
CLASS_NAMES_FILE = "class_names.txt"

app = Flask(__name__)

# Load model and class names
def load_model_and_classes():
    """Load the trained model and class names"""
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        
        # Load class names
        if os.path.exists(CLASS_NAMES_FILE):
            with open(CLASS_NAMES_FILE, 'r') as f:
                class_names = [line.strip() for line in f.readlines()]
        else:
            class_names = []
        
        print(f"Model loaded. Classes: {class_names}")
        return model, class_names
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, []

model, class_names = load_model_and_classes()

def prepare_image(file_storage):
    """Prepare image for prediction"""
    try:
        image = Image.open(file_storage.stream).convert("RGB")
        image = image.resize(IMAGE_SIZE)
        img_array = tf.keras.utils.img_to_array(image)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    except Exception as e:
        print(f"Error preparing image: {e}")
        return None

@app.route("/", methods=["GET"])
def index():
    """Render the main page"""
    return render_template("index.html")

@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint"""
    status = "healthy" if model is not None else "unhealthy"
    return jsonify({
        "status": status,
        "model_loaded": model is not None,
        "num_classes": len(class_names) if class_names else 0,
        "classes": class_names
    })

@app.route("/predict", methods=["POST"])
def predict():
    """Predict yoga pose from uploaded image"""
    if model is None:
        return jsonify({"error": "Model not loaded. Please train the model first."}), 500
    
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400
    
    # Prepare image
    img_array = prepare_image(file)
    if img_array is None:
        return jsonify({"error": "Error processing image"}), 400
    
    try:
        # Make prediction
        predictions = model.predict(img_array, verbose=0)
        
        # Get top prediction
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        predicted_class = class_names[predicted_class_idx] if predicted_class_idx < len(class_names) else f"Class_{predicted_class_idx}"
        
        # Get all predictions with confidence
        all_predictions = {}
        for i, prob in enumerate(predictions[0]):
            class_name = class_names[i] if i < len(class_names) else f"Class_{i}"
            all_predictions[class_name] = round(float(prob), 3)
        
        return jsonify({
            "prediction": predicted_class,
            "confidence": round(confidence, 3),
            "all_predictions": all_predictions
        })
        
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

@app.route("/classes", methods=["GET"])
def get_classes():
    """Get all available classes"""
    return jsonify({
        "classes": class_names,
        "num_classes": len(class_names)
    })

if __name__ == "__main__":
    print("Starting Simple Yoga Pose Classification API...")
    print(f"Model path: {MODEL_PATH}")
    print(f"Classes file: {CLASS_NAMES_FILE}")
    
    if model is None:
        print("WARNING: Model not loaded. Please train the model first using train_simple.py")
    else:
        print(f"Model loaded successfully with {len(class_names)} classes")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
