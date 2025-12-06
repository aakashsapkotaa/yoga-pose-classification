# 🧘‍♀️ Yoga Pose Image Classification

A deep learning web application that classifies yoga poses from images using a Convolutional Neural Network (CNN) built with TensorFlow/Keras and Flask.

![Yoga Pose Classifier](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![Flask](https://img.shields.io/badge/Flask-2.3.3-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 🌟 Features

- **Real-time Pose Classification**: Upload an image and get instant yoga pose predictions
- **Beautiful UI**: Modern, responsive web interface with gradient design and animations
- **Drag & Drop Support**: Easy image upload with drag-and-drop functionality
- **Confidence Scores**: View prediction confidence for all yoga pose classes
- **RESTful API**: Clean API endpoints for integration with other applications
- **Custom Model Training**: Train your own model with custom yoga pose images

## 📋 Supported Yoga Poses

Currently supports classification of 3 yoga poses:
- **Child Pose** (Balasana)
- **Tree Pose** (Vrikshasana)
- **Warrior Pose** (Virabhadrasana)

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/yoga-pose-classification.git
   cd yoga-pose-classification
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python3 app_simple.py
   ```

4. **Open your browser**
   Navigate to `http://localhost:5000`

## 🎯 Usage

### Using the Web Interface

1. Open the application in your browser
2. Click the upload area or drag and drop a yoga pose image
3. Click "Classify Pose" to get predictions
4. View the results with confidence scores for each pose

### Training Your Own Model

If you want to train the model with your own images:

1. **Organize your images**
   ```
   Poses/
   ├── Child-Pose/
   │   ├── image1.jpg
   │   ├── image2.jpg
   │   └── image3.jpg
   ├── Tree-Pose/
   │   ├── image1.jpg
   │   └── ...
   └── Warrior-Pose/
       └── ...
   ```

2. **Run the training script**
   ```bash
   python3 train_simple.py
   ```

3. **Wait for training to complete**
   - The model will be saved as `simple_yoga_model.h5`
   - Class names will be saved to `class_names.txt`

## 🔌 API Endpoints

### Health Check
```http
GET /health
```
Returns the API health status and loaded model information.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "num_classes": 3,
  "classes": ["Child-Pose", "Tree-Pose", "Warrior-Pose"]
}
```

### Predict Pose
```http
POST /predict
```
Upload an image to classify the yoga pose.

**Request:**
- Content-Type: `multipart/form-data`
- Body: `file` (image file)

**Response:**
```json
{
  "prediction": "Tree-Pose",
  "confidence": 0.95,
  "all_predictions": {
    "Tree-Pose": 0.95,
    "Warrior-Pose": 0.03,
    "Child-Pose": 0.02
  }
}
```

### Get Classes
```http
GET /classes
```
Returns all available yoga pose classes.

**Response:**
```json
{
  "classes": ["Child-Pose", "Tree-Pose", "Warrior-Pose"],
  "num_classes": 3
}
```

## 📁 Project Structure

```
yoga-pose-classification/
├── app_simple.py           # Flask application
├── train_simple.py         # Model training script
├── requirements.txt        # Python dependencies
├── simple_yoga_model.h5    # Trained model (10MB)
├── class_names.txt         # Yoga pose class names
├── Quick Guide.txt         # Quick reference guide
├── templates/
│   └── index.html         # Web interface
└── Poses/                 # Training images directory
    ├── Child-Pose/
    ├── Tree-Pose/
    └── Warrior-Pose/
```

## 🛠️ Technologies Used

- **Backend**: Flask 2.3.3
- **Deep Learning**: TensorFlow 2.x, Keras
- **Image Processing**: Pillow, NumPy
- **Model Training**: scikit-learn
- **Frontend**: HTML5, CSS3, Vanilla JavaScript

## 🧠 Model Architecture

The CNN model consists of:
- 3 Convolutional layers (32, 64, 64 filters)
- MaxPooling layers for dimensionality reduction
- Dropout layer (0.5) for regularization
- Dense layers for classification
- Softmax activation for multi-class output

**Input**: 128x128 RGB images  
**Output**: Probability distribution over 3 yoga pose classes

## 🎨 UI Features

- Modern gradient design with purple theme
- Smooth animations and transitions
- Drag-and-drop file upload
- Image preview before classification
- Visual confidence bars for predictions
- Responsive design for mobile devices
- Real-time health check on page load

## 📝 Configuration

You can modify the following parameters in the scripts:

**app_simple.py:**
- `IMAGE_SIZE`: Input image dimensions (default: 128x128)
- `MODEL_PATH`: Path to the trained model
- `CLASS_NAMES_FILE`: Path to class names file

**train_simple.py:**
- `IMAGE_SIZE`: Training image size
- `BATCH_SIZE`: Training batch size (default: 4)
- `EPOCHS`: Number of training epochs (default: 20)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- TensorFlow and Keras teams for the amazing deep learning framework
- Flask team for the lightweight web framework
- The yoga community for inspiration

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**Made with ❤️ and 🧘‍♀️**
