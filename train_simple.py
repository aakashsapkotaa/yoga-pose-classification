import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Configuration
POSES_DIR = "Poses"
IMAGE_SIZE = (128, 128)  # Smaller for faster training
BATCH_SIZE = 4  # Small batch for small dataset
EPOCHS = 20  # Fewer epochs for small dataset
MODEL_PATH = "simple_yoga_model.h5"

def load_simple_dataset():
    """Load images from simple folder structure"""
    images = []
    labels = []
    class_names = []
    
    if not os.path.exists(POSES_DIR):
        print(f"Poses directory not found: {POSES_DIR}")
        return np.array(images), np.array(labels), class_names
    
    # Get class folders (ignore hidden files)
    pose_folders = [f for f in os.listdir(POSES_DIR) 
                    if os.path.isdir(os.path.join(POSES_DIR, f)) and not f.startswith('.')]
    pose_folders.sort()
    
    print(f"Found pose classes: {pose_folders}")
    
    for class_idx, pose_class in enumerate(pose_folders):
        pose_path = os.path.join(POSES_DIR, pose_class)
        class_names.append(pose_class)
        
        print(f"Loading images from {pose_class}...")
        class_images = 0
        
        # Load up to 3 images per class
        image_files = [f for f in os.listdir(pose_path) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:3]
        
        for filename in image_files:
            path = os.path.join(pose_path, filename)
            try:
                img = tf.keras.utils.load_img(path, target_size=IMAGE_SIZE)
                img_array = tf.keras.utils.img_to_array(img)
                img_array = img_array / 255.0  # Normalize
                images.append(img_array)
                labels.append(class_idx)
                class_images += 1
                print(f"  Loaded: {filename}")
            except Exception as e:
                print(f"  Error loading {filename}: {e}")
        
        print(f"Loaded {class_images} images for {pose_class}")
    
    return np.array(images, dtype="float32"), np.array(labels, dtype="int32"), class_names

def create_simple_model(num_classes, input_shape):
    """Create a simple CNN model"""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def main():
    print("Starting simple yoga pose training...")
    
    # Load dataset
    X, y, class_names = load_simple_dataset()
    
    if len(X) == 0:
        print("No images found. Please add images to the Poses folder.")
        return
    
    num_classes = len(class_names)
    print(f"\nDataset Summary:")
    print(f"Total images: {len(X)}")
    print(f"Number of classes: {num_classes}")
    print(f"Classes: {class_names}")
    
    # Check class distribution
    unique, counts = np.unique(y, return_counts=True)
    print("\nClass distribution:")
    for i, (class_idx, count) in enumerate(zip(unique, counts)):
        print(f"{class_names[class_idx]}: {count} images")
    
    # Split data
    if len(X) < 4:
        print("Warning: Very small dataset. Using all data for training.")
        X_train, X_val, y_train, y_val = X, X, y, y
    else:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
    
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    
    # Create simple data generators
    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2
    )
    
    val_datagen = ImageDataGenerator()
    
    train_generator = train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE)
    val_generator = val_datagen.flow(X_val, y_val, batch_size=BATCH_SIZE)
    
    # Build model
    input_shape = (IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
    model = create_simple_model(num_classes, input_shape)
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    # Train model
    print("\nTraining model...")
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        verbose=1
    )
    
    # Evaluate
    print("\nFinal Evaluation:")
    val_loss, val_accuracy = model.evaluate(val_generator, verbose=1)
    print(f"Validation Accuracy: {val_accuracy:.2%}")
    print(f"Validation Loss: {val_loss:.4f}")
    
    # Save model and classes
    model.save(MODEL_PATH)
    with open('class_names.txt', 'w') as f:
        f.write('\n'.join(class_names))
    
    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Class names saved to class_names.txt")
    
    # Test predictions
    print("\nSample Predictions:")
    for i in range(min(len(X_val), 3)):
        img_array = np.expand_dims(X_val[i], axis=0)
        predictions = model.predict(img_array, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        true_class = class_names[y_val[i]]
        pred_class = class_names[predicted_class_idx]
        
        print(f"Image {i+1}: {pred_class} ({confidence:.2%}) - Actual: {true_class}")

if __name__ == "__main__":
    main()
