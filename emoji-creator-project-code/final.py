import numpy as np
import cv2
import os
import sys
import io
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D, BatchNormalization
from keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Set UTF-8 encoding for console output to prevent UnicodeEncodeError
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
os.environ['PYTHONIOENCODING'] = 'utf-8'

# Paths to training and validation data
train_dir = r'D:\Project\Conference Paper\project\emoji-creator-project-code (1)\data\train'
val_dir = r'D:\Project\Conference Paper\project\emoji-creator-project-code (1)\data\test'

# Data augmentation and scaling
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,  # Randomly rotate images
    width_shift_range=0.2,  # Randomly shift images horizontally
    height_shift_range=0.2,  # Randomly shift images vertically
    shear_range=0.2,  # Shear transformation
    zoom_range=0.2,  # Randomly zoom in
    horizontal_flip=True,  # Randomly flip images
    fill_mode='nearest'  # Fill in new pixels
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(48, 48),
    batch_size=64,
    color_mode="grayscale",
    class_mode='categorical'
)

validation_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(48, 48),
    batch_size=64,
    color_mode="grayscale",
    class_mode='categorical'
)

# Define the model architecture to match the saved weights
def create_model():
    model = Sequential([
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(48, 48, 1)),
        BatchNormalization(),  # Add Batch Normalization
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, kernel_size=(3, 3), activation='relu'),
        BatchNormalization(),  # Add Batch Normalization
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(128, kernel_size=(3, 3), activation='relu'),
        BatchNormalization(),  # Add Batch Normalization
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(1024, activation='relu'),  # Use 1024 units to match saved weights
        Dropout(0.5),
        Dense(7, activation='softmax')  # 7 classes for emotions
    ])
    return model

# Instantiate and compile the model
emotion_model = create_model()
emotion_model.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=0.0001),
    metrics=['accuracy']
)

# Function to train and save the model
def train_model():
    emotion_model.fit(
        train_generator,
        steps_per_epoch=len(train_generator),
        epochs=100,  # Increase epochs for better training
        validation_data=validation_generator,
        validation_steps=len(validation_generator)
    )
    emotion_model.save_weights('emotion_model.weights.h5')
    print("Model training complete and weights saved.")

# Function to load the model weights for prediction
def load_model_weights():
    if os.path.exists('emotion_model.weights.h5'):
        emotion_model.load_weights('emotion_model.weights.h5')
        print("Model weights loaded successfully.")
    else:
        print("No weights file found. Please train the model first.")

# Real-time emotion prediction with webcam feed
def show_vid():
    load_model_weights()
    cap = cv2.VideoCapture(0)

    # Emotion labels matching the training classes
    emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocess the frame
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized_frame = cv2.resize(gray_frame, (48, 48))
        normalized_frame = resized_frame / 255.0
        reshaped_frame = np.reshape(normalized_frame, (1, 48, 48, 1))

        # Predict the emotion
        prediction = emotion_model.predict(reshaped_frame)
        emotion_index = np.argmax(prediction)
        predicted_emotion = emotion_labels[emotion_index]

        # Display the predicted emotion
        emotion_text = f'Predicted Emotion: {predicted_emotion}'
        cv2.putText(frame, emotion_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.imshow('Video', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Choose to train or load model based on the presence of weights file
    if not os.path.exists('emotion_model.weights.h5'):
        train_model()
    show_vid()