import cv2
import numpy as np
import os
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# Set the environment variable for encoding
os.environ['PYTHONIOENCODING'] = 'utf-8'

# Define the model architecture
def create_model():
    model = Sequential()
    model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(128, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(7, activation='softmax'))  # Assuming 7 emotion classes
    return model

# Create the model and load the weights
emotion_model = create_model()
emotion_model.load_weights('emotion_model.weights.h5')

def show_vid():
    global emotion_model
    cap = cv2.VideoCapture(0)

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

        # Define emotion labels (Make sure these match your training classes)
        emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        predicted_emotion = emotion_labels[emotion_index]

        # Display the predicted emotion
        emotion_text = f'Predicted Emotion: {predicted_emotion}'
        cv2.putText(frame, emotion_text.encode('utf-8').decode('utf-8'), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        
        cv2.imshow('Video', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    show_vid()


'''import cv2
import numpy as np
import os
from keras.models import load_model

# Set the environment variable for encoding
os.environ['PYTHONIOENCODING'] = 'utf-8'

# Load the trained model
emotion_model = load_model('emotion_model.weights.h5')

def show_vid():
    global emotion_model
    cap = cv2.VideoCapture(0)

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

        # Define emotion labels (Make sure these match your training classes)
        emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        predicted_emotion = emotion_labels[emotion_index]

        # Display the predicted emotion
        emotion_text = f'Predicted Emotion: {predicted_emotion}'
        cv2.putText(frame, emotion_text.encode('utf-8').decode('utf-8'), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        
        cv2.imshow('Video', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    show_vid()

'''

'''import os
import cv2
import numpy as np
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
import tkinter as tk
from tkinter import Label

# Define your model architecture
def create_model():
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),  # Adjust input shape as per your data
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(7, activation='softmax')  # Assuming you have 7 classes
    ])
    return model

# Load weights into the model
def load_emotion_model(weights_path):
    model = create_model()
    try:
        model.load_weights(weights_path)  # Load weights from the specified path
        print("Weights loaded successfully.")
    except Exception as e:
        print("Error loading weights:", e)
    return model

# Define function to display video
def show_vid():
    global emotion_model
    # Assuming you have a way to capture video (e.g., from a webcam)
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocess the frame (you might need to adjust this depending on your model's requirements)
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized_frame = cv2.resize(gray_frame, (48, 48))
        normalized_frame = resized_frame / 255.0  # Normalize the frame
        reshaped_frame = np.reshape(normalized_frame, (1, 48, 48, 1))  # Reshape for the model

        # Predict the emotion
        prediction = emotion_model.predict(reshaped_frame)
        emotion_index = np.argmax(prediction)

        # Display the predicted emotion
        cv2.putText(frame, f'Predicted Emotion: {emotion_index}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.imshow('Video', frame)

        # Break the loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# Initialize GUI
root = tk.Tk()
root.title("Emotion Recognition")
label = Label(root, text="Emotion Recognition App")
label.pack()

# Load the model weights
weights_path = 'emotion_model.weights.h2'  # Ensure this path is correct
emotion_model = load_emotion_model(weights_path)

# Start showing video
show_vid()
'''


'''import cv2
import numpy as np
import tkinter as tk
from keras.models import load_model

# Load your emotion recognition model
emotion_model = load_model('emotion_model.h5')  # Use load_model function from keras.models

# Define a function to preprocess the image before prediction
def preprocess_image(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Convert to grayscale
    img = cv2.resize(img, (48, 48))  # Resize to model's input size
    img = img.astype('float32') / 255.0  # Normalize the image
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    img = np.expand_dims(img, axis=-1)  # Add channel dimension
    return img

def show_vid():
    cap = cv2.VideoCapture(0)  # Start video capture

    while True:
        ret, frame = cap.read()  # Read frame from the webcam
        if not ret:
            break
        
        # Preprocess the image
        cropped_img = preprocess_image(frame)

        # Make a prediction
        prediction = emotion_model.predict(cropped_img)
        emotion_label = np.argmax(prediction)  # Get the class with the highest probability

        # Display the emotion label on the frame
        cv2.putText(frame, f'Emotion: {emotion_label}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        # Show the frame
        cv2.imshow('Emotion Recognition', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break  # Exit loop if 'q' is pressed

    cap.release()  # Release the video capture object
    cv2.destroyAllWindows()  # Close all OpenCV windows

# Create the main Tkinter window
root = tk.Tk()
root.title("Emotion Recognition")

# Create a button to start video
start_button = tk.Button(root, text="Start Video", command=show_vid)
start_button.pack(pady=20)

# Start the Tkinter main loop
root.mainloop()
'''


'''import tkinter as tk
from PIL import Image, ImageTk
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D

# Load model
emotion_model = Sequential([
    Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(48, 48, 1)),
    Conv2D(64, kernel_size=(3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),
    
    Conv2D(128, kernel_size=(3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(128, kernel_size=(3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),
    
    Flatten(),
    Dense(1024, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax')
])

emotion_model.load_model('emotion_model.h5')  # Correct way to load the complete model


# Dictionary for emotions and emoji images
emotion_dict = {0: "Angry", 1: "Disgusted", 2: "Fearful", 3: "Happy", 4: "Neutral", 5: "Sad", 6: "Surprised"}
emoji_dist = {
    0: "./emojis/angry.png", 1: "./emojis/disgusted.png", 2: "./emojis/fearful.png",
    3: "./emojis/happy.png", 4: "./emojis/neutral.png", 5: "./emojis/sad.png", 6: "./emojis/surprised.png"
}

# Initialize the GUI
root = tk.Tk()
root.title("Photo To Emoji")
root.geometry("900x700")
root.configure(bg='black')

# Display the video feed and emoji
lmain = tk.Label(root, bd=10)
lmain.pack(side="left")
lmain2 = tk.Label(root, bd=10)
lmain2.pack(side="right")
emotion_label = tk.Label(root, font=('arial', 45, 'bold'), fg='#CDCDCD', bg='black')
emotion_label.pack(side="bottom")

# Show video feed
cap = cv2.VideoCapture(0)
def show_vid():
    _, frame = cap.read()
    frame = cv2.resize(frame, (400, 400))
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)
    
    for (x, y, w, h) in faces:
        roi_gray = gray_frame[y:y + h, x:x + w]
        cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0)
        prediction = emotion_model.predict(cropped_img)
        maxindex = int(np.argmax(prediction))
        
        emotion_label.config(text=emotion_dict[maxindex])
        
        emoji = Image.open(emoji_dist[maxindex])
        emoji = emoji.resize((200, 200), Image.ANTIALIAS)
        imgtk = ImageTk.PhotoImage(emoji)
        lmain2.imgtk = imgtk
        lmain2.config(image=imgtk)
        
    img = ImageTk.PhotoImage(image=Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    lmain.imgtk = img
    lmain.config(image=img)
    lmain.after(10, show_vid)

show_vid()
root.mainloop()
cap.release()
cv2.destroyAllWindows()'''