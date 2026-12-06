import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import model_from_json, Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense
from tensorflow.keras.utils import get_custom_objects

# --- Register keras objects for model_from_json ---
get_custom_objects().update({
    "Sequential": Sequential,
    "Conv2D": Conv2D,
    "MaxPooling2D": MaxPooling2D,
    "Dropout": Dropout,
    "Flatten": Flatten,
    "Dense": Dense
})

# --- Load model architecture ---
with open("faceemotiondetection.json", "r") as json_file:
    model_json = json_file.read()

model = model_from_json(model_json)  # load architecture
model.load_weights("facialemotionmodel.h5")  # load weights

# --- Haar Cascade for face detection ---
haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(haar_file)

# --- Preprocessing function ---
def extract_features(image):
    feature = np.array(image)
    feature = feature.reshape(1, 48, 48, 1)
    return feature / 255.0

# --- Try opening webcam ---
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # DirectShow for Windows
if not cap.isOpened():
    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)  # fallback Media Foundation

if not cap.isOpened():
    print("❌ Could not open webcam. Exiting...")
    exit()

# Labels for prediction
labels = {
    0: 'angry',
    1: 'disgust',
    2: 'fear',
    3: 'happy',
    4: 'neutral',
    5: 'sad',
    6: 'surprise'
}

print("✅ Webcam started. Press 'q' to quit...")

cv2.namedWindow("Facial Emotion Detection", cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ No frame received from webcam!")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        # resize to 48x48 for model
        face_resized = cv2.resize(face, (48, 48))
        img = extract_features(face_resized)

        # predict emotion
        pred = model.predict(img, verbose=0)
        label = labels[pred.argmax()]

        # draw label
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_COMPLEX_SMALL, 2, (0, 0, 255), 2)

    cv2.imshow("Facial Emotion Detection", frame)

    # Quit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Release resources ---
cap.release()
cv2.destroyAllWindows()
