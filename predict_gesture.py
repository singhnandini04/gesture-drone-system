import cv2
import mediapipe as mp
import pickle
import numpy as np
from collections import deque

# -----------------------------
# Load trained model
# -----------------------------
with open("gesture_model.pkl", "rb") as f:
    model = pickle.load(f)

print("\n✅ Model loaded successfully!")
print("👉 Press 'q' to quit.\n")

# -----------------------------
# MediaPipe Setup
# -----------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75
)

# -----------------------------
# Prediction Smoothing Buffer
# -----------------------------
prediction_buffer = deque(maxlen=5)

# -----------------------------
# Start Camera
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not detected.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    prediction = "No Hand"
    confidence = 0

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            # Draw skeleton
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Extract landmark features
            data = []
            for lm in hand_landmarks.landmark:
                data.extend([lm.x, lm.y, lm.z])

            data = np.array(data).reshape(1, -1)

            # Predict probabilities
            probs = model.predict_proba(data)[0]
            pred = model.classes_[probs.argmax()]
            conf = probs.max()

            # Add to smoothing buffer
            prediction_buffer.append(pred)

            # Majority vote
            prediction = max(set(prediction_buffer), key=prediction_buffer.count)
            confidence = conf

    # -----------------------------
    # Display Prediction
    # -----------------------------
    cv2.putText(
        frame,
        f'{prediction} ({confidence*100:.1f}%)',
        (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        3
    )

    # -----------------------------
    # Command Mapping
    # -----------------------------
    if prediction == "forward":
        command = "Moving Forward"

    elif prediction == "left":
        command = "Moving Left"

    elif prediction == "right":
        command = "Moving Right"

    elif prediction == "stop":
        command = "Hovering"

    else:
        command = ""

    cv2.putText(
        frame,
        command,
        (10, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 0),
        2
    )

    cv2.imshow("AI Gesture Control", frame)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
