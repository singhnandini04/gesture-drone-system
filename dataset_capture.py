import cv2
import mediapipe as mp
import csv
import os

# -------------------------------
# Create dataset folder safely
# -------------------------------
os.makedirs("dataset", exist_ok=True)

file_path = "dataset/gestures.csv"

gesture_name = input("Enter gesture label: ")

# -------------------------------
# Setup MediaPipe
# -------------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# -------------------------------
# Start Camera
# -------------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not detected.")
    exit()

print("\n✅ Collecting data for gesture:", gesture_name)
print("👉 Press 'q' in the camera window to stop.\n")

frame_count = 0
sample_count = 0

with open(file_path, 'a', newline='') as f:
    writer = csv.writer(f)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        frame_count += 1

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:

                # Draw landmarks so you can SEE tracking
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                # Capture every 5th frame (better dataset quality)
                if frame_count % 5 == 0:

                    row = []

                    for lm in hand_landmarks.landmark:
                        row.append(lm.x)
                        row.append(lm.y)
                        row.append(lm.z)

                    row.append(gesture_name)
                    writer.writerow(row)

                    sample_count += 1

                    # Display sample count
                    cv2.putText(
                        frame,
                        f"Samples: {sample_count}",
                        (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )

        cv2.imshow("Dataset Collection", frame)

        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

print(f"\n✅ Data saved successfully! Total samples: {sample_count}")
# these are my labels : 
# forward
# backward
# left
# right
# stop