STATUS_FILE = r"C:\Users\skand\Desktop\status.txt"
import cv2
import mediapipe as mp
from scipy.spatial import distance
import csv
from datetime import datetime
import time
import numpy as np
import socket

# -----------------------------------
# LEFT AND RIGHT EYE LANDMARKS
# -----------------------------------

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# -----------------------------------
# MEDIAPIPE FACE MESH SETUP
# -----------------------------------

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -----------------------------------
# EAR CALCULATION FUNCTION
# -----------------------------------

def calculate_EAR(eye_points):
    vertical_1 = distance.euclidean(eye_points[1], eye_points[5])
    vertical_2 = distance.euclidean(eye_points[2], eye_points[4])
    horizontal = distance.euclidean(eye_points[0], eye_points[3])

    if horizontal == 0:
        return 0

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear

# -----------------------------------
# WEBCAM SETUP
# -----------------------------------

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera could not be opened")
    exit()

# -----------------------------------
# DROWSINESS VARIABLES
# -----------------------------------

closed_frames = 0
EAR_THRESHOLD = 0.23
DROWSY_FRAMES = 15
status = "AWAKE"

# -----------------------------------
# FPS VARIABLES
# -----------------------------------

prev_time = 0

# -----------------------------------
# CSV FILE SETUP
# -----------------------------------

csv_file = open("drowsiness_log.csv", mode="a", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["Timestamp", "EAR", "Status"])

# -----------------------------------
# TCP SERVER SETUP
# -----------------------------------

HOST = "127.0.0.1"
PORT = 5000

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind((HOST, PORT))
server.listen(1)

print("Waiting for LabVIEW...")

conn, addr = server.accept()

print("Connected")

# -----------------------------------
# MAIN LOOP
# -----------------------------------

while True:

    success, frame = cap.read()

    if not success:
        print("Failed to read frame")
        continue

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb_frame)

    ear = 0.0  # default if no face detected

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            h, w, c = frame.shape

            left_eye_points = []
            right_eye_points = []

            # -----------------------------------
            # LEFT EYE LANDMARKS
            # -----------------------------------

            for id in LEFT_EYE:
                landmark = face_landmarks.landmark[id]
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                left_eye_points.append((x, y))
                cv2.circle(frame, (x, y), 2, (0, 0, 255), -1)

            # -----------------------------------
            # RIGHT EYE LANDMARKS
            # -----------------------------------

            for id in RIGHT_EYE:
                landmark = face_landmarks.landmark[id]
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                right_eye_points.append((x, y))
                cv2.circle(frame, (x, y), 2, (255, 0, 0), -1)

            # -----------------------------------
            # DRAW EYE OUTLINES
            # -----------------------------------

            left_eye_np = np.array(left_eye_points, dtype=np.int32)
            right_eye_np = np.array(right_eye_points, dtype=np.int32)

            cv2.polylines(frame, [left_eye_np], True, (0, 255, 0), 1)
            cv2.polylines(frame, [right_eye_np], True, (0, 255, 0), 1)

            # -----------------------------------
            # CALCULATE EAR
            # -----------------------------------

            left_ear = calculate_EAR(left_eye_points)
            right_ear = calculate_EAR(right_eye_points)
            ear = (left_ear + right_ear) / 2

            # -----------------------------------
            # DROWSINESS DETECTION
            # -----------------------------------

            if ear < EAR_THRESHOLD:
                closed_frames += 1
            else:
                closed_frames = 0

            # -----------------------------------
            # STATUS LOGIC
            # -----------------------------------

            if closed_frames > DROWSY_FRAMES:
                status = "DROWSY"
                cv2.putText(
                    frame, "DROWSINESS ALERT!",
                    (100, 100), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 3
                )
            else:
                status = "AWAKE"

            # -----------------------------------
            # WRITE STATUS FILE FOR LABVIEW
            # -----------------------------------

            with open(STATUS_FILE, "w") as f:
                f.write(f"{status},{ear:.2f}")

            # -----------------------------------
            # SEND EAR TO LABVIEW VIA TCP
            # -----------------------------------

            try:
                conn.send(f"{ear:.2f}\n".encode())
            except:
                pass

            # -----------------------------------
            # FPS CALCULATION
            # -----------------------------------

            current_time = time.time()
            fps = (1 / (current_time - prev_time) if prev_time != 0 else 0)
            prev_time = current_time

            # -----------------------------------
            # DISPLAY TEXT
            # -----------------------------------

            cv2.putText(frame, f"EAR: {ear:.2f}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            cv2.putText(frame, f"Closed Frames: {closed_frames}", (30, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.putText(frame, f"Status: {status}", (30, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            cv2.putText(frame, f"FPS: {int(fps)}", (30, 170),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

            # -----------------------------------
            # CSV LOGGING
            # -----------------------------------

            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            csv_writer.writerow([timestamp, round(ear, 2), status])

    print("Frame running")

    # -----------------------------------
    # SHOW OUTPUT WINDOW
    # -----------------------------------

    cv2.imshow("Driver Drowsiness Detection", frame)

    # ESC KEY TO EXIT
    if cv2.waitKey(1) & 0xFF == 27:
        break

# -----------------------------------
# CLEANUP
# -----------------------------------

csv_file.close()

try:
    conn.close()
    server.close()
except:
    pass

cap.release()
cv2.destroyAllWindows()