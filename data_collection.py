import cv2
import mediapipe as mp
import numpy as np
import os
import csv
import time

# 1. Define the gesture recording
ACTION_NAME = 'palm' 

# path
DATA_PATH = os.path.join('MP_Data_Hands')
NUM_SEQS = 15         
SEQUENCE_LENGTH = 20


mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic

#FEATURE EXTRACTION (126 features)
def extract_keypoints(results):
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    
    return np.concatenate([lh, rh])


# Create the folders if they don't exist
os.makedirs(DATA_PATH, exist_ok=True)

# Define the columns for the CSV header
header = ['class']
# Headers for 21 Left Hand landmarks (x, y, z)
for val in range(21):
    header += [f'lh_{val}_x', f'lh_{val}_y', f'lh_{val}_z']
# Headers for 21 Right Hand landmarks (x, y, z)
for val in range(21):
    header += [f'rh_{val}_x', f'rh_{val}_y', f'rh_{val}_z']

cap = cv2.VideoCapture(0)
csv_file_path = os.path.join(DATA_PATH, 'hand_keypoint_data.csv')

with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:

    for sequence in range(NUM_SEQS):
        for frame_num in range(SEQUENCE_LENGTH):

            ret, frame = cap.read()
            if not ret: continue

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            # Display messages
            if frame_num == 0: 
                cv2.putText(image, 'READY...', (120,200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255, 0), 4, cv2.LINE_AA)
                cv2.putText(image, f'Collecting {ACTION_NAME} - Seq {sequence}/{NUM_SEQS}', (15,12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                cv2.imshow('Hand Data Collection', image)
                cv2.waitKey(2000)
            else: 
                cv2.putText(image, f'Collecting {ACTION_NAME} - Seq {sequence}/{NUM_SEQS}', (15,12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                cv2.putText(image, f'Frame: {frame_num}/{SEQUENCE_LENGTH}', (120,200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255, 0), 4, cv2.LINE_AA)
            
            keypoints = extract_keypoints(results)
            data_row = [ACTION_NAME] + keypoints.tolist()
            
            # Write data row
            with open(csv_file_path, mode='a', newline='') as f:
                csv_writer = csv.writer(f, delimiter=',')
                if os.path.getsize(csv_file_path) == 0:
                    csv_writer.writerow(header)
                csv_writer.writerow(data_row)
            
            cv2.imshow('Hand Data Collection', image)

            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()