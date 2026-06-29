import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
import tensorflow as tf
import time
from scipy.spatial.distance import cosine
import paho.mqtt.client as mqtt
import pygame 
from sklearn.preprocessing import LabelEncoder 


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1.Model Paths 
HAND_MODEL_PATH = os.path.join(BASE_DIR, 'hand_classifier.pkl') 
PB_MODEL_PATH = os.path.join(BASE_DIR, r"MobileFaceNet_TF-master/arch/pretrained_model/MobileFaceNet_9925_9680.pb")
EMBEDDINGS_DIR = os.path.join(BASE_DIR, "embeddings")

# 2. Validation Parameters
MIN_SIMILARITY = 0.65       
DELTA_SIMILARITY = 0.10     
CONSECUTIVE_FRAMES = 45     
DETECTION_MIN_SIZE = 20     
FACE_CROP_MARGIN_FACTOR = 0.10 

# 3. QR CONFIGURATION & Bark Sound
QR_SCAN_TIMEOUT = 10.0  # Time for QR scanning
INTRUDER_BUZZER_DURATION = 5.0 # Time for buzzer alert
QR_ALLOWED_IDS = ['PERSON001', 'PERSON002', 'PERSON003'] 
QR_ALLOWED_SET = {id.upper() for id in QR_ALLOWED_IDS} 
pygame.mixer.init()
bark_sound = pygame.mixer.Sound('Dog_Bark.wav') 

# 4. MQTT CONFIGURATION (UPDATE THIS)
MQTT_BROKER = "Your Laptop Local IP Address" # IP4 
MQTT_PORT = 1883
MQTT_COMMAND_TOPIC = "robot/command" 
MQTT_BUZZER_TOPIC = "robot/buzzer" 

#MOVEMENT TIMING
MOVE_32CM_TIME_SEC = 3.0     # Time needed for the robot to move 32 cm straight
TURN_90DEG_TIME_SEC = 2.5    # Time needed for the robot to turn 90 degrees



# Robot States 
STATE_VERIFYING_FACE = "PHASE 1: VERIFYING OWNER (45 Frames)"
STATE_VERIFIED = "OWNER CONFIRMED. AWAITING COMMAND..."
STATE_AWAITING_CMD = "PHASE 2: DETECTING GESTURE (45 Frames)"
STATE_QR_SCANNING = f"INTRUDER DETECTED. SCAN QR CODE TO OVERRIDE ({QR_SCAN_TIMEOUT}s)"
STATE_INTRUDER_ALERT = f"INTRUDER ALERT! BUZZER ON ({INTRUDER_BUZZER_DURATION}s)"
STATE_EXECUTING = "COMMAND EXECUTED. RESETTING..."

# TensorFlow Tensor Names
INPUT_TENSOR_NAME = "input:0"
EMBEDDING_TENSOR_NAME = "embeddings:0"
PHASE_TRAIN_TENSOR_NAME = "phase_train:0"
FACE_SIZE = (112, 112)

# Initialize Mediapipe and QR Detector
mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic
qr_detector = cv2.QRCodeDetector() 

# MQTT INITIALIZATION
client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)
try:
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_start() 
    print(f"✅ MQTT Client connected to {MQTT_BROKER}:{MQTT_PORT}")
except Exception as e:
    print(f" Failed to connect to MQTT broker: {e}")


#MQTT Publish

def execute_robot_command(command, owner):
    
    command_mapping = {
        "PALM": "MOVE",        
        "FIST": "STOP",       
        "LEFT-TURN": "LEFT",    
        "RIGHT-TURN": "RIGHT", 
    }

    mqtt_command = command_mapping.get(command, "STOP") 

    print(f"\n>>>> ROBOT ACTION: Owner {owner} issued command: **{command}** -> MQTT Command: **{mqtt_command}**")
    
    if mqtt_command == "MOVE":
        # Sequence for moving 32cm straight
        client.publish(MQTT_COMMAND_TOPIC, "MOVE", qos=1)
        print(f"   MQTT Published: MOVE (Start 32cm travel)")
        time.sleep(MOVE_32CM_TIME_SEC) # Wait for 32cm travel time
        client.publish(MQTT_COMMAND_TOPIC, "STOP", qos=1)
        print(f"   MQTT Published: STOP (32cm reached)")

    elif mqtt_command in ["LEFT", "RIGHT"]:
        # Sequence for 90-degree turn and subsequent straight move
        
        # 1. Turn 90 deg
        client.publish(MQTT_COMMAND_TOPIC, mqtt_command, qos=1)
        print(f"   MQTT Published: {mqtt_command} (Turning 90 deg)")
        time.sleep(TURN_90DEG_TIME_SEC) # Wait for 90 deg turn time
        client.publish(MQTT_COMMAND_TOPIC, "STOP", qos=1)
        print(f"   MQTT Published: STOP (90 deg turn complete)")
        time.sleep(0.5) # Small pause
        
        # 2. Move straight (32cm)
        client.publish(MQTT_COMMAND_TOPIC, "MOVE", qos=1)
        print(f"   MQTT Published: MOVE (Moving straight)")
        time.sleep(MOVE_32CM_TIME_SEC) # Wait for 32cm travel time
        
        # 3. Stop
        client.publish(MQTT_COMMAND_TOPIC, "STOP", qos=1)
        print(f"   MQTT Published: STOP (Movement complete)")
        
    elif mqtt_command == "STOP":
         client.publish(MQTT_COMMAND_TOPIC, "STOP", qos=1)
         print(f"   MQTT Published: STOP")
    
    print("<<<< ACTION COMPLETE. Preparing for next detection loop.")


#1. QR CODE SCANNING FUNCTION

def scan_for_qr_code(frame, allowed_ids_set):    
    data = None
    bbox = None

    try:
        data, bbox, _ = qr_detector.detectAndDecode(frame)
    except cv2.error as e:
        if "contourArea(src_points)" in str(e):
            return None 
        else:
            raise e 
            
    if data:
        person_id = data.strip().upper() 
        
        if person_id in allowed_ids_set:
            if bbox is not None:
                bbox = bbox.astype(int)
                cv2.polylines(frame, [bbox], True, (0, 255, 0), 3)
            return person_id
        else:
            if bbox is not None:
                bbox = bbox.astype(int)
                cv2.polylines(frame, [bbox], True, (0, 0, 255), 3)
            bark_sound.play() 
            return "QR_DENIED"
            
    return None

# Mediapipe Hand Gesture Recognition

def extract_hand_keypoints(results):
    #Extracts 126 raw normalized features
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([lh, rh])

#3. MOBILEFACENET Face Recognition

def load_tf_graph():
    try:
        with tf.io.gfile.GFile(PB_MODEL_PATH, "rb") as f:
            graph_def = tf.compat.v1.GraphDef()
            graph_def.ParseFromString(f.read())
        
        graph = tf.Graph()
        with graph.as_default():
            tf.import_graph_def(graph_def, name="")

        sess = tf.compat.v1.Session(graph=graph)
        input_tensor = graph.get_tensor_by_name(INPUT_TENSOR_NAME)
        embedding_tensor = graph.get_tensor_by_name(EMBEDDING_TENSOR_NAME)
        phase_train_tensor = graph.get_tensor_by_name(PHASE_TRAIN_TENSOR_NAME)
        
        return sess, input_tensor, embedding_tensor, phase_train_tensor
    except Exception as e:
        print(f"Error loading TensorFlow graph: {e}")
        return None, None, None, None

def load_known_embeddings():
    #Loads all saved owner embeddings
    known_embeddings = {}
    known_names = []
    
    for filename in os.listdir(EMBEDDINGS_DIR):
        if (filename.endswith('_centroid.npy')):
            name = filename.replace('_centroid.npy', '')
            vector = np.load(os.path.join(EMBEDDINGS_DIR, filename))
            known_embeddings[name] = vector / np.linalg.norm(vector)
            known_names.append(name)
            
    if not known_names:
        raise ValueError(f"No owner embeddings found in {EMBEDDINGS_DIR}. Ensure you ran embeddings.py!")
        
    return known_names, known_embeddings

def preprocess_face(face):
    #Resizes and normalizes
    face = cv2.resize(face, FACE_SIZE)
    face = (face.astype(np.float32) - 127.5) / 128.0
    return np.expand_dims(face, axis=0)

#4. MODEL LOADING AND INITIALIZATION 

try:
    with open(HAND_MODEL_PATH, 'rb') as f:
        hand_model_data = pickle.load(f)
    hand_model = hand_model_data['model']
    hand_le = hand_model_data['label_encoder']

    sess, input_tensor, embedding_tensor, phase_train_tensor = load_tf_graph()
    if sess is None:
        raise FileNotFoundError("Failed to initialize MobileFaceNet graph.")

    known_names, known_embeddings = load_known_embeddings()
    
    print(f"✅ Models loaded. {len(known_names)} owners registered: {', '.join(known_names)}")

except Exception as e:
    print(f"FATAL ERROR loading required files: {e}")
    if 'sess' in locals() and sess is not None:
        sess.close()
    exit()

# Initialize resources
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Cannot open camera")

# STATE VARIABLES
current_state = STATE_VERIFYING_FACE 
confirmed_owner = None
last_label = None
consecutive = 0
final_gesture_command = None
qr_scan_start_time = 0 
buzzer_start_time = 0 
buzzer_command_sent = False 

with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: continue
        
        image = frame.copy()
        
        results = None 
        if current_state == STATE_AWAITING_CMD:
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            results = holistic.process(image_rgb)
            
        # STATE LOGIC
        
        if current_state == STATE_VERIFYING_FACE:
            status_text = f"{STATE_VERIFYING_FACE} ({consecutive}/{CONSECUTIVE_FRAMES})"
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = FACE_CASCADE.detectMultiScale(gray, 1.2, 5) 

            current_label = "Unknown"
            face_successfully_processed = False
            
            if len(faces) > 0:
                (x, y, w, h) = sorted(faces, key=lambda x: x[2]*x[3], reverse=True)[0]
                
                if w >= DETECTION_MIN_SIZE:
                    m = int(FACE_CROP_MARGIN_FACTOR * min(w,h))
                    x1 = max(0, x-m); y1 = max(0, y-m)
                    x2 = min(frame.shape[1], x+w+m); y2 = min(frame.shape[0], y+h+m)
                    face = frame[y1:y2, x1:x2]
                    
                    if face.size != 0: 
                        face_successfully_processed = True
                        
                        face_input = preprocess_face(face)
                        emb = sess.run(embedding_tensor, feed_dict={input_tensor: face_input, phase_train_tensor: False})[0]
                        emb = emb / np.linalg.norm(emb) 
                        
                        similarities = [(np.dot(emb, cent), name) for name, cent in known_embeddings.items()]
                        similarities.sort(key=lambda x: x[0], reverse=True)
                        
                        best_sim = similarities[0][0] if similarities else -1.0
                        best_label = similarities[0][1] if similarities else "Unknown"
                        second_best_sim = similarities[1][0] if len(similarities) > 1 else -1.0
                        
                        if best_sim >= MIN_SIMILARITY and (best_sim - second_best_sim >= DELTA_SIMILARITY):
                            current_label = best_label
                        elif best_sim < MIN_SIMILARITY:
                            current_label = "Intruder"
                        else:
                            current_label = "Uncertain" 
                        
                        if current_label == last_label and current_label != "Uncertain":
                            consecutive += 1
                        else:
                            consecutive = 1
                            last_label = current_label
                        
                        box_color = (0, 165, 255) 
                        
                        if consecutive >= CONSECUTIVE_FRAMES:
                            if current_label == "Intruder":
                                current_state = STATE_QR_SCANNING 
                                qr_scan_start_time = time.time() 
                                box_color = (0, 0, 255) 
                            else: 
                                confirmed_owner = current_label
                                current_state = STATE_VERIFIED 
                                consecutive = 0 
                                last_label = None
                                box_color = (0, 255, 0) 
                        
                        cv2.rectangle(image, (x1,y1), (x2,y2), box_color, 2)
                        cv2.putText(image, f"{current_label} ({best_sim:.2f})", (x1, y1-10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
            
            if not face_successfully_processed:
                if consecutive > 0:
                    consecutive -= 1 
                status_text = f"{STATE_VERIFYING_FACE} (Face Lost! Rescanning...)"
                
        # QR SCANNING 10s
        elif current_state == STATE_QR_SCANNING:
            time_left = max(0, int(QR_SCAN_TIMEOUT - (time.time() - qr_scan_start_time)))
            status_text = f"{STATE_QR_SCANNING} - Time Left: {time_left}s"
            
            qr_result = scan_for_qr_code(image, QR_ALLOWED_SET)
            
            if qr_result and qr_result != "QR_DENIED":
                confirmed_owner = f"QR_OVERRIDE_{qr_result}"
                current_state = STATE_VERIFIED
                print(f"\n**** QR OVERRIDE SUCCESSFUL. Proceeding to Command Phase. Owner: {confirmed_owner} ****")
            
            elif qr_result == "QR_DENIED" or time_left <= 0:
                current_state = STATE_INTRUDER_ALERT
                buzzer_start_time = time.time() 
                print("\n**** Intruder Alert Triggered. ****")
                
        # Intruder Alert 5s Buzzer
        elif current_state == STATE_INTRUDER_ALERT:
            time_elapsed = time.time() - buzzer_start_time
            time_left = max(0, int(INTRUDER_BUZZER_DURATION - time_elapsed))
            status_text = f"{STATE_INTRUDER_ALERT} - Time Left: {time_left}s"
            
            if not buzzer_command_sent: 
                client.publish(MQTT_BUZZER_TOPIC, "ON", qos=1) 
                print("BUZZER ACTIVATION SIGNAL SENT! Waiting for 5s...")
                buzzer_command_sent = True 
            
            if time_left <= 0:
                client.publish(MQTT_BUZZER_TOPIC, "OFF", qos=1)
                current_state = STATE_VERIFYING_FACE 
                confirmed_owner = None
                buzzer_command_sent = False 
                consecutive = 0
                last_label = None
                print("\n**** Intruder Alert Ended. Restarting Face Recognition Loop. ****")
                
        # If owner then gesture recognition
        elif current_state == STATE_VERIFIED:
            buzzer_command_sent = False 
            current_state = STATE_AWAITING_CMD
            final_gesture_command = None
            consecutive = 0 
            last_label = None
            
        # 
        elif current_state == STATE_AWAITING_CMD:
            status_text = f"{STATE_AWAITING_CMD} ({confirmed_owner}) - {consecutive}/{CONSECUTIVE_FRAMES}"
            
            current_gesture = "NO_HAND_COMMAND"
            
            try:
                keypoints = extract_hand_keypoints(results)
                if not np.all(keypoints == 0):
                    prediction_index = hand_model.predict(keypoints.reshape(1, -1))[0]
                    current_gesture = hand_le.inverse_transform([prediction_index])[0].upper()
            except:
                pass
            
            if current_gesture == last_label:
                consecutive += 1
            else:
                consecutive = 1
                last_label = current_gesture
                
            if consecutive >= CONSECUTIVE_FRAMES:
                if current_gesture != "NO_HAND_COMMAND": 
                    final_gesture_command = current_gesture
                else:
                    final_gesture_command = "NO_VALID_COMMAND"
                
                current_state = STATE_EXECUTING
                consecutive = 0 
                last_label = None 
            
        # Command executing
        #loop reset
        elif current_state == STATE_EXECUTING:
            
            if final_gesture_command and final_gesture_command != "NO_VALID_COMMAND":
                execute_robot_command(final_gesture_command, confirmed_owner)
                status_text = f"CMD: **{final_gesture_command}** EXECUTED by {confirmed_owner}! Resetting loop..."
                
            else:
                execute_robot_command("STOP", confirmed_owner) 
                status_text = f"CMD: NONE DETECTED. Resetting loop..."

            cv2.putText(image, status_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow('Robot Control System (QR Integrated)', image)
            cv2.waitKey(1500) 
            
            current_state = STATE_VERIFYING_FACE 
            confirmed_owner = None
            final_gesture_command = None
            continue
        
        # Display on Terminal
        
        if current_state != STATE_EXECUTING:
            color = (255, 255, 255)
            if current_state == STATE_INTRUDER_ALERT or current_state == STATE_QR_SCANNING:
                color = (0, 0, 255)
                
            cv2.putText(image, status_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        
        if results:
            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        
        cv2.imshow('Robot Control System (QR Integrated)', image)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

client.loop_stop()
client.disconnect()
if 'sess' in locals() and sess is not None:
    sess.close()
cap.release()
cv2.destroyAllWindows()