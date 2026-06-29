import os
import cv2
import numpy as np
import tensorflow as tf
import os

# Paths for models
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  
PROJECT_DIR = os.path.dirname(BASE_DIR)               

MODEL_PATH = r"MobileFaceNet_TF-master/arch/pretrained_model/MobileFaceNet_9925_9680.pb"
DATA_DIR = os.path.join(PROJECT_DIR, "data")          
OUT_DIR = os.path.join(PROJECT_DIR, "embeddings")      

# Face image size
FACE_SIZE = (112, 112)

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

print(f"📸 Images will be saved to: {DATA_DIR}")
print(f"🧠 Embeddings will be saved to: {OUT_DIR}")
print(f"📦 Model path: {MODEL_PATH}")

# load frozen graph
def load_graph(pb_path):
    with tf.io.gfile.GFile(pb_path, "rb") as f:
        graph_def = tf.compat.v1.GraphDef()
        graph_def.ParseFromString(f.read())
    g = tf.Graph()
    with g.as_default():
        tf.import_graph_def(graph_def, name="")
    return g

graph = load_graph(MODEL_PATH)
sess = tf.compat.v1.Session(graph=graph)

input_tensor = graph.get_tensor_by_name("input:0")
embedding_tensor = graph.get_tensor_by_name("embeddings:0")
phase_train_tensor = graph.get_tensor_by_name("phase_train:0")

# Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def preprocess_face(face):
    face = cv2.resize(face, FACE_SIZE)
    face = (face.astype(np.float32) - 127.5) / 128.0  # MobileFaceNet style
    return np.expand_dims(face, axis=0)

def get_face_from_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5)
    if len(faces) == 0:
        return None
    # choose largest face
    faces = sorted(faces, key=lambda x: x[2]*x[3], reverse=True)
    (x,y,w,h) = faces[0]
    # add small margin
    m = int(0.1 * min(w,h))
    x1 = max(0, x-m); y1 = max(0, y-m)
    x2 = min(img.shape[1], x+w+m); y2 = min(img.shape[0], y+h+m)
    return img[y1:y2, x1:x2]

all_embeddings = []
all_labels = []

for person in sorted(os.listdir(DATA_DIR)):
    person_dir = os.path.join(DATA_DIR, person)
    if not os.path.isdir(person_dir):
        continue
    person_embs = []
    print("Processing person:", person)
    for fname in sorted(os.listdir(person_dir)):
        if not fname.lower().endswith((".jpg",".png",".jpeg")):
            continue
        path = os.path.join(person_dir, fname)
        img = cv2.imread(path)
        if img is None:
            continue
        face = get_face_from_image(img)
        if face is None:
            print("  WARNING: no face detected in", path)
            continue
        inp = preprocess_face(face)
        emb = sess.run(embedding_tensor, feed_dict={input_tensor: inp, phase_train_tensor: False})[0]
        emb = emb / np.linalg.norm(emb)
        person_embs.append(emb)
    if len(person_embs) == 0:
        print("  No valid faces for", person)
        continue
    # Save per-person embeddings and centroid
    centroid = np.mean(person_embs, axis=0)
    centroid = centroid / np.linalg.norm(centroid)
    for e in person_embs:
        all_embeddings.append(e)
        all_labels.append(person)
    np.save(os.path.join(OUT_DIR, f"{person}_embs.npy"), np.array(person_embs))
    np.save(os.path.join(OUT_DIR, f"{person}_centroid.npy"), centroid)
    print(f"  Saved {len(person_embs)} embeddings for {person}")

# save global arrays
np.save(os.path.join(OUT_DIR, "all_embeddings.npy"), np.array(all_embeddings))
np.save(os.path.join(OUT_DIR, "all_labels.npy"), np.array(all_labels))
print("Done. Saved embeddings to", OUT_DIR)
