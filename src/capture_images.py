import cv2
import os

# Image store path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), "data")
os.makedirs(DATA_DIR, exist_ok=True)
print(f"📸 Images will be saved to: {DATA_DIR}")


cam = cv2.VideoCapture(0)
if not cam.isOpened():
    raise SystemExit("Could not open webcam")

print("Capture mode. Press SPACE to save an image, 'n' to set/change person name, 'q' to quit.")

person_name = input("Enter person name (e.g. Talha): ").strip()
if person_name == "":
    person_name = "person"

out_dir = os.path.join(DATA_DIR, person_name)
os.makedirs(out_dir, exist_ok=True)
count = len([f for f in os.listdir(out_dir) if f.lower().endswith(('.jpg','.png'))])

while True:
    ret, frame = cam.read()
    if not ret:
        break
    display = frame.copy()
    cv2.putText(display, f"Person: {person_name} | Saved: {count}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.imshow("Capture Faces (SPACE save, n new person, q quit)", display)
    key = cv2.waitKey(1) & 0xFF

    if key == 32:  # SPACE
        img_name = f"{count:03d}.jpg"
        path = os.path.join(out_dir, img_name)
        cv2.imwrite(path, frame)
        print("Saved", path)
        count += 1
    elif key == ord('n'):
        person_name = input("Enter new person name: ").strip()
        if person_name == "":
            person_name = "person"
        out_dir = os.path.join(DATA_DIR, person_name)
        os.makedirs(out_dir, exist_ok=True)
        count = len([f for f in os.listdir(out_dir) if f.lower().endswith(('.jpg','.png'))])
    elif key == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
