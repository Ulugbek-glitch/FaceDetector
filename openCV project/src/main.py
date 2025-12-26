import cv2
import math
from detector import FaceDetector
from capture import prepare_frame, save_frame

# ---------- CONFIG ----------
CASCADE_PATH = "/Users/ulugbekrahmonov/Documents/openCV project/models/haarcascade_frontalface_default.xml"
MIN_FACE_AREA = 120 * 120          # face must be large enough
STABLE_FRAMES_REQUIRED = 5         # face must be stable for N frames
POSITION_THRESHOLD = 50            # pixels
SIZE_THRESHOLD = 0.25              # 25% size difference
# ----------------------------

detector = FaceDetector(CASCADE_PATH)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera error")
    exit()

stable_counter = 0
last_saved_box = None

def box_center(box):
    x, y, w, h = box
    return x + w // 2, y + h // 2

def is_same_face(box1, box2):
    cx1, cy1 = box_center(box1)
    cx2, cy2 = box_center(box2)

    distance = math.hypot(cx1 - cx2, cy1 - cy2)

    size_diff = abs(box1[2]*box1[3] - box2[2]*box2[3]) / (box1[2]*box1[3])

    return distance < POSITION_THRESHOLD and size_diff < SIZE_THRESHOLD


while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = detector.detect(frame)

    if len(faces) == 0:
        stable_counter = 0
        last_saved_box = None
        cv2.imshow("Camera Feed", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    # ✅ select largest face (closest person)
    faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
    x, y, w, h = faces[0]

    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    face_area = w * h

    if face_area < MIN_FACE_AREA:
        stable_counter = 0
    else:
        if last_saved_box is None:
            stable_counter += 1
        else:
            if is_same_face((x,y,w,h), last_saved_box):
                stable_counter = 0
            else:
                stable_counter += 1

    if stable_counter >= STABLE_FRAMES_REQUIRED:
        prepared = prepare_frame(frame)
        image_path, timestamp = save_frame(prepared)

        print(f"Captured: {image_path}")

        last_saved_box = (x, y, w, h)
        stable_counter = 0

    cv2.imshow("Camera Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
