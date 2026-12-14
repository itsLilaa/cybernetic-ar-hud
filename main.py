import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import math
import time

hand_options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path='hand_landmarker.task'),
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
hand_detector = vision.HandLandmarker.create_from_options(hand_options)

face_options = vision.FaceDetectorOptions(
    base_options=python.BaseOptions(model_asset_path='blaze_face_short_range.tflite'),
    min_detection_confidence=0.6
)
face_detector = vision.FaceDetector.create_from_options(face_options)

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(0,17),(17,18),(18,19),(19,20)
]

CYAN = (255, 230, 0)
GREEN = (80, 255, 80)
ORANGE = (0, 165, 255)
prev_time = 0
angle_offset = 0

def draw_rotating_reticle(img, center, radius, angle, color):
    cx, cy = center
    cv2.circle(img, (cx, cy), radius, color, 2)
    cv2.circle(img, (cx, cy), int(radius * 0.65), color, 1)
    for i in range(8):
        theta = math.radians(angle + i * 45)
        x1 = int(cx + radius * 0.4 * math.cos(theta))
        y1 = int(cy + radius * 0.4 * math.sin(theta))
        x2 = int(cx + radius * 1.25 * math.cos(theta))
        y2 = int(cy + radius * 1.25 * math.sin(theta))
        cv2.line(img, (x1, y1), (x2, y2), color, 2)
        cv2.circle(img, (x2, y2), 5, (255, 255, 255), cv2.FILLED)
        cv2.circle(img, (x2, y2), 7, color, 1)

def draw_neural_graph(img, activation_level):
    layers = [
        [(60, 460), (60, 515), (60, 570), (60, 625)],
        [(135, 485), (135, 542), (135, 600)],
        [(210, 515), (210, 570)]
    ]
    for l in range(len(layers) - 1):
        for p1 in layers[l]:
            for p2 in layers[l + 1]:
                cv2.line(img, p1, p2, (180, 180, 100), 1)
    for l_idx, layer in enumerate(layers):
        for n_idx, pt in enumerate(layer):
            pulse = int(6 + 4 * math.sin(activation_level + l_idx + n_idx))
            cv2.circle(img, pt, pulse, CYAN, cv2.FILLED)
            cv2.circle(img, pt, pulse + 2, (255, 255, 255), 1)

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (20, 15, 5), cv2.FILLED)
    img = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

    face_res = face_detector.detect(mp_image)
    hand_res = hand_detector.detect(mp_image)

    face_status = "BIOMETRIC: SCANNING..."
    gesture_status = "GESTURE: NO HAND"
    charge_pct = 0.0

    if face_res.detections:
        face_status = "BIOMETRIC: FACE DETECTED"
        bbox = face_res.detections[0].bounding_box
        fx, fy, fw, fh = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height
        cv2.rectangle(img, (fx, fy), (fx + fw, fy + fh), CYAN, 2)
        scan_y = int(fy + (fh * (0.5 + 0.45 * math.sin(time.time() * 3))))
        cv2.line(img, (fx, scan_y), (fx + fw, scan_y), GREEN, 2)
        cv2.rectangle(img, (fx - 45, fy + 40), (fx - 10, fy + 110), CYAN, 2)
        cv2.rectangle(img, (fx + fw + 10, fy + 40), (fx + fw + 45, fy + 110), CYAN, 2)

    angle_offset = (angle_offset + 3) % 360
    if hand_res.hand_landmarks:
        lms = hand_res.hand_landmarks[0]
        pts = [(int(pt.x * w), int(pt.y * h)) for pt in lms]

        for a, b in HAND_CONNECTIONS:
            cv2.line(img, pts[a], pts[b], CYAN, 2)
        for pt in pts:
            cv2.circle(img, pt, 4, (255, 255, 255), cv2.FILLED)

        fingers_up = [
            pts[8][1] < pts[6][1],
            pts[12][1] < pts[10][1],
            pts[16][1] < pts[14][1],
            pts[20][1] < pts[18][1]
        ]
        num_up = sum(fingers_up)
        palm_center = pts[9]

        if num_up >= 4:
            gesture_status = "GESTURE: OPEN_PALM"
            charge_pct = 100.0
            draw_rotating_reticle(img, palm_center, 55, angle_offset, CYAN)
        elif num_up == 0:
            gesture_status = "GESTURE: CLOSED_FIST"
            charge_pct = 25.0
            draw_rotating_reticle(img, palm_center, 35, -angle_offset * 2, ORANGE)
        else:
            gesture_status = "GESTURE: TACTICAL_MODE"
            charge_pct = 65.0
            draw_rotating_reticle(img, pts[8], 30, angle_offset * 1.5, GREEN)

    curr_time = time.time()
    fps = int(1 / max(curr_time - prev_time, 1e-5))
    prev_time = curr_time

    cv2.rectangle(img, (w - 310, 25), (w - 25, 215), CYAN, 2)
    cv2.putText(img, f"ARM TRACKING: FPS: {fps}", (w - 305, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREEN, 2)
    cv2.putText(img, "SYSTEM STATUS", (w - 295, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, CYAN, 2)
    cv2.putText(img, "NEURAL LINK: ACTIVE", (w - 295, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1)
    cv2.putText(img, "BIOMETRIC SCAN: OK", (w - 295, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1)
    cv2.putText(img, f"TIMESTAMP: {int(curr_time)}", (w - 295, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1)
    cv2.putText(img, "PROTOCOL: AR-HUD V1", (w - 295, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1)
    cv2.putText(img, "STATUS: OPERATIONAL", (w - 295, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1)

    draw_neural_graph(img, curr_time * 4)
    cv2.putText(img, gesture_status, (30, h - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65, CYAN, 2)
    cv2.putText(img, face_status, (30, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, GREEN, 2)

    cv2.putText(img, f"ar_core_sync: {charge_pct:.1f}% complete", (w - 360, h - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ORANGE, 2)
    cv2.rectangle(img, (w - 360, h - 55), (w - 40, h - 42), ORANGE, 1)
    cv2.rectangle(img, (w - 360, h - 55), (int(w - 360 + 320 * (charge_pct / 100)), h - 42), ORANGE, cv2.FILLED)

    cv2.imshow("Cybernetic Hand Tracking AR HUD", img)
    if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')):
        break

cap.release()
cv2.destroyAllWindows()
