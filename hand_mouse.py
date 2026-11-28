import cv2
import time
import math
import os
import sys
import operator
import pyautogui
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

APP_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(APP_DIR, "hand_landmarker.task")
WINDOW_NAME = "Hand Mouse Control"

FRAME_MARGIN = 135
SMOOTHING = 7
CLICK_DIST = 40
FREEZE_DIST = 68
SCROLL_SPEED = 45

SCREEN_W, SCREEN_H = pyautogui.size()

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3
)
detector = vision.HandLandmarker.create_from_options(options)

prev_x, prev_y = SCREEN_W // 2, SCREEN_H // 2
left_pressed = False
last_right_click = 0
prev_scroll_y = None
start_ms = int(time.time() * 1000)

CONNECTIONS = (
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(0,17),(17,18),(18,19),(19,20)
)
def get_dist(p1, p2):
    x1, y1 = p1
    x2, y2 = p2
    return math.hypot(x1 - x2, y1 - y2)

def fingers_up(lm):
    tips = (8, 12, 16, 20)
    pips = (6, 10, 14, 18)
    res = list()
    for t, p in zip(tips, pips):
        _, ty = lm[t]
        _, py = lm[p]
        res.append(ty < py)
    return res

def main():
    global prev_x, prev_y, left_pressed, last_right_click, prev_scroll_y
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("Camera not found!")
        return
    cv2.namedWindow(WINDOW_NAME)

    while True:
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        cv2.rectangle(frame, (FRAME_MARGIN, FRAME_MARGIN), (w - FRAME_MARGIN, h - FRAME_MARGIN), (255, 0, 255), 2)

        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)

        rgb_frame = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        ts_ms = int(time.time() * 1000) - start_ms
        result = detector.detect_for_video(mp_image, ts_ms)

        status = "No Hand"
        status_color = (150, 150, 150)

        if result.hand_landmarks:
            hand_lm = next(iter(result.hand_landmarks))
            lm = list()
            for pt in hand_lm:
                lm.append((int(pt.x * w), int(pt.y * h)))

            for a_idx, b_idx in CONNECTIONS:
                cv2.line(frame, lm[a_idx], lm[b_idx], (0, 200, 0), 2)
            for idx in (4, 8, 12, 16, 20):
                cv2.circle(frame, lm[idx], 6, (0, 255, 255), -1)

            up_idx, up_mid, up_ring, up_pinky = fingers_up(lm)
            thumb_tip, index_mcp, index_tip, middle_tip = operator.itemgetter(4, 5, 8, 12)(lm)
            cv2.circle(frame, index_mcp, 8, (255, 0, 255), -1)
            ix, iy = index_mcp

            if not (up_idx or up_mid or up_ring or up_pinky):
                status = "PAUSE (Fist)"
                status_color = (0, 165, 255)
                prev_scroll_y = None
                if left_pressed:
                    pyautogui.mouseUp()
                    left_pressed = False

            elif up_idx and up_mid and not up_ring and not up_pinky and get_dist(thumb_tip, middle_tip) > CLICK_DIST:
                status = "SCROLL MODE"
                status_color = (255, 200, 0)
                if prev_scroll_y is not None:
                    dy = prev_scroll_y - iy
                    if abs(dy) > 4:
                        pyautogui.scroll(int(dy * SCROLL_SPEED / 10))
                prev_scroll_y = iy

            else:
                prev_scroll_y = None
                dist_left = get_dist(thumb_tip, index_tip)
                dist_right = get_dist(thumb_tip, middle_tip)

                raw_x = (ix - FRAME_MARGIN) * SCREEN_W / (w - 2 * FRAME_MARGIN)
                raw_y = (iy - FRAME_MARGIN) * SCREEN_H / (h - 2 * FRAME_MARGIN)
                raw_x = max(0, min(SCREEN_W - 1, raw_x))
                raw_y = max(0, min(SCREEN_H - 1, raw_y))

                # Двигаем курсор только когда пальцы разжаты ИЛИ когда уже зажали перетаскивание
                if (dist_left >= FREEZE_DIST and dist_right >= FREEZE_DIST and not left_pressed) or (left_pressed and dist_left < CLICK_DIST):
                    curr_x = prev_x + (raw_x - prev_x) / SMOOTHING
                    curr_y = prev_y + (raw_y - prev_y) / SMOOTHING
                    pyautogui.moveTo(int(curr_x), int(curr_y))
                    prev_x, prev_y = curr_x, curr_y

                if dist_left < CLICK_DIST:
                    status = "LEFT CLICK / DRAG"
                    status_color = (0, 255, 0)
                    cv2.circle(frame, index_tip, 12, (0, 255, 0), -1)
                    if not left_pressed:
                        pyautogui.mouseDown()
                        left_pressed = True
                else:
                    if left_pressed:
                        pyautogui.mouseUp()
                        left_pressed = False
                    if dist_left < FREEZE_DIST or dist_right < FREEZE_DIST:
                        status = "AIM LOCK (Click Ready)"
                        status_color = (255, 255, 0)
                    else:
                        status = "MOVE"
                        status_color = (0, 255, 255)

                if dist_right < CLICK_DIST and (time.time() - last_right_click > 0.6):
                    status = "RIGHT CLICK"
                    status_color = (0, 100, 255)
                    cv2.circle(frame, middle_tip, 12, (0, 100, 255), -1)
                    pyautogui.rightClick()
                    last_right_click = time.time()

        cv2.rectangle(frame, (10, 10), (310, 45), (0, 0, 0), -1)
        cv2.putText(frame, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        cv2.imshow(WINDOW_NAME, frame)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            break

    if left_pressed:
        pyautogui.mouseUp()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()


