import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ============================
# Screen setup
# ============================
screen_w, screen_h = pyautogui.size()
pyautogui.FAILSAFE = False

# ============================
# MediaPipe setup
# ============================
base_options = python.BaseOptions(
    model_asset_path="hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
)

detector = vision.HandLandmarker.create_from_options(options)

# ============================
# Webcam
# ============================
cap = cv2.VideoCapture(0)
start_time = time.time()

# ============================
# State
# ============================
prev_mouse_x = None
prev_mouse_y = None

pinch_start_time = None
scroll_mode = False
prev_index_y = None

last_click_time = 0
last_tab_time = 0
prev_palm_x = None

print("✅ Gesture Desktop running (ESC to quit)")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp_ms = int((time.time() - start_time) * 1000)
    result = detector.detect_for_video(mp_image, timestamp_ms)

    if result.hand_landmarks:
        hand = result.hand_landmarks[0]

        wrist = hand[0]
        thumb = hand[4]
        index = hand[8]
        middle = hand[12]
        ring = hand[16]
        pinky = hand[20]

        now = time.time()

        # ============================
        # CURSOR (index finger)
        # ============================
        x = int(index.x * screen_w)
        y = int(index.y * screen_h)

        if prev_mouse_x is None:
            smooth_x, smooth_y = x, y
        else:
            smooth_x = int(prev_mouse_x + (x - prev_mouse_x) * 0.35)
            smooth_y = int(prev_mouse_y + (y - prev_mouse_y) * 0.35)

        pyautogui.moveTo(smooth_x, smooth_y, duration=0)
        prev_mouse_x, prev_mouse_y = smooth_x, smooth_y

        # ============================
        # LEFT CLICK (lift middle)
        # ============================
        middle_lifted = (middle.y + 0.03) < index.y
        if middle_lifted and now - last_click_time > 0.6:
            pyautogui.click()
            print("🖱️ Click")
            last_click_time = now

        # ============================
        # SCROLL (pinch + move)
        # ============================
        pinch_dist = np.hypot(index.x - thumb.x, index.y - thumb.y)
        pinch = pinch_dist < 0.035

        if pinch:
            if pinch_start_time is None:
                pinch_start_time = now
                prev_index_y = index.y
                scroll_mode = False
            elif now - pinch_start_time > 0.25:
                scroll_mode = True
        else:
            pinch_start_time = None
            scroll_mode = False
            prev_index_y = None

        if scroll_mode and prev_index_y is not None:
            dy = index.y - prev_index_y
            if abs(dy) > 0.004:
                pyautogui.scroll(-int(dy * 1600))
            prev_index_y = index.y

        # ============================
        # TAB SWITCH ✋➡️⬅️ (OPEN PALM)
        # ============================
        fingers_open = (
            index.y < hand[6].y and
            middle.y < hand[10].y and
            ring.y < hand[14].y and
            pinky.y < hand[18].y
        )

        palm_x = wrist.x

        if fingers_open:
            if prev_palm_x is None:
                prev_palm_x = palm_x
            else:
                dx = palm_x - prev_palm_x

                if abs(dx) > 0.12 and now - last_tab_time > 0.8:
                    if dx > 0:
                        pyautogui.hotkey("command", "tab")
                        print("➡️ Next Tab")
                    else:
                        pyautogui.hotkey("command", "shift", "tab")
                        print("⬅️ Previous Tab")
                    last_tab_time = now
                    prev_palm_x = None
        else:
            prev_palm_x = None

        # ============================
        # DRAW LANDMARKS
        # ============================
        for lm in hand:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

    cv2.imshow("Gesture Desktop", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
