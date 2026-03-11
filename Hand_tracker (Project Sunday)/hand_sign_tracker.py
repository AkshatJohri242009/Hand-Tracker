import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import math
import time

# =============== CONFIG ===============
ui_alpha = 0.7            # Transparency for HUD

current_action = ""
current_gesture = ""
volume_level = 50         # Fake volume bar (0–100)

gun_pinch_active = False
gun_prev_y = None

# Tunable gesture parameters (adjust to your camera / hand)
PINCH_THRESHOLD = 0.055    # Distance in normalized coords; higher = easier pinch
BUFFER_SIZE = 5            # Frames required for stable gesture (lower = faster, higher = more stable)
COOLDOWN_FRAMES = 12       # Frames to wait before repeating big actions like ALT+TAB

gesture_buffer = []
gesture_cooldown = 0
last_action = None

last_finger_states = [0, 0, 0, 0, 0]  # Thumb, Index, Middle, Ring, Pinky

# =============== MEDIAPIPE SETUP ===============
model_path = "hand_landmarker.task"

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
RunningMode = vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)
landmarker = HandLandmarker.create_from_options(options)

# Use HAND_CONNECTIONS from the classic solutions for pretty lines
mp_hands = mp.solutions.hands
HAND_CONNECTIONS = mp_hands.HAND_CONNECTIONS

# =============== CAMERA ===============
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Increase camera area / resolution (Jarvis-style wide view)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

frame_id = 0  # manual frame counter for simple animations


# =============== GESTURE HELPERS ===============
def get_finger_states(hand_landmarks):
    fingers = []

    # Thumb (x-axis check)
    fingers.append(1 if hand_landmarks[4].x < hand_landmarks[3].x else 0)

    # Other fingers (y-axis check)
    fingers.append(1 if hand_landmarks[8].y < hand_landmarks[6].y else 0)   # Index
    fingers.append(1 if hand_landmarks[12].y < hand_landmarks[10].y else 0) # Middle
    fingers.append(1 if hand_landmarks[16].y < hand_landmarks[14].y else 0) # Ring
    fingers.append(1 if hand_landmarks[20].y < hand_landmarks[18].y else 0) # Pinky

    return fingers


def identify_gesture(fingers):
    if fingers == [0, 0, 0, 0, 0]:
        return "FIST ✊"
    elif fingers == [0, 1, 1, 0, 0]:
        return "PEACE ✌️"
    elif fingers == [0, 1, 1, 0, 1]:
        return "ROCKSTAR 🤘"
    elif fingers == [0, 0, 0, 0, 1]:
        return "PINKY PROMISE 🤙"
    elif fingers == [1, 1, 1, 1, 1]:
        return "OPEN PALM ✋"
    elif fingers == [1, 1, 0, 0, 0]:
        return "GUN 🔫"
    else:
        return "UNKNOWN"


def get_stable_gesture(buffer):
    if len(buffer) < BUFFER_SIZE:
        return None

    # Simple majority vote
    unique = set(buffer)
    best = None
    best_count = 0
    for g in unique:
        c = buffer.count(g)
        if c > best_count:
            best = g
            best_count = c
    return best


def gun_direction(hand):
    index_tip = hand[8]
    index_base = hand[5]

    dx = index_tip.x - index_base.x
    dy = index_tip.y - index_base.y

    # Ensure it's mostly horizontal
    if abs(dx) > abs(dy):
        return "LEFT" if dx < 0 else "RIGHT"
    else:
        return "VERTICAL"


gesture_actions = {
    "FIST ✊": "PAUSE",
    "PEACE ✌️": "NEXT",
    "ROCKSTAR 🤘": "VOLUME UP",
    "PINKY PROMISE 🤙": "VOLUME DOWN",
    "OPEN PALM ✋": "PLAY",
}


# =============== JARVIS-STYLE DRAWING ===============
def draw_jarvis_grid(frame, color=(80, 180, 255)):
    h, w, _ = frame.shape
    step = 80
    # Vertical lines
    for x in range(0, w, step):
        cv2.line(frame, (x, 0), (x, h), color, 1, lineType=cv2.LINE_AA)
    # Horizontal lines
    for y in range(0, h, step):
        cv2.line(frame, (0, y), (w, y), color, 1, lineType=cv2.LINE_AA)

    # Center crosshair
    cx, cy = w // 2, h // 2
    cross_len = 25
    cv2.line(frame, (cx - cross_len, cy), (cx + cross_len, cy), color, 2)
    cv2.line(frame, (cx, cy - cross_len), (cx, cy + cross_len), color, 2)
    cv2.circle(frame, (cx, cy), 6, color, 2)


def draw_rotating_arcs(frame, center, frame_id, color=(0, 255, 255)):
    x, y = center
    # Rotating angle
    angle = (frame_id * 4) % 360
    radius1 = 60
    radius2 = 90

    # Outer arcs
    cv2.ellipse(frame, (x, y), (radius1, radius1), angle, 20, 260, color, 2, lineType=cv2.LINE_AA)
    cv2.ellipse(frame, (x, y), (radius2, radius2), -angle, 120, 340, color, 2, lineType=cv2.LINE_AA)

    # Small orbiting dot on outer radius
    rad = math.radians(angle)
    dx = int(radius2 * math.cos(rad))
    dy = int(radius2 * math.sin(rad))
    cv2.circle(frame, (x + dx, y + dy), 5, color, -1, lineType=cv2.LINE_AA)


def draw_jarvis_hand(frame, hand_landmarks, frame_id, color=(255, 255, 0)):
    h, w, _ = frame.shape

    # Animated radius for a pulsing effect
    pulse = 2 + int(2 * math.sin(frame_id / 5.0))

    # Draw connections with glow
    for connection in HAND_CONNECTIONS:
        start_idx = connection[0]
        end_idx = connection[1]
        x1 = int(hand_landmarks[start_idx].x * w)
        y1 = int(hand_landmarks[start_idx].y * h)
        x2 = int(hand_landmarks[end_idx].x * w)
        y2 = int(hand_landmarks[end_idx].y * h)

        cv2.line(frame, (x1, y1), (x2, y2), (70, 220, 255), 2, lineType=cv2.LINE_AA)
        cv2.line(frame, (x1, y1), (x2, y2), (0, 120, 255), 1, lineType=cv2.LINE_AA)

    # Draw landmarks as glowing circles
    for lm in hand_landmarks:
        cx = int(lm.x * w)
        cy = int(lm.y * h)

        # Outer glow
        cv2.circle(frame, (cx, cy), 6 + pulse, (0, 255, 255), 1, lineType=cv2.LINE_AA)
        # Inner solid
        cv2.circle(frame, (cx, cy), 3, color, -1, lineType=cv2.LINE_AA)

    # Palm center for rotating arcs (use wrist + MCPs)
    palm_ids = [0, 5, 9, 13, 17]
    px = sum(hand_landmarks[i].x for i in palm_ids) / len(palm_ids)
    py = sum(hand_landmarks[i].y for i in palm_ids) / len(palm_ids)
    center = (int(px * w), int(py * h))

    draw_rotating_arcs(frame, center, frame_id)


def draw_hud(frame, gesture, action, volume, finger_states, frame_id):
    overlay = frame.copy()
    h, w, _ = frame.shape

    # Jarvis HUD panel (top-left)
    panel_w = 420
    panel_h = 210
    cv2.rectangle(overlay, (20, 20), (20 + panel_w, 20 + panel_h), (10, 20, 50), -1)
    frame[:] = cv2.addWeighted(overlay, ui_alpha, frame, 1 - ui_alpha, 0)

    # Accent lines
    cv2.rectangle(frame, (20, 20), (20 + panel_w, 20 + panel_h), (0, 255, 255), 1)
    cv2.line(frame, (20, 60), (20 + panel_w, 60), (0, 255, 255), 1)

    # Moving bar for a subtle animation
    bar_x = 20 + (frame_id * 4) % (panel_w - 60)
    cv2.line(frame, (bar_x, 20), (bar_x + 40, 20), (255, 255, 255), 2)

    # Text info
    cv2.putText(frame, "JARVIS HAND INTERFACE", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.putText(frame, f"Gesture : {gesture}", (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(frame, f"Action  : {action}", (30, 125),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 200, 255), 2)

    # Volume bar
    if volume is not None:
        vol_panel_y = 145
        full_w = panel_w - 60
        filled_w = int((volume / 100) * full_w)

        cv2.putText(frame, "Volume", (30, vol_panel_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.rectangle(frame, (30, vol_panel_y), (30 + full_w, vol_panel_y + 18),
                      (50, 120, 200), 2)
        cv2.rectangle(frame, (30, vol_panel_y), (30 + filled_w, vol_panel_y + 18),
                      (0, 255, 150), -1)

    # Per-finger status indicators (Jarvis-style dots)
    finger_names = ["T", "I", "M", "R", "P"]
    base_x = 30
    base_y = 190
    spacing = 55

    cv2.putText(frame, "FINGERS", (base_x, base_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    for i, state in enumerate(finger_states):
        cx = base_x + i * spacing
        cy = base_y + 10

        if state == 1:  # finger up
            color_fill = (0, 255, 180)
            color_edge = (0, 255, 255)
        else:           # finger down
            color_fill = (30, 60, 80)
            color_edge = (80, 150, 200)

        cv2.circle(frame, (cx, cy), 10, color_edge, 2, lineType=cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 7, color_fill, -1, lineType=cv2.LINE_AA)

        cv2.putText(frame, finger_names[i], (cx - 6, cy + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)


# =============== MAIN LOOP ===============
previous_y = None
pinch_active = False
last_volume_update_time = 0
VOLUME_UPDATE_INTERVAL = 0.12  # seconds between volume changes


while True:
    success, frame = cap.read()
    if not success:
        break

    frame_id += 1
    timestamp_ms = frame_id * 33  # ~30 FPS

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    # Draw Jarvis-style background grid
    draw_jarvis_grid(frame)

    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            # Jarvis-style hand overlay with arcs
            draw_jarvis_hand(frame, hand, frame_id)

            # ---- PINCH DETECTION (generic pinch volume) ----
            thumb_tip = hand[4]
            index_tip = hand[8]

            distance = math.hypot(
                thumb_tip.x - index_tip.x,
                thumb_tip.y - index_tip.y
            )

            h, w, _ = frame.shape
            delta_thresh_px = int(h * 0.025)  # movement threshold ~2.5% of screen height

            if distance < PINCH_THRESHOLD:
                pinch_active = True
                pinch_y = int((thumb_tip.y + index_tip.y) / 2 * h)

                now = time.time()
                if previous_y is not None and (now - last_volume_update_time) > VOLUME_UPDATE_INTERVAL:
                    if pinch_y < previous_y - delta_thresh_px:
                        pyautogui.press("volumeup")
                        volume_level = min(100, volume_level + 2)
                        last_volume_update_time = now
                    elif pinch_y > previous_y + delta_thresh_px:
                        pyautogui.press("volumedown")
                        volume_level = max(0, volume_level - 2)
                        last_volume_update_time = now

                previous_y = pinch_y

                cv2.putText(
                    frame,
                    "PINCH VOLUME CONTROL",
                    (40, h - 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

            else:
                pinch_active = False
                previous_y = None

            # Gesture logic
            finger_states = get_finger_states(hand)
            last_finger_states = finger_states[:]  # copy for HUD display
            current_gesture = identify_gesture(finger_states)
            gesture_buffer.append(current_gesture)

            if len(gesture_buffer) > BUFFER_SIZE:
                gesture_buffer.pop(0)

            stable_gesture = get_stable_gesture(gesture_buffer)
            action = None

            if stable_gesture:
                # ---------- GUN + PINCH (Jarvis gesture) ----------
                if stable_gesture == "GUN 🔫":
                    thumb = hand[4]
                    index = hand[8]
                    pinch_dist = math.hypot(thumb.x - index.x, thumb.y - index.y)

                    gun_delta_thresh_px = int(h * 0.02)

                    if pinch_dist < PINCH_THRESHOLD:
                        gun_pinch_active = True
                        pinch_y = int((thumb.y + index.y) / 2 * h)

                        now = time.time()
                        if gun_prev_y is not None and (now - last_volume_update_time) > VOLUME_UPDATE_INTERVAL:
                            if pinch_y < gun_prev_y - gun_delta_thresh_px:
                                pyautogui.press("volumeup")
                                volume_level = min(100, volume_level + 3)
                                last_volume_update_time = now
                            elif pinch_y > gun_prev_y + gun_delta_thresh_px:
                                pyautogui.press("volumedown")
                                volume_level = max(0, volume_level - 3)
                                last_volume_update_time = now

                        gun_prev_y = pinch_y
                        current_action = "GUN PINCH VOLUME"

                    else:
                        gun_prev_y = None
                        gun_pinch_active = False

                    # Lateral gun swipe for ALT+TAB
                    if gesture_cooldown == 0:
                        direction = gun_direction(hand)
                        if direction == "LEFT":
                            action = "ALT_TAB_FORWARD"
                        elif direction == "RIGHT":
                            action = "ALT_TAB_BACKWARD"

                # -------- OTHER GESTURES --------
                elif stable_gesture in gesture_actions:
                    action = gesture_actions[stable_gesture]

                # -------- EXECUTE ACTION (single clean block) --------
                if action and action != last_action:
                    if action == "ALT_TAB_FORWARD":
                        pyautogui.keyDown("alt")
                        pyautogui.press("tab")
                        pyautogui.keyUp("alt")
                        gesture_cooldown = COOLDOWN_FRAMES

                    elif action == "ALT_TAB_BACKWARD":
                        pyautogui.keyDown("alt")
                        pyautogui.keyDown("shift")
                        pyautogui.press("tab")
                        pyautogui.keyUp("shift")
                        pyautogui.keyUp("alt")
                        gesture_cooldown = COOLDOWN_FRAMES

                    elif action == "NEXT":
                        pyautogui.press("right")

                    elif action == "PAUSE":
                        pyautogui.press("space")

                    elif action == "PLAY":
                        pyautogui.press("space")

                    elif action == "VOLUME UP":
                        pyautogui.press("volumeup")
                        volume_level = min(100, volume_level + 5)

                    elif action == "VOLUME DOWN":
                        pyautogui.press("volumedown")
                        volume_level = max(0, volume_level - 5)

                    last_action = action
                    current_action = action

                # Reduce cooldown each frame
                if gesture_cooldown > 0:
                    gesture_cooldown -= 1

            cv2.putText(
                frame,
                "HAND TRACKED",
                (40, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

    # Jarvis HUD (uses last_finger_states + current gesture/action)
    draw_hud(frame, current_gesture, current_action, volume_level, last_finger_states, frame_id)

    cv2.imshow("JARVIS Hand Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()