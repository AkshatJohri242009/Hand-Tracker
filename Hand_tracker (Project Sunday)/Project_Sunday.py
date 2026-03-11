import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import math
import time
import threading
import queue
from pathlib import Path

VOICE_FEATURES = True
VOICE_IMPORT_ERROR = ""
try:
    from audio_utils import AudioConfig
    from voice_enrollment import enroll_voice, load_voice_profile
    from voice_verification import verify_voice
    from speech_recognition import WhisperTranscriber, record_and_transcribe
    from ai_processor import generate_response
    from voice_output import Speaker
except Exception as e:
    VOICE_FEATURES = False
    VOICE_IMPORT_ERROR = str(e)

# =============== HAND CONNECTIONS (no mp.solutions needed) ===============
# Copied from MediaPipe Hands documentation
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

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

# =============== VOICE CONFIG ===============
VOICE_PROFILE_PATH = Path("voice_profile.pkl")
VOICE_VERIFY_THRESHOLD = 0.70
VOICE_ENROLL_DURATION_S = 4.0
VOICE_VERIFY_SAMPLE_S = 2.5
WHISPER_MODEL_NAME = "base"  # tiny, base, small, medium, large
# Silence detection (voice command stop): tune for your room
VOICE_SILENCE_RMS_THRESHOLD = 0.012   # higher = more background/white noise counts as silence
VOICE_SILENCE_DURATION_S = 1.0       # seconds of silence before stopping (longer = wait more)
VOICE_START_RMS_THRESHOLD = 0.015    # threshold to detect when you start speaking
VOICE_NOISE_REDUCTION = True         # apply high-pass + noise gate before transcription
# AI: "openai" = ChatGPT only (internet + OPENAI_API_KEY), "local" = local_ai only, "auto" = ChatGPT if key else local
VOICE_AI_MODE = "auto"

# =============== MEDIAPIPE SETUP ===============
model_path = "hand_landmarker.task"

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
RunningMode = vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)
landmarker = HandLandmarker.create_from_options(options)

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


def compute_hand_openness(hand_landmarks):
    """
    Returns openness in [0, 1]:
    0  ~ tight fist / claw
    1  ~ fully open hand
    """
    # Palm center
    palm_ids = [0, 5, 9, 13, 17]
    px = sum(hand_landmarks[i].x for i in palm_ids) / len(palm_ids)
    py = sum(hand_landmarks[i].y for i in palm_ids) / len(palm_ids)

    # Distances from palm to fingertips
    tip_ids = [4, 8, 12, 16, 20]
    dists = []
    for tid in tip_ids:
        dx = hand_landmarks[tid].x - px
        dy = hand_landmarks[tid].y - py
        dists.append(math.sqrt(dx * dx + dy * dy))

    if not dists:
        return 0.0

    avg_dist = sum(dists) / len(dists)

    # Map avg_dist from [min, max] → [0, 1]
    # Tweak these two numbers to fit your camera/hand
    min_d = 0.05   # very closed
    max_d = 0.25   # very open

    openness = (avg_dist - min_d) / (max_d - min_d)
    if openness < 0.0:
        openness = 0.0
    if openness > 1.0:
        openness = 1.0
    return openness


# =============== JARVIS-STYLE DRAWING ===============
def draw_rotating_arcs(frame, center, frame_id, openness, color=(0, 255, 255)):
    x, y = center
    angle = (frame_id * 4) % 360

    # Radii grow/shrink with openness
    base_inner = 40
    base_outer = 70
    radius1 = int(base_inner + openness * 35)   # inner ring
    radius2 = int(base_outer + openness * 45)   # outer ring
    radius3 = int(radius2 + 20)                 # far ring

    # Inner solid ring
    cv2.ellipse(frame, (x, y), (radius1, radius1),
                angle, 0, 360, (0, 220, 255), 2, lineType=cv2.LINE_AA)

    # Middle broken ring (Iron‑Man HUD style)
    cv2.ellipse(frame, (x, y), (radius2, radius2),
                -angle, 20, 140, (255, 255, 255), 2, lineType=cv2.LINE_AA)
    cv2.ellipse(frame, (x, y), (radius2, radius2),
                -angle, 200, 320, (255, 255, 255), 2, lineType=cv2.LINE_AA)

    # Outer faint guide ring with ticks
    cv2.ellipse(frame, (x, y), (radius3, radius3),
                angle / 2, 0, 360, (80, 180, 255), 1, lineType=cv2.LINE_AA)

    # Radial ticks
    for i in range(0, 360, 30):
        rad = math.radians(i + angle)
        x1 = int(x + radius2 * math.cos(rad))
        y1 = int(y + radius2 * math.sin(rad))
        x2 = int(x + (radius2 + 10) * math.cos(rad))
        y2 = int(y + (radius2 + 10) * math.sin(rad))
        cv2.line(frame, (x1, y1), (x2, y2), (0, 200, 255), 1, lineType=cv2.LINE_AA)

    # Small orbiting dot on middle radius
    rad = math.radians(angle * 1.5)
    dx = int(radius2 * math.cos(rad))
    dy = int(radius2 * math.sin(rad))
    cv2.circle(frame, (x + dx, y + dy), 6, (0, 255, 255), -1, lineType=cv2.LINE_AA)
    cv2.circle(frame, (x + dx, y + dy), 10, (0, 255, 255), 1, lineType=cv2.LINE_AA)


def draw_hud(frame, gesture, action, volume, finger_states, frame_id):
    overlay = frame.copy()
    h, w, _ = frame.shape

    # Jarvis HUD panel (top-right)
    panel_w = 420
    panel_h = 310
    x1 = w - panel_w - 20
    y1 = 20
    x2 = x1 + panel_w
    y2 = y1 + panel_h

    cv2.rectangle(overlay, (x1, y1), (x2, y2), (10, 20, 50), -1)
    frame[:] = cv2.addWeighted(overlay, ui_alpha, frame, 1 - ui_alpha, 0)

    # Accent lines
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 1)
    cv2.line(frame, (x1, y1 + 40), (x2, y1 + 40), (0, 255, 255), 1)

    # Moving bar for a subtle animation
    bar_x = x1 + (frame_id * 4) % (panel_w - 60)
    cv2.line(frame, (bar_x, y1), (bar_x + 40, y1), (255, 255, 255), 2)

    # Text info
    cv2.putText(frame, "JARVIS HAND INTERFACE", (x1 + 10, y1 + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.putText(frame, f"Gesture : {gesture}", (x1 + 10, y1 + 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(frame, f"Action  : {action}", (x1 + 10, y1 + 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 200, 255), 2)

    # Volume bar
    if volume is not None:
        vol_panel_y = y1 + 125
        full_w = panel_w - 60
        filled_w = int((volume / 100) * full_w)

        cv2.putText(frame, "Volume", (x1 + 10, vol_panel_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.rectangle(frame, (x1 + 10, vol_panel_y),
                      (x1 + 10 + full_w, vol_panel_y + 18),
                      (50, 120, 200), 2)
        cv2.rectangle(frame, (x1 + 10, vol_panel_y),
                      (x1 + 10 + filled_w, vol_panel_y + 18),
                      (0, 255, 150), -1)

    # Per-finger status indicators (Jarvis-style dots)
    finger_names = ["T", "I", "M", "R", "P"]
    base_x = x1 + 10
    base_y = y1 + 185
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

    # Voice section (drawn via globals so we don't rewrite the whole signature)
    if VOICE_FEATURES:
        # Globals set in main loop
        global voice_status_text, voice_status_color, voice_enrolled, voice_busy, hud_buttons

        vy = y1 + 220
        cv2.line(frame, (x1, vy), (x2, vy), (0, 255, 255), 1)
        cv2.putText(frame, "VOICE", (x1 + 10, vy + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        status = voice_status_text if isinstance(voice_status_text, str) else ""
        status_color = voice_status_color if isinstance(voice_status_color, tuple) else (200, 200, 200)
        cv2.putText(frame, status[:32], (x1 + 10, vy + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)

        # Status dot
        dot_color = (0, 0, 255)  # red default
        if voice_busy:
            dot_color = (0, 255, 255)  # yellow
        elif voice_enrolled:
            dot_color = (0, 255, 120)  # green
        cv2.circle(frame, (x2 - 22, vy + 20), 8, dot_color, -1, lineType=cv2.LINE_AA)

        # Buttons
        btn_h = 34
        btn_w = (panel_w - 30) // 2
        by = y1 + panel_h - btn_h - 12
        enroll_rect = (x1 + 10, by, x1 + 10 + btn_w, by + btn_h)
        cmd_rect = (x1 + 20 + btn_w, by, x1 + 20 + btn_w + btn_w, by + btn_h)
        hud_buttons = {"enroll": enroll_rect, "command": cmd_rect}

        def _draw_button(rect, label, enabled=True):
            rx1, ry1, rx2, ry2 = rect
            fill = (20, 60, 90) if enabled else (30, 40, 50)
            edge = (0, 255, 255) if enabled else (80, 150, 200)
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), fill, -1)
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), edge, 1)
            cv2.putText(frame, label, (rx1 + 10, ry1 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        _draw_button(enroll_rect, "ENROLL", enabled=(not voice_busy))
        _draw_button(cmd_rect, "VOICE_CMD", enabled=(voice_enrolled and (not voice_busy)))
    else:
        vy = y1 + 220
        cv2.line(frame, (x1, vy), (x2, vy), (0, 255, 255), 1)
        cv2.putText(frame, "VOICE (DISABLED)", (x1 + 10, vy + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(frame, (VOICE_IMPORT_ERROR or "Missing deps")[:36], (x1 + 10, vy + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

def draw_jarvis_hand(frame, hand_landmarks, frame_id, openness, color=(255, 255, 0)):
    h, w, _ = frame.shape

    # Palm center
    palm_ids = [0, 5, 9, 13, 17]
    px = sum(hand_landmarks[i].x for i in palm_ids) / len(palm_ids)
    py = sum(hand_landmarks[i].y for i in palm_ids) / len(palm_ids)
    center = (int(px * w), int(py * h))

    # Base radius grows with openness (claw = small, open = big)
    base_radius = int(3 + openness * 10)
    pulse = int(1 + 2 * math.sin(frame_id / 5.0))

    # Core skeleton connections with dual‑layer glow (Iron‑Man “wireframe”)
    for start_idx, end_idx in HAND_CONNECTIONS:
        x1 = int(hand_landmarks[start_idx].x * w)
        y1 = int(hand_landmarks[start_idx].y * h)
        x2 = int(hand_landmarks[end_idx].x * w)
        y2 = int(hand_landmarks[end_idx].y * h)

        # Soft outer beam
        cv2.line(frame, (x1, y1), (x2, y2), (30, 180, 255), 4, lineType=cv2.LINE_AA)
        # Inner bright energy core
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 255), 2, lineType=cv2.LINE_AA)

    # Extra “exo‑skeleton”: rays from palm to fingertips and MCP halos
    tip_ids = [4, 8, 12, 16, 20]
    mcp_ids = [5, 9, 13, 17]

    # Palm reactor core
    core_outer = int(16 + openness * 10)
    core_inner = int(8 + openness * 5)
    cv2.circle(frame, center, core_outer, (50, 200, 255), 2, lineType=cv2.LINE_AA)
    cv2.circle(frame, center, core_inner, (0, 255, 255), -1, lineType=cv2.LINE_AA)

    # Rays to fingertips
    for tid in tip_ids:
        tx = int(hand_landmarks[tid].x * w)
        ty = int(hand_landmarks[tid].y * h)
        cv2.line(frame, center, (tx, ty), (0, 220, 255), 1, lineType=cv2.LINE_AA)

    # MCP halos (rings around finger bases)
    for mid in mcp_ids:
        mx = int(hand_landmarks[mid].x * w)
        my = int(hand_landmarks[mid].y * h)
        r1 = base_radius + 4
        r2 = r1 + 4

        cv2.circle(frame, (mx, my), r2, (0, 200, 255), 1, lineType=cv2.LINE_AA)
        cv2.circle(frame, (mx, my), r1, (10, 60, 120), 1, lineType=cv2.LINE_AA)

    # Landmarks as multi‑ring energy nodes
    for idx, lm in enumerate(hand_landmarks):
        cx = int(lm.x * w)
        cy = int(lm.y * h)

        # Size changes with openness and a small pulse
        outer = base_radius + 4 + pulse + int(openness * 8)
        mid = max(outer - 4, 2)
        inner = max(2, base_radius - 1)

        # Rotating arc segment around each joint
        seg_angle = (frame_id * 6 + idx * 15) % 360
        cv2.ellipse(frame, (cx, cy), (outer, outer),
                    seg_angle, 200, 340, (255, 255, 255), 1, lineType=cv2.LINE_AA)

        # Outer glow ring
        cv2.circle(frame, (cx, cy), outer, (0, 220, 255), 1, lineType=cv2.LINE_AA)
        # Middle soft ring
        cv2.circle(frame, (cx, cy), mid, (30, 120, 200), 1, lineType=cv2.LINE_AA)
        # Inner solid core
        cv2.circle(frame, (cx, cy), inner, (0, 255, 255), -1, lineType=cv2.LINE_AA)

    # Rotating holographic circles around palm (global hand “HUD”)
    draw_rotating_arcs(frame, center, frame_id, openness)

# =============== MAIN LOOP ===============
previous_y = None
pinch_active = False
last_volume_update_time = 0
VOLUME_UPDATE_INTERVAL = 0.12  # seconds between volume changes

WIN_NAME = "JARVIS Hand Control"
clicks: "queue.SimpleQueue[tuple[int,int]]" = queue.SimpleQueue()
tts_queue = queue.Queue()  # AI responses to speak on main thread (pyttsx3 needs main thread on Windows)
hud_buttons = {}
voice_status_text = "Not enrolled"
voice_status_color = (0, 0, 255)
voice_enrolled = False
voice_busy = False
voice_lock = threading.Lock()

if VOICE_FEATURES:
    audio_cfg = AudioConfig()
    transcriber = WhisperTranscriber(model_name=WHISPER_MODEL_NAME)
    speaker = Speaker(rate=175)

    vp, _msg = load_voice_profile(VOICE_PROFILE_PATH)
    if vp is not None:
        voice_enrolled = True
        voice_status_text = "Ready"
        voice_status_color = (0, 255, 120)


def _set_voice_status(text: str, color=(200, 200, 200)):
    global voice_status_text, voice_status_color
    with voice_lock:
        voice_status_text = text
        voice_status_color = color


def _set_voice_busy(busy: bool):
    global voice_busy
    with voice_lock:
        voice_busy = bool(busy)


def _start_enrollment():
    if not VOICE_FEATURES:
        return

    def worker():
        global voice_enrolled
        _set_voice_busy(True)
        try:
            _set_voice_status("ENROLLING...", (0, 255, 255))
            res = enroll_voice(VOICE_PROFILE_PATH, duration_s=VOICE_ENROLL_DURATION_S, cfg=audio_cfg)
            if res.ok:
                voice_enrolled = True
                _set_voice_status("Enrolled", (0, 255, 120))
                speaker.speak_async("Voice enrolled.")
            else:
                _set_voice_status((res.message or "Enroll failed")[:32], (0, 0, 255))
        except Exception as e:
            _set_voice_status(f"Enroll error: {e}"[:32], (0, 0, 255))
        finally:
            _set_voice_busy(False)

    threading.Thread(target=worker, daemon=True).start()


def _start_voice_command():
    if not VOICE_FEATURES:
        return
    if not voice_enrolled:
        _set_voice_status("Not enrolled", (0, 0, 255))
        return

    def worker():
        _set_voice_busy(True)
        try:
            _set_voice_status("VERIFYING...", (0, 255, 255))
            v = verify_voice(
                VOICE_PROFILE_PATH,
                sample_duration_s=VOICE_VERIFY_SAMPLE_S,
                threshold=VOICE_VERIFY_THRESHOLD,
                cfg=audio_cfg,
            )
            if not v.ok:
                _set_voice_status((v.message or "Denied")[:32], (0, 0, 255))
                return

            _set_voice_status("LISTENING...", (0, 255, 255))
            _audio, t = record_and_transcribe(
                transcriber,
                audio_cfg,
                max_duration_s=12.0,
                silence_duration_s=VOICE_SILENCE_DURATION_S,
                silence_rms_threshold=VOICE_SILENCE_RMS_THRESHOLD,
                start_rms_threshold=VOICE_START_RMS_THRESHOLD,
                apply_denoise=VOICE_NOISE_REDUCTION,
            )
            if not t.ok:
                _set_voice_status((t.message or "No speech")[:32], (0, 0, 255))
                return

            _set_voice_status("PROCESSING...", (0, 255, 255))
            r = generate_response(t.text, mode=VOICE_AI_MODE)
            if not r.ok:
                _set_voice_status((r.message or "AI failed")[:32], (0, 0, 255))
                return

            # Queue TTS for main thread (pyttsx3 often only plays when run on main thread on Windows)
            _set_voice_status("SPEAKING...", (0, 255, 255))
            tts_queue.put((r.text,))
        except Exception:
            _set_voice_status("Voice  error", (0, 0, 255))
        finally:
            _set_voice_busy(False)

    threading.Thread(target=worker, daemon=True).start()


def _point_in_rect(x: int, y: int, rect) -> bool:
    x1, y1, x2, y2 = rect
    return (x1 <= x <= x2) and (y1 <= y <= y2)


def _mouse_cb(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        clicks.put((int(x), int(y)))


cv2.namedWindow(WIN_NAME)
cv2.setMouseCallback(WIN_NAME, _mouse_cb)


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

    # Speak queued AI responses on main thread (fixes no sound when pyttsx3 runs from worker thread on Windows)
    if VOICE_FEATURES and not tts_queue.empty():
        try:
            (text,) = tts_queue.get_nowait()
            if text and isinstance(text, str):
                speaker.speak_blocking(text)
            _set_voice_status("Ready", (0, 255, 120))
        except Exception:
            pass

    # Handle HUD clicks
    while True:
        try:
            cx, cy = clicks.get_nowait()
        except Exception:
            break
        if not isinstance(hud_buttons, dict):
            continue
        if "enroll" in hud_buttons and _point_in_rect(cx, cy, hud_buttons["enroll"]):
            if not voice_busy:
                _start_enrollment()
        elif "command" in hud_buttons and _point_in_rect(cx, cy, hud_buttons["command"]):
            if not voice_busy and voice_enrolled:
                _start_voice_command()

    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            # Compute openness and draw Jarvis exo-skeleton
            openness = compute_hand_openness(hand)
            draw_jarvis_hand(frame, hand, frame_id, openness)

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

    cv2.imshow(WIN_NAME, frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()