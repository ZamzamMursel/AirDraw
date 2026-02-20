import cv2
import mediapipe as mp
import numpy as np
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

canvas = None
prev_x, prev_y = None, None
current_color = (255, 255, 255)
brush_size = 7
eraser_size = 40

tool = "None"
feedback_text = ""
feedback_time = 0

def get_finger_status(hand_landmarks):
    finger_tips_y = {
        'THUMB': 4, 'INDEX': 8, 'MIDDLE': 12, 'RING': 16, 'PINKY': 20
    }
    finger_status = {}

    thumb_tip_x = hand_landmarks.landmark[finger_tips_y['THUMB']].x
    thumb_mcp_x = hand_landmarks.landmark[finger_tips_y['THUMB'] - 2].x
    finger_status['THUMB'] = True if thumb_tip_x > thumb_mcp_x else False

    for finger, tip_index in finger_tips_y.items():
        if finger == 'THUMB': continue

        finger_tip_y = hand_landmarks.landmark[tip_index].y
        finger_pip_y = hand_landmarks.landmark[tip_index - 2].y
        finger_status[finger] = True if finger_tip_y < finger_pip_y else False

    return finger_status

def set_feedback(text, duration=2):
    global feedback_text, feedback_time
    feedback_text = text
    feedback_time = time.time() + duration

while True:
    success, frame = cap.read()
    if not success: continue

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    if canvas is None:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('z'): break
    if key == ord('p'):
        saved_image = cv2.bitwise_not(canvas)
        filename = f"drawing_{int(time.time())}.png"
        cv2.imwrite(filename, saved_image)
        set_feedback(f"Saved: {filename}")
    if key == ord('+') or key == ord('='): brush_size = min(50, brush_size + 1)
    if key == ord('-') or key == ord('_'): brush_size = max(1, brush_size - 1)

    frameRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frameRGB)

    ui_frame = frame.copy()
    status_text = "Mode: Standby"

    if results.multi_hand_landmarks:
        handLms = results.multi_hand_landmarks[0]
        fingers = get_finger_status(handLms)

        index_tip = handLms.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
        x, y = int(index_tip.x * w), int(index_tip.y * h)

        is_active = fingers['THUMB']
        num_fingers_up = sum(fingers.values())

        if fingers['INDEX'] and fingers['MIDDLE'] and not (fingers['RING'] or fingers['PINKY']):
            tool = "Erase"
            cv2.circle(ui_frame, (x, y), eraser_size // 2, (0, 0, 255), 2)
        elif fingers['INDEX'] and not any([fingers['MIDDLE'], fingers['RING'], fingers['PINKY']]):
            tool = "Draw"
            cv2.circle(ui_frame, (x, y), brush_size, (255, 100, 0), 2)
        elif num_fingers_up >= 4:
            tool = "Clear"
        else:
            tool = "Standby"

        if tool == "Clear":
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            set_feedback("Canvas Cleared!")
        elif (tool == "Draw" or tool == "Erase") and is_active:
            if prev_x is None: prev_x, prev_y = x, y

            if tool == "Draw":
                status_text = "Mode: Drawing..."
                cv2.line(canvas, (prev_x, prev_y), (x, y), current_color, brush_size)
            else:
                status_text = "Mode: Erasing..."
                cv2.line(canvas, (prev_x, prev_y), (x, y), (0, 0, 0), eraser_size)

            prev_x, prev_y = x, y
        else:
            prev_x, prev_y = None, None
            if tool == "Draw": status_text = "Mode: Draw (Pen Up)"
            if tool == "Erase": status_text = "Mode: Erase (Pen Up)"

        mp_draw.draw_landmarks(ui_frame, handLms, mp_hands.HAND_CONNECTIONS)
    else:
        status_text = "Mode: No Hand Detected"
        prev_x, prev_y = None, None

    cv2.putText(ui_frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    if time.time() < feedback_time:
        cv2.putText(ui_frame, feedback_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, img_inv = cv2.threshold(img_gray, 1, 255, cv2.THRESH_BINARY_INV)
    img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
    final_frame = cv2.bitwise_and(ui_frame, img_inv)
    final_frame = cv2.bitwise_or(final_frame, canvas)

    cv2.imshow("Virtual Painter", final_frame)

cap.release()
cv2.destroyAllWindows()
