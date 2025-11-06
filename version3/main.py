import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

canvas = None
prev_x, prev_y = None, None

drawing_enabled = False
tracking_started = False

while True:
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    if canvas is None:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        tracking_started = True
        drawing_enabled = True
        prev_x, prev_y = None, None
        print("✅ Tracking Started (S pressed)")

    if key == ord(' '):
        if tracking_started:
            drawing_enabled = not drawing_enabled
            prev_x, prev_y = None, None
            print("✋ Drawing:", "ON" if drawing_enabled else "OFF")

    if key == 27:
        break

    if not tracking_started:
        cv2.putText(frame, "Press S to START drawing", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imshow("Air Drawing", frame)
        continue

    frameRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frameRGB)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            index_finger = handLms.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            x = int(index_finger.x * w)
            y = int(index_finger.y * h)

            if drawing_enabled:
                if prev_x is not None and prev_y is not None:
                    cv2.line(canvas, (prev_x, prev_y), (x, y), (0, 255, 0), 5)

                prev_x, prev_y = x, y
            else:
                prev_x, prev_y = None, None

            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
    else:
        prev_x, prev_y = None, None

    combined = cv2.addWeighted(frame, 0.7, canvas, 1, 0)

    status_text = "DRAWING" if drawing_enabled else "PAUSED"
    cv2.putText(combined, status_text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0,255,0) if drawing_enabled else (0,0,255), 2)

    cv2.imshow("Air Drawing", combined)

cap.release()
cv2.destroyAllWindows()
