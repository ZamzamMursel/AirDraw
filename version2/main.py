import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

canvas = None
prev_x, prev_y = None, None
drawing_enabled = True

while True:
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    if canvas is None:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    key = cv2.waitKey(1) & 0xFF
    if key == ord(' '):
        drawing_enabled = not drawing_enabled
        prev_x, prev_y = None, None
        print("✅ Drawing:", "ON" if drawing_enabled else "OFF")

    if not drawing_enabled:
        cv2.putText(frame, "Drawing Paused (SPACE to resume)", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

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

            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
    else:
        prev_x, prev_y = None, None

    combined = cv2.addWeighted(frame, 0.7, canvas, 1, 0)

    cv2.imshow("Air Drawing", combined)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
