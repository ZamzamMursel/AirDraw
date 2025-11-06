import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

canvas = None
prev_x, prev_y = None, None

save_counter = 1

drawing_enabled = False
tracking_started = False

while True:
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    if canvas is None:
        canvas = 255 * np.ones((h, w, 3), dtype=np.uint8)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):
        canvas = 255 * np.ones((h, w, 3), dtype=np.uint8)
        prev_x, prev_y = None, None
        print("🧹 Canvas Cleared")

    if key == ord('p'):
        if key == ord('p'):
            import time

            filename = f"drawing_{int(time.time())}.png"
            cv2.imwrite(filename, canvas)
            print(f"✅ Saved: {filename}")

        cv2.imwrite(filename, canvas)
        print(f"✅ Saved: {filename}")
        save_counter += 1

    if key == ord('s'):
        tracking_started = True
        drawing_enabled = True
        prev_x, prev_y = None, None
        print("✅ Tracking Started")

    if key == ord(' '):
        if tracking_started:
            drawing_enabled = not drawing_enabled
            prev_x, prev_y = None, None
            print("✋ Drawing:", "ON" if drawing_enabled else "OFF")

    if key == 27:
        break

    camera_view = frame.copy()

    if not tracking_started:
        cv2.putText(camera_view, "Press S to START drawing", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        cv2.imshow("Camera", camera_view)
        cv2.imshow("Drawing Canvas", canvas)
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
                    cv2.line(canvas, (prev_x, prev_y), (x, y), (0, 0, 0), 5)

                prev_x, prev_y = x, y
            else:
                prev_x, prev_y = None, None

            mp_draw.draw_landmarks(camera_view, handLms, mp_hands.HAND_CONNECTIONS)
    else:
        prev_x, prev_y = None, None

    cv2.imshow("Camera", camera_view)
    cv2.imshow("Drawing Canvas", canvas)

cap.release()
cv2.destroyAllWindows()
