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

drawing_enabled = False
tracking_started = False
eraser_enabled = False
step = 50
alpha = 0.5
brush_size = 5
eraser_size = 7

while True:
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    if canvas is None:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('p'):
        white_bg = 255 * np.ones((h, w, 3), dtype=np.uint8)
        mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)
        white_bg[mask == 255] = (0, 0, 0)
        filename = f"drawing_{int(time.time())}.png"
        cv2.imwrite(filename, white_bg)
        print(f"✅ Saved: {filename}")

    if key == ord('+') or key == ord('='):
        brush_size += 1
        if brush_size > 50:
            brush_size = 50
        print(f"✏️ Brush Size: {brush_size}")

    if key == ord('-') or key == ord('_'):
        brush_size -= 1
        if brush_size < 1:
            brush_size = 1
        print(f"✏️ Brush Size: {brush_size}")

    if key == ord(']'):
        eraser_size += 2
        if eraser_size > 80:
            eraser_size = 80
        print(f"🧽 Eraser Size: {eraser_size}")

    if key == ord('['):
        eraser_size -= 2
        if eraser_size < 5:
            eraser_size = 5
        print(f"🧽 Eraser Size: {eraser_size}")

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

    if key == ord('c'):
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        prev_x, prev_y = None, None
        print("🧹 Canvas Cleared")

    if key == ord('e'):
        eraser_enabled = not eraser_enabled
        print("🧽 Eraser:", "ON" if eraser_enabled else "OFF")

    if key == ord('z'):
        break

    camera_view = frame.copy()

    for i in range(0, w, step):
        cv2.line(camera_view, (i, 0), (i, h), (200, 200, 200), 1)
    for j in range(0, h, step):
        cv2.line(camera_view, (0, j), (w, j), (200, 200, 200), 1)

    if tracking_started:
        frameRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frameRGB)

        if results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:
                index_finger = handLms.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                x = int(index_finger.x * w)
                y = int(index_finger.y * h)

                if 0 < x < w and 0 < y < h:
                    if prev_x is not None and prev_y is not None:
                        x_smooth = int(alpha * prev_x + (1 - alpha) * x)
                        y_smooth = int(alpha * prev_y + (1 - alpha) * y)

                        if drawing_enabled:
                            if eraser_enabled:

                                cv2.circle(canvas, (x_smooth, y_smooth), eraser_size, (0, 0, 0), -1)
                            else:

                                cv2.line(canvas, (prev_x, prev_y), (x_smooth, y_smooth), current_color, brush_size)

                        prev_x, prev_y = x_smooth, y_smooth
                    else:
                        prev_x, prev_y = x, y
                else:
                    prev_x, prev_y = None, None

                mp_draw.draw_landmarks(camera_view, handLms, mp_hands.HAND_CONNECTIONS)
        else:
            prev_x, prev_y = None, None


    overlay = camera_view.copy()
    mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    overlay[mask == 255] = (0, 0, 0)
    cv2.imshow("Camera Drawing", overlay)

cap.release()
cv2.destroyAllWindows()
