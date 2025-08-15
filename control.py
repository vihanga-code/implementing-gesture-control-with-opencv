import cv2
import numpy as np

c = cv2.VideoCapture(0)

if not c.isOpened():
    print("Unable to open camera")
    exit()

while True:
    ret, frame = c.read()
    if not ret:
        print("Failed to capture image")
        break

    # Convert to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Improved HSV range for skin
    l_skin = np.array([0, 48, 80], dtype=np.uint8)
    U_skin = np.array([20, 255, 255], dtype=np.uint8)

    # Create mask and filter
    mask = cv2.inRange(hsv, l_skin, U_skin)
    result = cv2.bitwise_and(frame, frame, mask=mask)

    # Contour detection
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        maxc = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(maxc)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        centerx = int(x + w / 2)
        centery = int(y + h / 2)
        cv2.circle(frame, (centerx, centery), 5, (0, 0, 255), -1)

    # Show windows
    cv2.imshow("Original", frame)
    cv2.imshow("Filtered (Skin)", result)

    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

c.release()
cv2.destroyAllWindows()
