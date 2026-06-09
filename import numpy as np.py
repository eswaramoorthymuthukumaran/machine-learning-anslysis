import numpy as np
import cv2
import matplotlib.pyplot as plt

# Convert BGR to RGB for matplotlib display
def colorConvert(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Load video and capture 30 random frames
cap = cv2.VideoCapture('Media/vtest.avi')  # Make sure the video path is correct

# Randomly selecting 30 frames
frame_get = cap.get(cv2.CAP_PROP_FRAME_COUNT) * np.random.uniform(size=30)

# Storing captured frames in an array
frames = []
for i in frame_get:
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ret, frame = cap.read()
    if ret:
        frames.append(frame)

cap.release()

# Calculate the median frame
frame_median = np.median(frames, axis=0).astype(dtype=np.uint8)
plt.imshow(colorConvert(frame_median))
plt.title("Median Frame")
plt.show()

# Load video again for foreground detection
cap = cv2.VideoCapture('Media/vtest.avi')
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Compute absolute difference between background and current frame
    diff = cv2.absdiff(frame, frame_median)

    # Convert to grayscale and apply threshold
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)

    # Dilate the thresholded image
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(thresh, kernel, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Draw bounding boxes
    for contour in contours:
        if cv2.contourArea(contour) < 500:
            continue
        (x, y, w, h) = cv2.boundingRect(contour)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Show the frame
    cv2.imshow('Moving Object Detection', frame)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
cv2.imshow("Frame", frame)      # Show a window
cv2.waitKey(0)                  # Wait until a key is pressed
cv2.destroyAllWindows()         # Close the window
