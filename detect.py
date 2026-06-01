import sys
import cv2
from ultralytics import YOLO

# real-time object detection with YOLOv8. it draws boxes around things it sees
# (people, cars, phones, cups...) either from the webcam or an image file.
# pip install ultralytics opencv-python
# the first run downloads the small yolov8n weights automatically.

model = YOLO("yolov8n.pt")  # n = nano, the small fast one


def detect_image(path):
    # run detection on a single image and show the result
    results = model(path)
    annotated = results[0].plot()  # draws the boxes + labels for me
    cv2.imshow("detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def detect_webcam():
    cap = cv2.VideoCapture(0)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # stream=False, just detect on this one frame
        results = model(frame, verbose=False)
        annotated = results[0].plot()

        cv2.imshow("webcam detection (q to quit)", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def main():
    # if i pass an image path use that, otherwise open the webcam
    if len(sys.argv) > 1:
        detect_image(sys.argv[1])
    else:
        detect_webcam()


if __name__ == "__main__":
    main()
