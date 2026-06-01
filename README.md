# Object Detection

Real-time object detection with YOLOv8. It draws boxes around things it
recognizes — people, cars, phones, cups, etc. — either live from your webcam or
on an image you pass in. Uses the small `yolov8n` model so it runs on a normal
laptop.

## run

```bash
pip install ultralytics opencv-python

python detect.py            # live webcam, press q to quit
python detect.py street.jpg # detect on one image
```

(first run downloads the yolov8n weights automatically, ~6MB)

tags: python, ai, ml, deep-learning, opencv, yolo, computer-vision

YOLO is wild, it spots like 80 kinds of objects in real time on the webcam.
