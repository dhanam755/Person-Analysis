# Person Analysis, Tracking & Re-Identification System

## Project Overview

This project is a real-time AI surveillance-style system that detects, tracks, analyzes, and re-identifies people using Computer Vision and YOLOv8.

The system can:

* Detect persons using YOLOv8
* Track multiple persons with unique IDs
* Identify dress color
* Estimate height
* Classify body type
* Re-identify persons after they leave and re-enter the frame
* Generate a final analytics report when the webcam stops

---

## Features

### Person Detection

* YOLOv8 Nano (yolov8n.pt)
* Real-time webcam detection
* Person class filtering

### Multi-Person Tracking

* Unique ID assignment
* Continuous tracking across frames
* Multiple person support

### Dress Color Detection

* Dominant color extraction
* Color labeling
* Real-time display

### Re-Identification

* Color signature matching
* Identity persistence
* Reuse of previous IDs

### Analytics

* Total persons detected
* Frames tracked
* Last known position
* Final report generation

---

## Tech Stack

* Python
* OpenCV
* YOLOv8 (Ultralytics)
* NumPy

---

## Project Structure

person-analysis-reid-system/

├── app/

│ ├── main.py

│ ├── detector.py

│ ├── tracker.py

│ ├── color_analyzer.py

│ └── utils.py

├── config/

│ └── config.py

├── data/

│ └── logging_utils.py

├── tests/

│ └── test_tracker.py

├── README.md

└── yolov8n.pt

---

## Installation

pip install ultralytics

pip install opencv-python

pip install numpy

---

## Run

python app/main.py --source 0

---

## Controls

Press 'q' to stop webcam.

---

## Example Final Output

===== FINAL REPORT =====

Total Persons Detected: 2

Person ID: 1

Color: Blue

Frames Seen: 120

Person ID: 2

Color: Red

Frames Seen: 95

========================

---

## Future Improvements

* DeepSORT Integration
* ByteTrack Integration
* Face Recognition
* Person Attribute Classification
* Cloud Dashboard
* Database Storage

---

## Author

Dhanalakshmi J

University College of Engineering, BIT Campus, Trichy
