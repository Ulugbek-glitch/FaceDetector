## Real-Time Face Detection Using Haar Cascade

This project performs real-time face detection using **Haar Cascade** on a live **IP camera (CCTV)** feed.

### Features

- Detects entrants’ faces from a live CCTV/IP camera stream
- Applies basic image preprocessing
- Saves detected face images with a **timestamp-based filename**
- Stores processed images locally for later access

### Input

- Live video frames from a CCTV/IP camera at the entrance

### Output

- Detected face images saved as `.png` files
- Resolution: **720 × 720 pixels**
- Filename format: **timestamp.png**
- Output directory: `captured_faces/`

### Face Detection Method

- Haar Cascade Classifier
