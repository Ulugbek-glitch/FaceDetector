
import cv2

class FaceDetector:
    def __init__(self, cascade_path: str):
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise IOError("Failed to load Haar XML file")
        
    def detect(self, frame):
        """
        Detect faces in a single frame

        Args : frame (numpy.ndarray) BGR image from openCV

        Return : faces list of tuples (x, y, w, h)

        """

        # convert to grayscale, Haar works on grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        return faces