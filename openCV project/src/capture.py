from datetime import datetime
from pathlib import Path
import cv2

def get_timestamp():
    current_time = datetime.now()
    formatted_time = current_time.strftime("%Y-%m-%d_%H-%M-%S")
    return formatted_time

def prepare_frame(frame, target_height=720):

    if frame is None:
        raise IOError ("Empty frame received")
    
    original_height, original_width = frame.shape[:2]

    if original_height == 0 or original_width == 0:
        raise IOError ("Invalid frame size")
    
    scale_ratio = target_height / original_height

    new_width = int(original_width * scale_ratio)
    new_height = target_height

    resized_frame = cv2.resize(frame, (new_width, new_height))

    return resized_frame

def save_frame(frame, output_dir='data/captured_faces'):
    
    if frame is None:
        raise IOError("Can not save empty frame")
    
    output_path = Path(output_dir)

    timestamp = get_timestamp()
    prepared_frame = prepare_frame(frame)
    
    # build file path
    filename = f"{timestamp}.png"
    image_path = output_path / filename

    cv2.imwrite(str(image_path), prepared_frame)

    return str(image_path), timestamp




