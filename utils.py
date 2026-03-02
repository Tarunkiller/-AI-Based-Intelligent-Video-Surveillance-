import numpy as np
import cv2

def calculate_angle(a, b, c):
    """
    Calculate the 3D angle between three points.
    a, b, c are tuples or arrays representing (x, y, z) coordinates.
    b is the vertex.
    """
    a = np.array(a) # First
    b = np.array(b) # Mid
    c = np.array(c) # End
    
    # Calculate vectors
    ba = a - b
    bc = c - b
    
    # Calculate cosine of angle
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    
    # Handle floating point inaccuracies
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    
    # Calculate angle in radians, then convert to degrees
    angle = np.arccos(cosine_angle)
    return np.degrees(angle)

def extract_keypoints(landmarks):
    """
    Extract key 3D coordinates from a list of MediaPipe Task landmarks.
    We will extract significant joint angles to form the feature vector.
    """
    if not landmarks:
        return None
        
    def get_coords(landmark_index):
        l = landmarks[landmark_index]
        return [l.x, l.y, l.z]
    
    angles = []
    
    # 1. Left Elbow angle (shoulder - elbow - wrist)
    angles.append(calculate_angle(get_coords(11), get_coords(13), get_coords(15)))
    # 2. Right Elbow angle
    angles.append(calculate_angle(get_coords(12), get_coords(14), get_coords(16)))
    # 3. Left Shoulder angle (hip - shoulder - elbow)
    angles.append(calculate_angle(get_coords(23), get_coords(11), get_coords(13)))
    # 4. Right Shoulder angle
    angles.append(calculate_angle(get_coords(24), get_coords(12), get_coords(14)))
    # 5. Left Hip angle (shoulder - hip - knee)
    angles.append(calculate_angle(get_coords(11), get_coords(23), get_coords(25)))
    # 6. Right Hip angle
    angles.append(calculate_angle(get_coords(12), get_coords(24), get_coords(26)))
    # 7. Left Knee angle (hip - knee - ankle)
    angles.append(calculate_angle(get_coords(23), get_coords(25), get_coords(27)))
    # 8. Right Knee angle
    angles.append(calculate_angle(get_coords(24), get_coords(26), get_coords(28)))
    
    return angles
