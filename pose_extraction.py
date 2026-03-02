import cv2
import pandas as pd
import pathlib
import os
import argparse
from utils import extract_keypoints
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

def extract_from_video(video_path, label, landmarker):
    print(f"  Opening video: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    features_list = []
    
    frame_count = 0
    # MediaPipe Tasks require timestamp when parsing video stream.
    # We will use VIDEO mode.
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 30
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        # Process every nth frame to speed up extraction
        if frame_count % 3 != 0:
            continue
            
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        
        try:
            pose_result = landmarker.detect(mp_image)
            if pose_result and pose_result.pose_landmarks:
                # We expect at least 1 person detected
                landmarks = pose_result.pose_landmarks[0]
                angles = extract_keypoints(landmarks)
                if angles:
                    row = angles + [label]
                    features_list.append(row)
        except Exception as e:
            print(f"Error processing frame {frame_count} in {video_path}: {e}")
            continue
            
    cap.release()
    return features_list

def main():
    parser = argparse.ArgumentParser(description="Extract pose landmarks from activity videos.")
    parser.add_argument('--dataset', type=str, default='c:/Users/LENOVO/Downloads/Video of all activity Milestone 1-20260226T134209Z-1-001/Video of all activity Milestone 1/Safe', help="Path to the root of the dataset directory")
    parser.add_argument('--output', type=str, default='pose_dataset.csv', help="Output CSV file path")
    parser.add_argument('--model', type=str, default='pose_landmarker_lite.task')
    args = parser.parse_args()

    dataset_path = pathlib.Path(args.dataset)
    if not dataset_path.exists():
        print(f"Dataset path does not exist: {dataset_path}")
        return

    # Setup MediaPipe Landmarker
    base_options = python.BaseOptions(model_asset_path=args.model)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5)
        
    landmarker = vision.PoseLandmarker.create_from_options(options)

    categories = ['Cycling', 'Walking', 'Yoga', 'jogging']
    all_features = []
    
    for category in categories:
        category_dir = dataset_path / category
        if not category_dir.exists():
            print(f"Warning: Category directory {category_dir} not found.")
            continue
            
        print(f"Processing category: {category}")
        video_files = list(category_dir.glob('*.mp4')) + list(category_dir.glob('*.avi'))
        
        if not video_files:
            print(f"  No videos found in {category_dir}.")
            
        for video_file in video_files:
            features = extract_from_video(video_file, label=category, landmarker=landmarker)
            all_features.extend(features)
            
    if all_features:
        columns = [
            'left_elbow_angle', 'right_elbow_angle',
            'left_shoulder_angle', 'right_shoulder_angle',
            'left_hip_angle', 'right_hip_angle',
            'left_knee_angle', 'right_knee_angle',
            'label'
        ]
        
        df = pd.DataFrame(all_features, columns=columns)
        df.to_csv(args.output, index=False)
        print(f"Successfully extracted {len(all_features)} frames and saved to {args.output}")
    else:
        print("No features extracted. Please check the dataset videos.")

if __name__ == '__main__':
    main()
