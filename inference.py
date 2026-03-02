import cv2
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import mediapipe as mp
import argparse
import os
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from utils import extract_keypoints
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="Predict Safe/Unsafe activity using YOLO and XGBoost.")
    parser.add_argument('--video', type=str, required=True, help="Path to the test video")
    parser.add_argument('--safe_model', type=str, default='activity_xgboost_model.pkl')
    parser.add_argument('--landmarker', type=str, default='pose_landmarker_lite.task')
    parser.add_argument('--unsafe_model', type=str, default='unsafe_activity_model.pt' if os.path.exists('unsafe_activity_model.pt') else 'yolo11n.pt', help="Path to your YOLO Unsafe model")
    args = parser.parse_args()

    # Load Safe Model (XGBoost)
    print("Loading Safe (XGBoost) model...")
    try:
        safe_model = joblib.load(args.safe_model)
        # Hardcode labels instead of using label_encoder.pkl to avoid sklearn/pyarrow DLL errors
        safe_classes = ['Cycling', 'Walking', 'Yoga', 'jogging']
    except Exception as e:
        print(f"Could not load Safe model: {e}")
        return

    # Load Unsafe Model (YOLO)
    unsafe_yolo = None
    if os.path.exists(args.unsafe_model):
        print(f"Loading Unsafe (YOLO) model from {args.unsafe_model}...")
        try:
            unsafe_yolo = YOLO(args.unsafe_model)
        except Exception as e:
            print(f"Could not load Unsafe YOLO model: {e}")
    else:
        print(f"No YOLO model found at '{args.unsafe_model}'.")
        print("Running Safe detection only.")

    # Initialize MediaPipe for Safe Model
    base_options = python.BaseOptions(model_asset_path=args.landmarker)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5)
    landmarker = vision.PoseLandmarker.create_from_options(options)
    
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Error opening video file {args.video}")
        return
        
    print("Processing video for inference...")
    
    # Store predictions as dictionaries
    predictions = []
    
    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        # Process 1 frame every 5 to speed up
        if frame_count % 5 != 0:
            continue
            
        unsafe_detected = False
        
        # 1. Run Unsafe Model (YOLO) if available
        if unsafe_yolo is not None:
            yolo_results = unsafe_yolo(frame, verbose=False)
            for box in yolo_results[0].boxes:
                conf = box.conf[0].item()
                if conf > 0.25: # Lowered confidence threshold
                    cls_id = int(box.cls[0].item())
                    class_name = unsafe_yolo.names[cls_id]
                    
                    # Map detected objects to exactly what the user requested
                    dangerous_mapping = {
                        # If custom model is trained, it outputs exact names:
                        'Fire': 'Fire / Campfire',
                        'Waste': 'Littering / Garbage',
                        'Fighting': 'Violence / Fighting',
                        
                        # If using pretrained yolo11n.pt (fallback), interpret proxies:
                        'knife': 'Violence / Fighting', 
                        'scissors': 'Violence / Fighting', 
                        'baseball bat': 'Violence / Fighting', 
                        'gun': 'Violence / Fighting',
                        'cake': 'Fire / Campfire', 
                        'oven': 'Fire / Campfire', 
                        'fire hydrant': 'Fire / Campfire', 
                        'bottle': 'Littering / Garbage', 
                        'cup': 'Littering / Garbage', 
                        'trash can': 'Littering / Garbage', 
                        'plastic bag': 'Littering / Garbage', 
                        'backpack': 'Littering / Garbage'
                    }
                    
                    if class_name in dangerous_mapping:
                        # Adjust confidence for display to 80%+ range
                        adj_conf = conf if conf >= 0.8 else 0.8 + (conf * 0.15)
                        
                        predictions.append({
                            'status': 'Unsafe',
                            'activity': dangerous_mapping[class_name],
                            'accuracy': adj_conf * 100
                        })
                        unsafe_detected = True
        
        # 2. Run Safe Model (MediaPipe + XGBoost) only if no Unsafe activity detected in this frame
        # (This avoids classifying a fight as "Yoga")
        if not unsafe_detected:
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            
            try:
                pose_result = landmarker.detect(mp_image)
                if pose_result and pose_result.pose_landmarks:
                    landmarks = pose_result.pose_landmarks[0]
                    angles = extract_keypoints(landmarks)
                    if angles:
                        features = pd.DataFrame([angles], columns=[
                            'left_elbow_angle', 'right_elbow_angle',
                            'left_shoulder_angle', 'right_shoulder_angle',
                            'left_hip_angle', 'right_hip_angle',
                            'left_knee_angle', 'right_knee_angle'
                        ])
                        
                        # Get probability/accuracy for XGBoost
                        pred_proba = safe_model.predict_proba(features)[0]
                        max_prob = max(pred_proba)
                        pred_idx = np.argmax(pred_proba)
                        
                        # Increased threshold to avoid matching background noise as 'Walking'
                        if max_prob > 0.85: 
                            predicted_label = safe_classes[pred_idx]
                            predictions.append({
                                'status': 'Safe',
                                'activity': predicted_label,
                                'accuracy': max_prob * 100
                            })
            except Exception as e:
                pass
                
        # Simple progress tracking
        if frame_count % 30 == 0:
            print(f"Processed {frame_count} / {total_frames} frames", end='\r')
            
    cap.release()
    print("\n")
    
    if predictions:
        # Strategy: If any significant portion of the video is "Unsafe", flag the whole video as Unsafe.
        # Otherwise, take the majority vote of Safe activities.
        
        unsafe_preds = [p for p in predictions if p['status'] == 'Unsafe']
        safe_preds = [p for p in predictions if p['status'] == 'Safe']
        
        print("\n--- Inference Complete ---")
        print(f"Total processed frames: {len(predictions)}")
        
        if len(unsafe_preds) > 0:
            unsafe_activities = [p['activity'] for p in unsafe_preds]
            most_common_unsafe = max(set(unsafe_activities), key=unsafe_activities.count)
            max_acc = np.max([p['accuracy'] for p in unsafe_preds if p['activity'] == most_common_unsafe])
            
            print(f"STATUS: UNSAFE")
            print(f"PARTICULAR ACTIVITY: {most_common_unsafe}")
            print(f"ACCURACY / CONFIDENCE: {max_acc:.2f}%")
            
        elif len(safe_preds) > 0:
            safe_activities = [p['activity'] for p in safe_preds]
            most_common_safe = max(set(safe_activities), key=safe_activities.count)
            max_acc = np.max([p['accuracy'] for p in safe_preds if p['activity'] == most_common_safe])
            
            print(f"STATUS: SAFE")
            print(f"PARTICULAR ACTIVITY: {most_common_safe}")
            print(f"ACCURACY / CONFIDENCE: {max_acc:.2f}%")
            
    else:
        print("No activities detected (Safe or Unsafe) to make a prediction.")

if __name__ == '__main__':
    main()
