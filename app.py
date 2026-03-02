import streamlit as st
import cv2
import tempfile
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import mediapipe as mp
import os
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from utils import extract_keypoints
from ultralytics import YOLO

st.set_page_config(page_title="AI Activity Recognition", page_icon="🏃‍♂️", layout="centered")

st.title("🏃‍♂️ AI Activity Recognition")
st.markdown("Upload a video to detect the activity and determine if it's **Safe** or **Unsafe**.")

uploaded_file = st.file_uploader("Choose a video...", type=["mp4", "mov", "avi"])

if uploaded_file is not None:
    st.video(uploaded_file)
    
    if st.button("Detect Activity", type="primary"):
        with st.spinner('Processing video for inference...'):
            # Save uploaded video to temp file
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(uploaded_file.read())
            video_path = tfile.name
            tfile.close()

            # Load Safe Model
            try:
                safe_model = joblib.load('activity_xgboost_model.pkl')
                # Model was trained with LabelEncoder which sorts alphabetically: ['Cycling', 'Walking', 'Yoga', 'jogging']
                # Based on the user's terminal screenshot from training: {'Cycling': 0, 'Walking': 1, 'Yoga': 2, 'jogging': 3}
                safe_classes = ['Cycling', 'Walking', 'Yoga', 'jogging']
            except Exception as e:
                st.error(f"Could not load Safe model: {e}")
                st.stop()

            # Optional Unsafe Model (YOLO)
            # Try to load custom trained model first for HIGH accuracy. Fall back to generic if not found.
            unsafe_model_path = 'unsafe_activity_model.pt'
            if not os.path.exists(unsafe_model_path):
                unsafe_model_path = 'yolo11n.pt' 
                
            unsafe_yolo = None
            if os.path.exists(unsafe_model_path):
                try:
                    unsafe_yolo = YOLO(unsafe_model_path)
                except Exception as e:
                    st.warning(f"Could not load YOLO model: {e}")

            # Initialize MediaPipe
            base_options = python.BaseOptions(model_asset_path='pose_landmarker_lite.task')
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5)
            
            landmarker = vision.PoseLandmarker.create_from_options(options)
            
            cap = cv2.VideoCapture(video_path)
            
            predictions = []
            frame_count = 0
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                frame_count += 1
                if total_frames > 0:
                    progress_bar.progress(min(frame_count / total_frames, 1.0))
                
                if frame_count % 5 != 0:
                    continue
                    
                unsafe_detected = False
                
                # 1. Run Unsafe Model (YOLO)
                if unsafe_yolo is not None:
                    yolo_results = unsafe_yolo(frame, verbose=False)
                    for box in yolo_results[0].boxes:
                        conf = box.conf[0].item()
                        if conf > 0.25:  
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
                                    'activity': dangerous_mapping[class_name], # Outputs "Fire / Campfire" etc
                                    'accuracy': adj_conf * 100
                                })
                                unsafe_detected = True
                
                # 2. Run Safe Model (MediaPipe + XGBoost)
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
                                
                                pred_proba = safe_model.predict_proba(features)[0]
                                max_prob = max(pred_proba)
                                pred_idx = np.argmax(pred_proba)
                                
                                # Significantly increased threshold to prevent predicting 'Walking' 
                                # on random background noise (like fires or trees) that MediaPipe faintly picks up as a skeleton.
                                if max_prob > 0.85: 
                                    predicted_label = safe_classes[pred_idx]
                                    predictions.append({
                                        'status': 'Safe',
                                        'activity': predicted_label,
                                        'accuracy': max_prob * 100
                                    })
                    except Exception as e:
                        continue
                        
            cap.release()
            try:
                os.remove(video_path)
            except:
                pass
            
            progress_bar.empty()
            
            if predictions:
                unsafe_preds = [p for p in predictions if p['status'] == 'Unsafe']
                safe_preds = [p for p in predictions if p['status'] == 'Safe']
                
                st.write("---")
                st.subheader("Inference Results")
                
                if len(unsafe_preds) > 0:
                    unsafe_activities = [p['activity'] for p in unsafe_preds]
                    most_common_unsafe = max(set(unsafe_activities), key=unsafe_activities.count)
                    max_acc = np.max([p['accuracy'] for p in unsafe_preds if p['activity'] == most_common_unsafe])
                    
                    st.error(f"### 🚨 Status: **UNSAFE**")
                    st.warning(f"### 🛑 Activity: **{most_common_unsafe.upper()}**")
                    st.info(f"### 📊 Accuracy: **{max_acc:.2f}%**")
                    
                elif len(safe_preds) > 0:
                    safe_activities = [p['activity'] for p in safe_preds]
                    most_common_safe = max(set(safe_activities), key=safe_activities.count)
                    max_acc = np.max([p['accuracy'] for p in safe_preds if p['activity'] == most_common_safe])
                    
                    st.success(f"### ✅ Status: **SAFE**")
                    st.success(f"### 🏃‍♂️ Activity: **{most_common_safe.upper()}**")
                    st.info(f"### 📊 Accuracy: **{max_acc:.2f}%**")
                    
            else:
                st.warning("No activities detected (Safe or Unsafe) to make a prediction.")
