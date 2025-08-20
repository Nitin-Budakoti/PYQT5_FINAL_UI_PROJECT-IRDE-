import cv2
import numpy as np
import os
import torch
from ultralytics import YOLO

class YOLOv8FaceDetector:
    def __init__(self, model_path=None):
        """
        Initialize the YOLOv8 face detector.
        
        Args:
            model_path: Path to a pre-trained YOLOv8 face detection model.
                        If None, will download a pre-trained model.
        """
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # If model_path is provided, use it; otherwise, download a pre-trained model
        if model_path and os.path.exists(model_path):
            self.model = YOLO(model_path)
        else:
            # Default to YOLOv8n for face detection
            # This will download the model if it doesn't exist
            model_dir = os.path.dirname(os.path.abspath(__file__))
            os.makedirs(model_dir, exist_ok=True)
            
            # Try to use a pre-trained face detection model
            try:
                # First try to use a face-specific model
                self.model = YOLO("yolov8n-face.pt")
            except Exception as e:
                print(f"Could not load face-specific model: {e}")
                # Fall back to standard YOLOv8n model
                try:
                    # Try to use local model file if available
                    local_model_path = os.path.join(os.path.dirname(model_dir), "yolov8n.pt")
                    if os.path.exists(local_model_path):
                        self.model = YOLO(local_model_path)
                    else:
                        self.model = YOLO("yolov8n.pt")
                except Exception as e2:
                    print(f"Could not load standard model: {e2}")
                    raise RuntimeError("Failed to load any YOLO model")
        
        # Set model parameters
        self.model.to(self.device)
        
        # Set tracking parameters for dynamic box movement
        self.prev_faces = []
        self.face_tracks = {}  # Dictionary to store face tracks with IDs
        self.next_track_id = 0
        self.max_disappeared = 10  # Maximum frames a face can be missing before removing track
    
    def _calculate_iou(self, box1, box2):
        """Calculate Intersection over Union (IoU) between two boxes."""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        
        # Calculate intersection
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        
        if xi2 <= xi1 or yi2 <= yi1:
            return 0
        
        intersection = (xi2 - xi1) * (yi2 - yi1)
        union = w1 * h1 + w2 * h2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def _get_box_center(self, box):
        """Get center point of a bounding box."""
        x, y, w, h = box
        return (x + w // 2, y + h // 2)
    
    def _calculate_distance(self, center1, center2):
        """Calculate Euclidean distance between two points."""
        return ((center1[0] - center2[0]) ** 2 + (center1[1] - center2[1]) ** 2) ** 0.5
    
    def _predict_next_position(self, track):
        """Predict next position based on movement history."""
        if len(track['history']) < 2:
            return track['box']
        
        # Get last two positions
        last_box = track['history'][-1]
        prev_box = track['history'][-2]
        
        # Calculate velocity
        last_center = self._get_box_center(last_box)
        prev_center = self._get_box_center(prev_box)
        
        velocity_x = last_center[0] - prev_center[0]
        velocity_y = last_center[1] - prev_center[1]
        
        # Predict next center position
        predicted_center_x = last_center[0] + velocity_x
        predicted_center_y = last_center[1] + velocity_y
        
        # Use last box dimensions
        x, y, w, h = last_box
        
        # Calculate predicted box
        predicted_x = int(predicted_center_x - w // 2)
        predicted_y = int(predicted_center_y - h // 2)
        
        return (predicted_x, predicted_y, w, h)
    
    def detect_faces(self, frame, conf_threshold=0.5, iou_threshold=0.45):
        """
        Detect faces in the given frame using YOLOv8.
        
        Args:
            frame: Input image frame (BGR format from OpenCV)
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            
        Returns:
            detected_objects: List of dictionaries containing detection results
            annotated_frame: Frame with detection annotations
        """
        # Run YOLOv8 inference on the frame
        results = self.model(frame, conf=conf_threshold, iou=iou_threshold, verbose=False)
        
        # Debug: Print detection info
        if results and len(results) > 0:
            result = results[0]
            if len(result.boxes) > 0:
                print(f"DEBUG: Found {len(result.boxes)} detections")
                for i, (box, conf, cls) in enumerate(zip(result.boxes.xyxy, result.boxes.conf, result.boxes.cls)):
                    class_name = result.names.get(int(cls), f'class_{int(cls)}')
                    print(f"Detection {i}: Class={class_name}, Conf={conf:.2f}, Box={box.cpu().numpy()}")
        
        # Initialize list to store detection results
        detected_objects = []
        current_detections = []
        
        # Get a copy of the original frame for annotation
        annotated_frame = frame.copy()
        
        # Process detection results
        if results and len(results) > 0:
            # Get the first result (only one image was processed)
            result = results[0]
            
            # Extract detection boxes, confidence scores, and class IDs
            if hasattr(result.boxes, 'xyxy') and len(result.boxes.xyxy) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2 format
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)
                
                print(f"DEBUG: Processing {len(boxes)} detections with classes: {[result.names.get(cls, f'cls_{cls}') for cls in class_ids]}")
            else:
                print("DEBUG: No valid detections found")
                return detected_objects, annotated_frame
            
            # Process each detection
            for i, (box, confidence, class_id) in enumerate(zip(boxes, confidences, class_ids)):
                # Extract coordinates
                x1, y1, x2, y2 = box
                
                print(f"DEBUG: Detection {i} - Raw coords: ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")
                
                # Debug: Check what class is detected
                class_name = "unknown"
                if hasattr(result.names, 'get'):
                    class_name = result.names.get(class_id, f'class_{class_id}')
                
                print(f"DEBUG: Class = {class_name} (ID: {class_id}), Confidence = {confidence:.2f}")
                
                # Check if this is a face detection
                is_face_class = class_name.lower() in ['face', 'head']
                is_person_class = class_name.lower() == 'person' or class_id == 0
                
                print(f"DEBUG: is_face_class={is_face_class}, is_person_class={is_person_class}")
                
                # Handle direct face detections first (highest priority)
                if is_face_class:
                    print("DEBUG: Using direct face detection")
                    # Direct face detection - use as is but validate size
                    face_width = x2 - x1
                    face_height = y2 - y1
                    
                    # Skip if detection is too small or too large
                    if face_width < 20 or face_height < 20 or face_width > frame.shape[1] * 0.8:
                        print(f"DEBUG: Skipping face detection - invalid size: {face_width}x{face_height}")
                        continue
                        
                    # Use direct face detection coordinates
                    print(f"DEBUG: Valid face detection: ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")
                
                # Handle person detections only if no direct face detections exist
                elif is_person_class:
                    # Check if we have any direct face detections in this frame
                    has_face_detections = any(result.names.get(cls, '').lower() in ['face', 'head'] 
                                            for cls in class_ids)
                    
                    print(f"DEBUG: Person detection found, has_face_detections={has_face_detections}")
                    
                    if not has_face_detections:
                        print("DEBUG: Converting person detection to face estimation")
                        # Enhanced face estimation from person detection
                        person_height = y2 - y1
                        person_width = x2 - x1
                        
                        print(f"DEBUG: Person size: {person_width:.1f}x{person_height:.1f}")
                        
                        # Validate person detection size (avoid tiny false detections)
                        if person_height < 50 or person_width < 30:
                            print("DEBUG: Skipping person detection - too small")
                            continue
                        
                        # Calculate person center
                        person_center_x = (x1 + x2) / 2
                        person_center_y = (y1 + y2) / 2
                        
                        # More accurate face region calculation
                        # Face height is typically 18-22% of person height
                        face_height = max(30, person_height * 0.20)  # Minimum 30px height
                        
                        # Face width should be proportional to face height (not person width)
                        # Typical face aspect ratio is 1:1.3 (width:height)
                        face_width = face_height * 1.1  # Slightly wider than tall
                        
                        # Face position: top 15% of person detection
                        # But adjust based on person detection quality
                        face_y_offset = person_height * 0.08  # 8% down from top of person
                        face_center_y = y1 + face_y_offset + face_height / 2
                        
                        # Ensure face doesn't go above person detection
                        face_center_y = max(y1 + face_height / 2, face_center_y)
                        
                        # Calculate final face bounding box
                        new_x1 = max(0, int(person_center_x - face_width / 2))
                        new_y1 = max(0, int(face_center_y - face_height / 2))
                        new_x2 = min(frame.shape[1], int(person_center_x + face_width / 2))
                        new_y2 = min(frame.shape[0], int(face_center_y + face_height / 2))
                        
                        print(f"DEBUG: Estimated face coords: ({new_x1}, {new_y1}, {new_x2}, {new_y2})")
                        
                        # Final validation - ensure reasonable face box
                        final_width = new_x2 - new_x1
                        final_height = new_y2 - new_y1
                        
                        if final_width < 20 or final_height < 20:
                            print("DEBUG: Skipping estimated face - too small")
                            continue  # Skip if face box is too small
                        
                        # Update coordinates
                        x1, y1, x2, y2 = new_x1, new_y1, new_x2, new_y2
                    else:
                        # Skip person detection if we already have face detections
                        print("DEBUG: Skipping person detection - face detections available")
                        continue
                else:
                    # Skip other class detections
                    print(f"DEBUG: Skipping detection - unsupported class: {class_name}")
                    continue
                
                # Convert to integer coordinates and calculate width/height
                x, y = int(x1), int(y1)
                w, h = int(x2 - x1), int(y2 - y1)
                
                # Store current detection
                current_detections.append({
                    'box': (x, y, w, h),
                    'confidence': float(confidence),
                    'center': self._get_box_center((x, y, w, h))
                })
        
        # Update tracking with current detections
        updated_tracks = {}
        used_detections = set()
        
        # Match current detections with existing tracks
        for track_id, track in self.face_tracks.items():
            best_match_idx = None
            best_score = 0
            
            # Predict where this face should be
            predicted_box = self._predict_next_position(track)
            predicted_center = self._get_box_center(predicted_box)
            
            for i, detection in enumerate(current_detections):
                if i in used_detections:
                    continue
                
                # Calculate matching score based on IoU and distance
                iou = self._calculate_iou(predicted_box, detection['box'])
                distance = self._calculate_distance(predicted_center, detection['center'])
                
                # Normalize distance by box size
                _, _, w, h = detection['box']
                max_dim = max(w, h)
                normalized_distance = distance / max_dim if max_dim > 0 else float('inf')
                
                # Combined score (higher is better)
                score = iou * 0.7 + (1.0 / (1.0 + normalized_distance)) * 0.3
                
                if score > best_score and score > 0.3:  # Minimum threshold for matching
                    best_score = score
                    best_match_idx = i
            
            if best_match_idx is not None:
                # Update existing track
                detection = current_detections[best_match_idx]
                
                # Apply enhanced smoothing for better tracking
                if len(track['history']) > 0:
                    prev_box = track['box']
                    curr_box = detection['box']
                    
                    # Dynamic smoothing factor based on confidence and movement
                    base_smoothing = 0.7  # Base smoothing (70% current, 30% previous)
                    confidence_factor = min(detection['confidence'], 1.0)
                    
                    # Less smoothing for high confidence detections
                    smoothing_factor = base_smoothing * (1.0 - confidence_factor * 0.3)
                    
                    # Apply smoothing
                    smooth_x = int(smoothing_factor * curr_box[0] + (1 - smoothing_factor) * prev_box[0])
                    smooth_y = int(smoothing_factor * curr_box[1] + (1 - smoothing_factor) * prev_box[1])
                    smooth_w = int(smoothing_factor * curr_box[2] + (1 - smoothing_factor) * prev_box[2])
                    smooth_h = int(smoothing_factor * curr_box[3] + (1 - smoothing_factor) * prev_box[3])
                    
                    smoothed_box = (smooth_x, smooth_y, smooth_w, smooth_h)
                else:
                    smoothed_box = detection['box']
                
                updated_tracks[track_id] = {
                    'box': smoothed_box,
                    'confidence': detection['confidence'],
                    'history': (track['history'] + [smoothed_box])[-10:],  # Keep last 10 positions
                    'disappeared': 0
                }
                used_detections.add(best_match_idx)
            else:
                # Track not matched, increment disappeared counter
                if track['disappeared'] < self.max_disappeared:
                    # Use predicted position
                    predicted_box = self._predict_next_position(track)
                    updated_tracks[track_id] = {
                        'box': predicted_box,
                        'confidence': track['confidence'] * 0.9,  # Decrease confidence
                        'history': track['history'],
                        'disappeared': track['disappeared'] + 1
                    }
        
        # Create new tracks for unmatched detections
        for i, detection in enumerate(current_detections):
            if i not in used_detections:
                updated_tracks[self.next_track_id] = {
                    'box': detection['box'],
                    'confidence': detection['confidence'],
                    'history': [detection['box']],
                    'disappeared': 0
                }
                self.next_track_id += 1
        
        # Update face tracks
        self.face_tracks = updated_tracks
        
        # Create output from tracks
        for track_id, track in self.face_tracks.items():
            x, y, w, h = track['box']
            confidence = track['confidence']
            
            # Add detection to results
            detected_objects.append({
                'label': "Face",
                'box': (x, y, w, h),
                'confidence': confidence,
                'track_id': track_id
            })
            
            # Draw bounding box and label on the frame
            # Use different colors for tracked vs new faces
            color = (0, 255, 0) if track['disappeared'] == 0 else (0, 165, 255)  # Green for active, Orange for predicted
            thickness = 2 if track['disappeared'] == 0 else 1
            
            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), color, thickness)
            
            # Create label background
            label = f"Face {track_id} ({confidence:.2f})"
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated_frame, (x, y - text_height - 5), (x + text_width, y), color, -1)
            
            # Add text
            cv2.putText(annotated_frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Draw center point for tracking visualization
            center_x = x + w // 2
            center_y = y + h // 2
            cv2.circle(annotated_frame, (center_x, center_y), 3, color, -1)
        
        return detected_objects, annotated_frame
    
    def process_multi_face(self, frame, conf_threshold=0.5):
        """
        Process a frame to detect and track multiple faces.
        This is a convenience method that wraps detect_faces but focuses on multi-face scenarios.
        
        Args:
            frame: Input image frame (BGR format from OpenCV)
            conf_threshold: Confidence threshold for detections
            
        Returns:
            detected_faces: List of dictionaries containing face detection results
            annotated_frame: Frame with face detection annotations
        """
        # Use a higher IoU threshold for multi-face to better separate faces
        detected_objects, annotated_frame = self.detect_faces(frame, conf_threshold=conf_threshold, iou_threshold=0.5)
        
        # Filter to keep only face detections
        detected_faces = [obj for obj in detected_objects if obj['label'] == "Face"]
        
        # Sort faces by confidence (highest first)
        detected_faces.sort(key=lambda x: x['confidence'], reverse=True)
        
        return detected_faces, annotated_frame