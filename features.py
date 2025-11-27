import cv2
import numpy as np
import tensorflow as tf
import logging
from PIL import Image
import io
import base64
import os

# Setup logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    ch.setFormatter(formatter)
    logger.addHandler(ch)

# Model is loaded by calling load_model_from_disk().
# This avoids long blocking imports when the module is imported by other tools.
model = None
model_loaded = False
MODEL_INPUT_SIZE = (224, 224)

# ImageNet normalization constants
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])

# Try to import MTCNN for better face detection
try:
    from mtcnn import MTCNN
    mtcnn_detector = MTCNN()
    HAS_MTCNN = True
    logger.info("✓ MTCNN face detector loaded")
except ImportError:
    mtcnn_detector = None
    HAS_MTCNN = False
    logger.warning("✗ MTCNN not available, falling back to Haarcascade")


def load_model_from_disk(path='./models/deepfake2.keras'):
    """Load Keras model from disk and set model_loaded flag."""
    global model, model_loaded
    try:
        model = tf.keras.models.load_model(path)
        model_loaded = True
        logger.info(f"✓ Model loaded from {path}")
        logger.info(f"  Model input shape: {model.input_shape}")
        logger.info(f"  Model output shape: {model.output_shape}")
    except Exception as e:
        model = None
        model_loaded = False
        logger.exception(f"✗ Failed to load model from {path}: {e}")


def _detect_faces_rgb(img_rgb):
    """Detect faces using MTCNN (or Haarcascade fallback) on an RGB image.
    Returns list of bounding boxes as (x, y, w, h) for compatibility.
    """
    try:
        if HAS_MTCNN and mtcnn_detector is not None:
            # Use MTCNN for better detection
            detections = mtcnn_detector.detect_faces(img_rgb)
            if not detections:
                logger.debug("MTCNN: found 0 face(s)")
                return []
            
            faces = []
            for detection in detections:
                x, y, w, h = detection['box']
                # Convert MTCNN format (x, y, w, h) to list format
                faces.append([x, y, w, h])
            
            logger.debug(f"MTCNN: found {len(faces)} face(s)")
            return faces
        else:
            # Fallback to Haarcascade
            gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.03,
                minNeighbors=3,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            logger.debug(f"Haarcascade: found {len(faces)} face(s)")
            return faces
    except Exception as e:
        logger.exception(f"Error in face detection: {e}")
        return []


def _preprocess_image_pil(image_path_or_array):
    """Load and preprocess image using PIL with ImageNet normalization.
    - Handles EXIF rotation
    - Resizes to (224, 224)
    - Normalizes using ImageNet mean/std: (img - mean) / std
    - Adds batch dim
    Returns float32 array or None on error.
    """
    try:
        # Load image
        if isinstance(image_path_or_array, str):
            img_pil = Image.open(image_path_or_array).convert('RGB')
        else:
            # Assume it's a numpy array (BGR from cv2)
            img_bgr = image_path_or_array
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb.astype('uint8'))

        logger.debug(f"Original image size: {img_pil.size}")

        # Fix EXIF rotation
        try:
            from PIL import ImageOps
            img_pil = ImageOps.exif_transpose(img_pil)
            logger.debug("EXIF rotation applied")
        except Exception as e:
            logger.debug(f"EXIF transpose not applied: {e}")

        # Resize to exact model input size (224x224) using LANCZOS
        img_resized = img_pil.resize(MODEL_INPUT_SIZE, Image.Resampling.LANCZOS)
        logger.debug(f"Resized to: {img_resized.size}")

        # Convert to numpy array (RGB)
        img_array = np.array(img_resized, dtype='float32')
        logger.debug(f"Array shape after conversion: {img_array.shape}, dtype: {img_array.dtype}")

        # Normalize to [0, 1] first
        img_normalized = img_array / 255.0
        logger.debug(
            f"After [0,1] norm: min={img_normalized.min():.4f}, "
            f"max={img_normalized.max():.4f}, mean={img_normalized.mean():.4f}"
        )

        # Apply ImageNet normalization: (img - mean) / std
        img_imagenet = (img_normalized - IMAGENET_MEAN) / IMAGENET_STD
        logger.debug(
            f"After ImageNet norm: min={img_imagenet.min():.4f}, "
            f"max={img_imagenet.max():.4f}, mean={img_imagenet.mean():.4f}"
        )

        # Add batch dimension (1, 224, 224, 3)
        img_batch = np.expand_dims(img_imagenet, axis=0)
        logger.debug(f"Final batch shape: {img_batch.shape}, dtype: {img_batch.dtype}")

        return img_batch

    except Exception as e:
        logger.exception(f"Error in _preprocess_image_pil: {e}")
        return None


def crop_face(img_arr):
    """Detect face and return preprocessed face image with ImageNet normalization.
    If face found: crop with 25% margin, preprocess to (224, 224).
    If NO face: use full image instead.
    Returns float32 batch (1, 224, 224, 3) or None.
    """
    if img_arr is None:
        logger.warning("crop_face: img_arr is None")
        return None

    try:
        # Convert BGR to RGB for face detection
        if len(img_arr.shape) == 3 and img_arr.shape[2] == 3:
            img_rgb = cv2.cvtColor(img_arr, cv2.COLOR_BGR2RGB)
        else:
            logger.warning("Image format unexpected, using as-is")
            img_rgb = img_arr

        faces = _detect_faces_rgb(img_rgb)

        if len(faces) > 0:
            # Use largest face
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            logger.debug(f"Face bounding box: x={x}, y={y}, w={w}, h={h}")

            # Expand by 25% margin
            margin = int(min(w, h) * 0.25)
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(img_rgb.shape[1], x + w + margin)
            y2 = min(img_rgb.shape[0], y + h + margin)

            logger.debug(f"Crop region: [{x1}:{x2}, {y1}:{y2}]")
            cropped = img_rgb[y1:y2, x1:x2]

            if cropped.size == 0:
                logger.warning("Cropped face is empty, using full image")
                cropped = img_rgb
        else:
            logger.info("No face detected, using full image as fallback")
            cropped = img_rgb

        # Preprocess cropped/full image with ImageNet normalization
        cropped_pil = Image.fromarray(cropped.astype('uint8'), mode='RGB')
        img_resized = cropped_pil.resize(MODEL_INPUT_SIZE, Image.Resampling.LANCZOS)
        img_array = np.array(img_resized, dtype='float32')

        # Normalize to [0, 1]
        img_normalized = img_array / 255.0
        
        # Apply ImageNet normalization: (img - mean) / std
        img_imagenet = (img_normalized - IMAGENET_MEAN) / IMAGENET_STD

        # Add batch dimension
        img_batch = np.expand_dims(img_imagenet, axis=0)
        logger.debug(f"Preprocessed batch shape: {img_batch.shape}")

        return img_batch

    except Exception as e:
        logger.exception(f"Error in crop_face: {e}")
        return None


def _predict_array(input_array):
    """Run model prediction on preprocessed input array.
    Handles both sigmoid (single output) and softmax (2 outputs).
    
    For softmax with 2 outputs, the standard order is [real_prob, fake_prob].
    This matches TensorFlow's categorical convention where label 0=REAL, label 1=FAKE.
    
    Returns dict with label, confidence, fake_prob, real_prob.
    """
    if not model_loaded or model is None:
        logger.warning("Model not loaded when calling _predict_array")
        return None
    try:
        # Ensure input is batched (N, H, W, C)
        if input_array.ndim == 3:
            input_batch = np.expand_dims(input_array, axis=0)
        else:
            input_batch = input_array

        logger.debug(f"Prediction input shape: {input_batch.shape}, dtype: {input_batch.dtype}")

        pred = model.predict(input_batch, verbose=0)
        pred = np.asarray(pred, dtype='float32')
        logger.debug(f"Raw model output: {pred}")

        # Handle both sigmoid (1 output) and softmax (2 outputs)
        if pred.size == 1:
            # Sigmoid model: single output
            fake_prob = float(pred[0, 0])
            real_prob = 1.0 - fake_prob
            # Correct threshold: > 0.5 = FAKE
            label = 1 if fake_prob > 0.5 else 0
            confidence = max(fake_prob, real_prob)
        else:
            # Softmax model: 2 outputs [real_prob, fake_prob]
            # Standard convention: index 0 = real (label 0), index 1 = fake (label 1)
            probs = pred[0]  # Get first (only) sample
            if len(probs) == 2:
                real_prob = float(probs[0])
                fake_prob = float(probs[1])
                label = 1 if fake_prob > real_prob else 0
                confidence = max(real_prob, fake_prob)
            else:
                # Fallback for unexpected output shape
                label = int(np.argmax(probs))
                confidence = float(probs[label])
                real_prob = float(probs[0]) if len(probs) > 0 else 0.0
                fake_prob = float(probs[1]) if len(probs) > 1 else 0.0

        logger.info(
            f"Prediction: label={label} ({'FAKE' if label == 1 else 'REAL'}), "
            f"fake_prob={fake_prob:.4f}, real_prob={real_prob:.4f}, confidence={confidence:.4f}"
        )

        return {
            'label': label,
            'confidence': confidence,
            'fake_prob': fake_prob,
            'real_prob': real_prob
        }

    except Exception as e:
        logger.exception(f"Error during model prediction: {e}")
        return None


def image_classifier(img_path, low_conf_threshold=0.4):
    """Classify single image file.
    Returns dict with result (0=REAL, 1=FAKE), confidence (0-1), and detailed probabilities.
    """
    if not model_loaded:
        logger.error("Model not loaded for image classification")
        return {'result': -2, 'confidence': None, 'details': {'error': 'model_not_loaded'}}
    try:
        logger.info(f"Image classification: {img_path}")

        # Load image
        img_arr = cv2.imread(img_path)
        if img_arr is None:
            logger.warning(f"Failed to read image: {img_path}")
            return {'result': -1, 'confidence': None, 'details': {'error': 'read_failed'}}

        logger.debug(f"Image loaded: shape={img_arr.shape}")

        # Preprocess
        img_batch = crop_face(img_arr)
        if img_batch is None:
            logger.warning("No face detected or preprocessing failed")
            return {'result': -1, 'confidence': None, 'details': {'error': 'no_face_detected'}}

        # Predict
        pred = _predict_array(img_batch)
        if pred is None:
            logger.error("Prediction failed")
            return {'result': -1, 'confidence': None, 'details': {'error': 'prediction_failed'}}

        label = pred['label']
        confidence = pred['confidence']
        fake_prob = pred['fake_prob']
        real_prob = pred['real_prob']

        details = {
            'fake_probability': round(fake_prob, 4),
            'real_probability': round(real_prob, 4),
            'low_confidence': confidence < low_conf_threshold
        }

        logger.info(
            f"Image result: label={label} ({'FAKE' if label == 1 else 'REAL'}), "
            f"confidence={confidence:.4f}"
        )

        return {
            'result': int(label),
            'confidence': float(confidence),
            'details': details
        }

    except Exception as e:
        logger.exception(f"Error in image_classifier: {e}")
        return {'result': -1, 'confidence': None, 'details': {'error': str(e)}}


def _frame_to_base64(frame_rgb):
    """Convert RGB frame to base64 JPEG string for web display."""
    try:
        # Resize to a small thumbnail to keep UI lightweight
        thumb = cv2.resize(frame_rgb, (160, 160), interpolation=cv2.INTER_AREA)
        frame_bgr = cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR)
        _, buffer = cv2.imencode('.jpg', frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        b64 = base64.b64encode(buffer).decode('utf-8')
        return f"data:image/jpeg;base64,{b64}"
    except Exception as e:
        logger.exception(f"Error encoding frame to base64: {e}")
        return None


def video_classifier(video_path, sample_interval=5, low_conf_threshold=0.4):
    """Classify video by extracting and predicting on frames.
    sample_interval=5 means extract every 5th frame (changed from 10 to improve accuracy).
    
    Returns dict with:
    - result: 0 (REAL) or 1 (FAKE) via majority voting
    - confidence: max(fake_prob, real_prob) averaged across winning votes
    - details: frames_extracted, frame_predictions, extracted_frames (base64)
    """
    if not model_loaded:
        logger.error("Model not loaded for video classification")
        return {'result': -2, 'confidence': None, 'details': {'error': 'model_not_loaded'}}

    try:
        logger.info(f"Video classification: {video_path} (sample_interval={sample_interval})")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.warning(f"Unable to open video: {video_path}")
            return {'result': -1, 'confidence': None, 'details': {'error': 'cannot_open_video'}}

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        logger.info(f"Video info: {total_frames} total frames, {fps:.2f} FPS")

        frame_idx = 0
        sampled_frames = 0
        processed_frames = 0
        predictions = []  # list of {'index', 'label', 'confidence', 'fake_prob', 'real_prob'}
        extracted_frames = []  # base64 encoded frames for UI display

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Sample every N frames
            if frame_idx % sample_interval == 0:
                sampled_frames += 1

                # Preprocess frame
                img_batch = crop_face(frame)
                if img_batch is None:
                    logger.debug(f"Frame {frame_idx}: no face detected, skipping")
                    frame_idx += 1
                    continue

                # Predict
                pred = _predict_array(img_batch)
                if pred is None:
                    logger.debug(f"Frame {frame_idx}: prediction failed, skipping")
                    frame_idx += 1
                    continue

                processed_frames += 1
                label = pred['label']
                confidence = pred['confidence']
                fake_prob = pred['fake_prob']
                real_prob = pred['real_prob']

                predictions.append({
                    'frame_index': frame_idx,
                    'label': label,
                    'confidence': round(confidence, 4),
                    'fake_prob': round(fake_prob, 4),
                    'real_prob': round(real_prob, 4)
                })

                logger.debug(
                    f"Frame {frame_idx}: label={label} "
                    f"({'FAKE' if label == 1 else 'REAL'}), confidence={confidence:.4f}"
                )

                # Store first 8 frames for gallery display (extract actual frame from video)
                if len(extracted_frames) < 8:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    b64_frame = _frame_to_base64(frame_rgb)
                    if b64_frame:
                        extracted_frames.append({
                            'frame_index': frame_idx,
                            'label': label,
                            'data': b64_frame
                        })

            frame_idx += 1

        cap.release()

        if processed_frames == 0:
            logger.warning("No frames processed in video")
            return {
                'result': -1,
                'confidence': None,
                'details': {'error': 'no_frames_processed'}
            }

        # Majority voting with confidence weighting
        # Each prediction gets a weighted vote based on its confidence
        labels = [p['label'] for p in predictions]
        confidences = [p['confidence'] for p in predictions]
        
        from collections import Counter
        
        # Simple majority vote
        label_counts = Counter(labels)
        winner_label_majority = label_counts.most_common(1)[0][0]
        winner_count_majority = label_counts[winner_label_majority]
        
        # Confidence-weighted vote: weight each label by confidence
        weighted_votes = {0: 0.0, 1: 0.0}
        for label, conf in zip(labels, confidences):
            weighted_votes[label] += conf
        
        winner_label_weighted = max(weighted_votes, key=weighted_votes.get)
        winner_weight_weighted = weighted_votes[winner_label_weighted]
        
        # Use weighted voting for final result (more robust to outliers)
        winner_label = winner_label_weighted
        winner_count = int(len([l for l in labels if l == winner_label]))
        
        # Average confidence for all predictions (not just winning label)
        avg_confidence = float(np.mean(confidences))
        
        # Also report confidence for winning label only
        winning_predictions = [p for p in predictions if p['label'] == winner_label]
        winning_avg_confidence = float(np.mean([p['confidence'] for p in winning_predictions]))

        # Average probabilities across all predictions
        avg_fake_prob = float(np.mean([p['fake_prob'] for p in predictions]))
        avg_real_prob = float(np.mean([p['real_prob'] for p in predictions]))
        
        logger.info(
            f"Video voting: majority={winner_label_majority} ({winner_count_majority} votes), "
            f"weighted={winner_label_weighted} ({winner_weight_weighted:.2f}), "
            f"using weighted result={winner_label}"
        )

        details = {
            'frames_sampled': sampled_frames,
            'frames_with_faces': processed_frames,
            'votes': dict(label_counts),
            'winning_votes': int(winner_count),
            'winning_label': int(winner_label),
            'average_confidence_overall': round(avg_confidence, 4),
            'average_confidence_winning': round(winning_avg_confidence, 4),
            'frame_predictions': predictions,
            'average_fake_prob': round(avg_fake_prob, 4),
            'average_real_prob': round(avg_real_prob, 4),
            'low_confidence': avg_confidence < low_conf_threshold,
            'extracted_frames': extracted_frames
        }

        logger.info(
            f"Video result: label={winner_label} ({'FAKE' if winner_label == 1 else 'REAL'}), "
            f"votes={winner_count}/{processed_frames}, avg_confidence={avg_confidence:.4f}, "
            f"winning_confidence={winning_avg_confidence:.4f}"
        )

        return {
            'result': int(winner_label),
            'confidence': float(winning_avg_confidence),  # Use winning label's average confidence
            'details': details
        }

    except Exception as e:
        logger.exception(f"Error in video_classifier: {e}")
        return {'result': -1, 'confidence': None, 'details': {'error': str(e)}}


def frame_classifier(frame_arr):
    """Classify a single video frame (numpy BGR image).
    Returns dict with result, confidence, and detailed probabilities.
    """
    if not model_loaded:
        logger.error("Model not loaded for frame classification")
        return {'result': -2, 'confidence': None, 'details': {'error': 'model_not_loaded'}}
    if frame_arr is None:
        logger.warning("frame_arr is None")
        return {'result': -1, 'confidence': None, 'details': {'error': 'no_frame'}}
    try:
        # Preprocess
        img_batch = crop_face(frame_arr)
        if img_batch is None:
            logger.warning("No face detected in frame")
            return {'result': -1, 'confidence': None, 'details': {'error': 'no_face_detected'}}

        # Predict
        pred = _predict_array(img_batch)
        if pred is None:
            logger.error("Prediction failed for frame")
            return {'result': -1, 'confidence': None, 'details': {'error': 'prediction_failed'}}

        label = pred['label']
        confidence = pred['confidence']
        fake_prob = pred['fake_prob']
        real_prob = pred['real_prob']

        return {
            'result': int(label),
            'confidence': float(confidence),
            'details': {
                'fake_probability': round(fake_prob, 4),
                'real_probability': round(real_prob, 4)
            }
        }
    except Exception as e:
        logger.exception(f"Error in frame_classifier: {e}")
        return {'result': -1, 'confidence': None, 'details': {'error': str(e)}}

