"""
Debug video prediction - check raw model outputs for test video
"""
import os
import sys
import cv2
import numpy as np
import tensorflow as tf

os.chdir(r'C:\Users\User\Desktop\DeepFakeDetection\deepfake-detection-main')

# Load model
model = tf.keras.models.load_model('./models/deepfake2.keras')
print(f"Model loaded. Output shape: {model.output_shape}\n")

# Test video
video_path = "test_video.mp4"
if not os.path.exists(video_path):
    print(f"Video not found: {video_path}")
    sys.exit(1)

# Read a few frames
cap = cv2.VideoCapture(video_path)
print(f"Video info:")
print(f"  Total frames: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}")
print(f"  FPS: {cap.get(cv2.CAP_PROP_FPS)}\n")

print("=" * 80)
print("TESTING FIRST 5 FRAMES RAW PREDICTIONS")
print("=" * 80)

frame_count = 0
while frame_count < 5:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Preprocess like features.py does
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_resized = cv2.resize(frame_rgb, (224, 224))
    frame_normalized = frame_resized.astype('float32') / 255.0
    batch = np.expand_dims(frame_normalized, axis=0)
    
    # Get raw prediction
    raw_output = model.predict(batch, verbose=0)
    print(f"\nFrame {frame_count}:")
    print(f"  Raw output: {raw_output[0]}")
    print(f"  Raw[0]={raw_output[0][0]:.6f}, Raw[1]={raw_output[0][1]:.6f}")
    
    # Apply softmax
    softmax = tf.nn.softmax(raw_output).numpy()
    print(f"  Softmax: {softmax[0]}")
    print(f"  Softmax[0]={softmax[0][0]:.6f}, Softmax[1]={softmax[0][1]:.6f}")
    
    # What features.py currently does
    real_prob = float(softmax[0][0])
    fake_prob = float(softmax[0][1])
    label = 1 if fake_prob > real_prob else 0
    print(f"  Current logic: real_prob={real_prob:.4f}, fake_prob={fake_prob:.4f}")
    print(f"  Label (current): {label} ({'FAKE' if label==1 else 'REAL'})")
    
    # What if we swap?
    fake_prob_swapped = float(softmax[0][0])
    real_prob_swapped = float(softmax[0][1])
    label_swapped = 1 if fake_prob_swapped > real_prob_swapped else 0
    print(f"  If swapped: fake_prob={fake_prob_swapped:.4f}, real_prob={real_prob_swapped:.4f}")
    print(f"  Label (if swapped): {label_swapped} ({'FAKE' if label_swapped==1 else 'REAL'})")
    
    frame_count += 1

cap.release()

print("\n" + "=" * 80)
print("INTERPRETATION:")
print("=" * 80)
print("If your test video SHOULD be FAKE but shows REAL:")
print("  → Current logic is assigning it label=0 (REAL) when it should be 1 (FAKE)")
print("  → This means fake_prob < real_prob in current logic")
print("  → Solution: SWAP the indices (index 0 = FAKE, index 1 = REAL)")
print("\nIf swapped version would be wrong:")
print("  → Then the problem is elsewhere (face detection, voting logic, etc)")
