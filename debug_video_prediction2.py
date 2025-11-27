"""
Debug video prediction for an arbitrary video file (prints first N frames logits).
Usage: python debug_video_prediction2.py [path_to_video]
"""
import sys
import os
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2

VIDEO = sys.argv[1] if len(sys.argv) > 1 else 'test_video.avi'

if not os.path.exists(VIDEO):
    print('Video not found:', VIDEO)
    sys.exit(1)

model = tf.keras.models.load_model('./models/deepfake2.keras')
print('Model loaded. output shape:', model.output_shape)

cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    print('Cannot open video:', VIDEO)
    sys.exit(1)

total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
print('Video:', VIDEO, 'frames=', total, 'fps=', fps)

N = 6
count = 0
while count < N:
    ret, frame = cap.read()
    if not ret:
        break
    # preprocess like features.crop_face fallback (use full frame)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb).resize((224,224))
    arr = np.array(img, dtype='float32') / 255.0
    batch = np.expand_dims(arr, axis=0)
    raw = model.predict(batch, verbose=0)
    import tensorflow as tf
    soft = tf.nn.softmax(raw).numpy()[0]
    print(f'Frame {count}: raw={raw[0]}, softmax={soft}')
    count += 1

cap.release()
print('Done')
