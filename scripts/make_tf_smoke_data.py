"""
Create a tiny per-video frames dataset for TensorFlow smoke run.
Creates two video folders with simple images.
"""
from pathlib import Path
from PIL import Image
import numpy as np

out = Path('tmp/data_tf_smoke')
out.mkdir(parents=True, exist_ok=True)

for vid in ['video_001', 'video_002']:
    d = out / vid
    d.mkdir(parents=True, exist_ok=True)
    for i in range(1, 9):
        w, h = 224, 224
        if vid.endswith('1'):
            arr = np.full((h, w, 3), int(30 + i*20) % 256, dtype=np.uint8)
        else:
            arr = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
        Image.fromarray(arr).save(d / f'{i:05d}.jpg')

print('Wrote frames to', out)
