"""
Create a tiny synthetic dataset with `real/` and `fake/` subfolders containing a few RGB images.
Usage:
  .\.venv\Scripts\python.exe scripts\make_pytorch_smoke_data.py --out tmp/data_pytorch_smoke --n 8
"""
import argparse
from pathlib import Path
from PIL import Image
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--out', default='tmp/data_pytorch_smoke')
p.add_argument('--n', type=int, default=8)
args = p.parse_args()

out = Path(args.out)
real = out / 'real'
fake = out / 'fake'
real.mkdir(parents=True, exist_ok=True)
fake.mkdir(parents=True, exist_ok=True)

w, h = 224, 224
for i in range(args.n):
    # real: gradient images
    arr = np.linspace(0, 255, w*h*3, dtype=np.uint8).reshape(h, w, 3)
    img = Image.fromarray(arr)
    img.save(real / f'real_{i}.jpg')
    # fake: random noise
    arr2 = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
    img2 = Image.fromarray(arr2)
    img2.save(fake / f'fake_{i}.jpg')

print('Wrote', args.n, 'images to', out)
