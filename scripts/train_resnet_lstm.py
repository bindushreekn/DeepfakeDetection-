"""
TensorFlow training pipeline: ResNet50 backbone feature extractor + LSTM head.

This script prepares a TF data pipeline that expects extracted frames stored in a
folder structure per video:

  data_dir/
    video_001/   <-- folder of frames for video 1
      00001.jpg
      00002.jpg
      ...
    video_002/
      ...

A labels CSV (data_dir/labels.csv) is expected with columns: video_id,label
where label is 0 (real) or 1 (fake).

The script extracts features per frame using a pretrained ResNet50 (ImageNet),
aggregates them into sequences, and trains a small LSTM head on top.

Run (PowerShell):
  .\.venv\Scripts\python.exe scripts\train_resnet_lstm.py --data-dir C:\path\to\frames --epochs 10 --batch-size 8 --gpus 1

Note: Full training requires GPU and may need dataset preprocessing.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

IMG_SHAPE = (224, 224, 3)
FEATURE_DIM = 2048


def build_backbone():
    base = tf.keras.applications.ResNet50(include_top=False, weights='imagenet', input_shape=IMG_SHAPE)
    x = layers.GlobalAveragePooling2D()(base.output)
    model = models.Model(inputs=base.input, outputs=x, name='resnet50_backbone')
    return model


def build_lstm_head(feature_dim=FEATURE_DIM):
    inputs = layers.Input(shape=(None, feature_dim), name='seq_input')
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(inputs)
    x = layers.Bidirectional(layers.LSTM(256))(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(2, activation='softmax')(x)
    model = models.Model(inputs=inputs, outputs=outputs, name='lstm_head')
    return model


class VideoFramesDataset:
    def __init__(self, data_dir: str, labels_csv: str = None, seq_len: int = 16, image_size=(224,224)):
        self.data_dir = Path(data_dir)
        self.seq_len = seq_len
        self.image_size = image_size
        self.video_ids = [p.name for p in self.data_dir.iterdir() if p.is_dir()]
        self.labels = {}
        if labels_csv:
            import csv
            with open(labels_csv, 'r', newline='') as fh:
                reader = csv.DictReader(fh)
                for r in reader:
                    self.labels[r['video_id']] = int(r['label'])

    def __len__(self):
        return len(self.video_ids)

    def load_video_frames(self, video_id):
        p = self.data_dir / video_id
        imgs = sorted([p2 for p2 in p.iterdir() if p2.suffix.lower() in ['.jpg','.png']])
        # Simple uniform sampling
        if len(imgs) == 0:
            return None
        indices = np.linspace(0, len(imgs)-1, num=self.seq_len).astype(int)
        frames = []
        for i in indices:
            img = tf.io.read_file(str(imgs[i]))
            img = tf.image.decode_jpeg(img, channels=3)
            img = tf.image.resize(img, self.image_size)
            img = tf.keras.applications.resnet.preprocess_input(img)
            frames.append(img)
        frames = tf.stack(frames, axis=0)  # (T,H,W,C)
        return frames

    def generator(self):
        for vid in self.video_ids:
            frames = self.load_video_frames(vid)
            if frames is None:
                continue
            label = self.labels.get(vid, 0)
            yield frames.numpy(), label


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--labels-csv', default=None)
    p.add_argument('--seq-len', type=int, default=16)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--epochs', type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()
    backbone = build_backbone()
    lstm_head = build_lstm_head(feature_dim=backbone.output_shape[-1])

    # Dataset generator
    ds = VideoFramesDataset(args.data_dir, labels_csv=args.labels_csv, seq_len=args.seq_len)
    gen = ds.generator()

    # Build feature extraction demonstrator: extract features per batch (small sample)
    # For full training, a TF dataset pipeline with caching and batching should be implemented.

    # QUICK CHECK: run a small number of samples to ensure shapes
    samples = []
    labels = []
    for i, (frames_np, label) in enumerate(gen):
        # frames_np shape: (T,H,W,C)
        f = backbone.predict(frames_np, verbose=0)
        samples.append(f)
        labels.append(label)
        if i >= 3:
            break

    if len(samples) == 0:
        print('No data samples found in', args.data_dir)
        return

    # Stack into arrays for a fast dummy training
    X = np.stack(samples, axis=0)  # (B, T, feat)
    y = tf.keras.utils.to_categorical(labels[:X.shape[0]], num_classes=2)

    lstm_head.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    print('Starting small training run on', X.shape, 'labels', y.shape)
    lstm_head.fit(X, y, epochs=1, batch_size=min(args.batch_size, X.shape[0]))
    print('Small run complete. For full training, follow README for dataset preparation and GPU requirements.')


if __name__ == '__main__':
    main()
