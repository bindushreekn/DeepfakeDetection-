"""
Smoke-test training harness.

This script builds a small CNN backbone (ResNet50 fallback) + LSTM head in Keras,
creates synthetic data, runs a single training step to verify integrations are OK,
and demonstrates how to plug in real features later.

It does NOT perform full training on real dataset. Use this to verify that the
project can import the FaceForensics utilities and that the Keras model runs.

Run:
    .\.venv\Scripts\python.exe scripts\train_adapter_smoke.py

"""
from __future__ import annotations
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# Optional: import faceforensics adapter
try:
    from integrations.faceforensics_adapter import add_faceforensics_path, import_detect_from_video
    add_faceforensics_path()
    print('FaceForensics path added (if present)')
except Exception as e:
    print('FaceForensics adapter import warning:', e)

# Build a small backbone (ResNet50 as ResNeXt placeholder)
IMG_SHAPE = (224, 224, 3)
FRAME_FEATURE_DIM = 2048
SEQUENCE_LENGTH = 8  # small synthetic sequence

def build_backbone():
    base = tf.keras.applications.ResNet50(include_top=False, weights=None, input_shape=IMG_SHAPE)
    x = layers.GlobalAveragePooling2D()(base.output)
    model = models.Model(inputs=base.input, outputs=x, name='resnet50_backbone')
    return model


def build_lstm_head(feature_dim=FRAME_FEATURE_DIM):
    inputs = layers.Input(shape=(None, feature_dim), name='sequence_input')
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(inputs)
    x = layers.Bidirectional(layers.LSTM(128))(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(2, activation='softmax')(x)
    model = models.Model(inputs=inputs, outputs=outputs, name='lstm_head')
    return model


def synthetic_data(batch_size=2, seq_len=SEQUENCE_LENGTH):
    # Create random images and labels
    X_images = np.random.rand(batch_size, seq_len, *IMG_SHAPE).astype('float32')
    # Labels: binary two-class
    y = np.random.randint(0, 2, size=(batch_size,))
    y = tf.keras.utils.to_categorical(y, num_classes=2)
    return X_images, y


def extract_features_on_batch(backbone, X_images):
    # X_images shape: (B, T, H, W, C)
    B, T, H, W, C = X_images.shape
    features = []
    for t in range(T):
        imgs_t = X_images[:, t]
        f = backbone.predict(imgs_t, verbose=0)
        features.append(f)
    # Stack: (T, B, feat) -> (B, T, feat)
    features = np.stack(features, axis=1)
    return features


def main():
    print('Building backbone...')
    backbone = build_backbone()
    print('Backbone built:', backbone.name)

    print('Building LSTM head...')
    lstm_head = build_lstm_head(feature_dim=backbone.output_shape[-1])
    print('LSTM head built:', lstm_head.name)

    # Combined training step: extract features and train LSTM on synthetic labels
    X_images, y = synthetic_data(batch_size=2)
    print('Synthetic data shapes:', X_images.shape, y.shape)

    # Extract features per frame
    print('Extracting features (synthetic)...')
    features = extract_features_on_batch(backbone, X_images)
    print('Extracted features shape:', features.shape)

    lstm_head.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    print('Starting one training step on synthetic features...')
    history = lstm_head.fit(features, y, epochs=1, batch_size=2, verbose=1)
    print('Training step finished. Loss:', history.history['loss'][0])


if __name__ == '__main__':
    main()
