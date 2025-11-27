"""
train_audio.py

Simple training script to train a small CNN on log-mel spectrograms for
audio deepfake detection. This is a starter script — for real experiments
use ASVspoof, WaveFake or a larger curated dataset and consider pre-trained
representations (wav2vec2, HuBERT) for better results.

Usage:
  python train_audio.py --data_dir ./data --epochs 20 --batch 32 --out models/audio_model.keras

Expect data layout:
  data/train/real/*.wav
  data/train/fake/*.wav
  data/val/real/*.wav
  data/val/fake/*.wav

This script will preprocess audio into 128x128 log-mel spectrograms and train a small CNN.
"""
import argparse
import os
from glob import glob
import numpy as np

try:
    import librosa
    import soundfile as sf
except Exception:
    raise RuntimeError('Install audio dependencies: pip install librosa soundfile')

from tensorflow import keras
from tensorflow.keras import layers


def list_files(folder):
    return sorted(glob(os.path.join(folder, '*.wav')))


def make_dataset(data_dir, split='train', n_mels=128, target_T=128):
    X = []
    y = []
    for label, cls in enumerate(['real', 'fake']):
        folder = os.path.join(data_dir, split, cls)
        if not os.path.exists(folder):
            continue
        for p in glob(os.path.join(folder, '*.wav')):
            y_wav, sr = librosa.load(p, sr=16000, mono=True)
            S = librosa.feature.melspectrogram(y=y_wav, sr=sr, n_mels=n_mels)
            S_db = librosa.power_to_db(S, ref=np.max)
            S_norm = (S_db - S_db.min()) / (S_db.max() - S_db.min() + 1e-6)
            H, T = S_norm.shape
            if T < target_T:
                pad = np.zeros((H, target_T), dtype=np.float32)
                pad[:, :T] = S_norm
                S_norm = pad
            else:
                S_norm = S_norm[:, :target_T]
            X.append(S_norm)
            y.append(label)

    X = np.array(X)[..., np.newaxis]
    y = np.array(y)
    return X, y


def build_model(input_shape=(128, 128, 1)):
    inp = keras.Input(shape=input_shape)
    x = layers.Conv2D(16, 3, activation='relu', padding='same')(inp)
    x = layers.MaxPool2D()(x)
    x = layers.Conv2D(32, 3, activation='relu', padding='same')(x)
    x = layers.MaxPool2D()(x)
    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(1, activation='sigmoid')(x)
    model = keras.Model(inp, out)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--out', type=str, default='./models/audio_model.keras')
    args = parser.parse_args()

    print('Loading data...')
    X_train, y_train = make_dataset(args.data_dir, 'train')
    X_val, y_val = make_dataset(args.data_dir, 'val')

    print('Train samples:', len(X_train), 'Val samples:', len(X_val))
    if len(X_train) == 0:
        raise RuntimeError('No training data found; please prepare data/train/real and data/train/fake')

    model = build_model(input_shape=X_train.shape[1:])
    model.summary()

    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=args.epochs, batch_size=args.batch)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    model.save(args.out)
    print('Saved model to', args.out)


if __name__ == '__main__':
    main()
